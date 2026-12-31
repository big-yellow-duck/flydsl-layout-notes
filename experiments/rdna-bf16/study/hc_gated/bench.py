"""Measure the complete stock, independent and fused HC up paths under HIP graphs.

The isolated test alternates cold and warm weights. Rotation walks different
matrices from the actual checkpoint when supplied. The two controls, independent
projection and nominee each occupy every ordinal position equally often in
each 24-round confirmation. Projection selectors are immutable inputs to a run.
"""

import argparse, ctypes, hashlib, itertools, json, random, statistics, time
from importlib import import_module
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.models.qwen4_exp.amd.ops.hc import hc_silu, hc_gate_mix
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

from .plans import parse, resolve
from .check import reference, error


def load_weights(path):
    index = json.loads((path / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    suffix = "input_mix_weight_up.weight"
    first = "layers.0.attn_hyper_connection." + suffix
    (prefix,) = [
        k[: -len(first)]
        for k in index
        if k.endswith(first)
        and k[: -len(first)] + "layers.39.attn_hyper_connection." + suffix in index
    ]
    names = [
        prefix + f"layers.{i}.{mod}_hyper_connection." + suffix
        for i in range(40)
        for mod in ("attn", "mlp")
    ]
    names.append(prefix + "hyper_connection_mixer." + suffix)
    weights = []
    for key in names:
        with safe_open(path / index[key], framework="pt") as f:
            w = f.get_tensor(key)
            assert w.dtype == torch.bfloat16 and w.shape == (8192, 256)
            weights.append(w.contiguous().to("cuda", non_blocking=True))
    return weights


def operands(m, pitch, count, weights, inputs):
    data = None
    if inputs is not None:
        assert weights is not None
        data = load_file(str(inputs / f"{m}.safetensors"))
        idx = torch.arange(96, device="cuda")
        samples = torch.stack(
            [w[(idx * 73 + 257) % 8192, (idx * 79 + 5) % 256] for w in weights]
        ).cpu()
        assert torch.equal(data["samples"], samples)
    ids = [80] if pitch == 256 else [(i * 80) // count for i in range(count)]
    group = []
    for j in ids:
        a = torch.full((m, pitch), float("nan"), dtype=torch.bfloat16, device="cuda")[
            :, :256
        ]
        x = a.new_empty((m, 8192))
        if data is None:
            a.normal_(std=4.0)
            x.normal_()
        else:
            a.copy_(data["a"][j])
            x.copy_(data["x"][j])
        b = (
            weights[j]
            if weights is not None
            else a.new_empty((8192, 256)).normal_(std=0.125)
        )
        assert b.stride() == (256, 1) and a.stride() == (pitch, 1)
        group.append((a, b, x))
    assert len({b.data_ptr() for a, b, x in group}) == count
    return group


def isolated(arch, m, spec):
    # P0 already has a complete SiLU/up/mix specialization for these sizes.
    # Preserve it in both controls, irrespective of the standalone HC-up table.
    if arch == "gfx1151" and m in (1, 2, 4):
        from vllm.models.qwen4_exp.amd.ops.rdna import hc_silu_up_mix

        return lambda a, b, x: hc_silu_up_mix(x, a, b)
    if spec is None:

        def gemm(a, b):
            return rocm_unquantized_gemm_impl(a, b)
    else:
        op, cfg = import_module(f"lab{arch[3:]}.rdna_linear.ops").resolve(spec)

        def gemm(a, b):
            return op(a, b, cfg)

    return lambda a, b, x: hc_gate_mix(x, gemm(hc_silu(a, 4), b), 4)


def fused(spec):
    op, cfg = resolve(spec)
    if cfg.silu:
        return lambda a, b, x: op(a, b, x, cfg)
    return lambda a, b, x: op(hc_silu(a, 4), b, x, cfg)


def capture(fn, group):
    # Warm up the two APIs before capture. Real rotation layers have the
    # same shape and pitch and each graph holds its own complete outputs.
    for a, b, x in group[:1]:
        fn(a, b, x)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        outputs = [fn(a, b, x) for a, b, x in group]
    return g, outputs


def check(group, graphs, full, change):
    if change:
        for a, b, x in group:
            a.normal_(std=3.5)
            x.normal_()
            if not full:
                b.normal_(std=0.125)
    for g, outputs in graphs:
        for y in outputs:
            y.fill_(float("nan"))
        g.replay()
    errors = [[0.0, 0.0] for _ in graphs]
    for j, (a, b, x) in enumerate(group):
        stock = graphs[0][1][j]
        m = len(a)
        rows = (
            torch.linspace(0, m - 1, min(m, 96), device=a.device).long()
            if not full
            else None
        )
        for start in range(0, m if full else 1, 512):
            ix = slice(start, start + 512) if full else rows
            _, ref = reference(a[ix], b, x[ix])
            for i, (g, ys) in enumerate(graphs):
                y = ys[j]
                assert y.is_contiguous() and y.dtype == a.dtype and y.shape == (m, 2048)
                rel = error(y[ix], ref)
                if not rel < 0.006:
                    raise ValueError(("relative FP32 error", m, i, j, start, rel))
                errors[i][1] = max(errors[i][1], rel)
        for i, (g, ys) in enumerate(graphs):
            rel = error(ys[j], stock)
            if not rel < 0.006:
                raise ValueError(("relative stock error", m, i, j, rel))
            errors[i][0] = max(errors[i][0], rel)
    return errors


def sample(g, reps):
    torch.cuda.synchronize()
    started = time.perf_counter_ns()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - started) / 1000 / reps


def trial(graphs, rounds, seed, evict, count):
    rng = random.Random(seed)
    methods = list(range(len(graphs)))
    variants = list(itertools.permutations(methods)) if len(methods) <= 4 else []
    rng.shuffle(variants)
    modes = ("rotate",) if count > 1 else ("read", "warm")
    times = {mode: [[] for _ in methods] for mode in modes}
    # A full control rotation is measured once. Batched repeats are a
    # separate diagnostic for reuse and are never pooled with evictions.
    reps = min(48, max(1, round(400 / max(sample(graphs[0][0], 2), 1.0))))
    order = []
    for step in range(-2, rounds):
        if variants:
            methods = variants[step % len(variants)]
        elif step % 2:
            rng.shuffle(methods)
        else:
            methods.reverse()
        if step >= 0:
            order.append(list(methods))
        for i in methods:
            evict.sum()
            for mode in modes:
                latency = sample(graphs[i][0], reps if mode == "warm" else 1) / count
                if step >= 0:
                    times[mode][i].append(latency)
    return dict(times=times, orders=order, reps=reps)


def profile(graphs, n):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    lib.roctxProfilerResume(0)
    try:
        for i, (g, _) in enumerate(graphs):
            for j in range(5):
                torch.cuda.synchronize()
                lib.roctxRangePushA(f"h{n}_{i}_{j}".encode())
                g.replay()
                torch.cuda.synchronize()
                lib.roctxRangePop()
    finally:
        lib.roctxProfilerPause(0)
    return {}


def run(args):
    device = torch.cuda.get_device_properties(0)
    arch = device.gcnArchName.split(":")[0]
    plan = json.loads(args.plan.read_bytes())
    selectors = json.loads(args.routes.read_bytes())
    assert plan and (not args.rotate or not args.profile)
    assert not args.aa or (args.rounds % 24 == 0 and args.rounds >= 24)
    assert not args.inputs or args.weights
    if args.profile:
        assert not args.aa
    order = sorted(plan, key=lambda k: parse(k)[1:], reverse=args.reverse)
    assert 0 <= args.part < args.parts
    order = order[args.part :: args.parts]
    # Hash inputs for safe resume, including the selected kernel sources.
    fingerprint = hashlib.sha256()
    for path in (
        args.plan,
        args.routes,
        Path(__file__),
        Path(__file__).with_name("dot.py"),
        Path(__file__).with_name("wmma.py"),
    ):
        fingerprint.update(path.read_bytes())
    kernels = {
        s["kernel"] for v in plan.values() for s in (v if isinstance(v, list) else [v])
    }
    for kernel in ("split", "subwave"):
        if kernel in kernels:
            fingerprint.update(Path(__file__).with_name(kernel + ".py").read_bytes())
    sources = fingerprint.hexdigest()
    prior = set()
    if args.out.exists():
        assert not args.profile
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            assert (
                row["source_sha"] == sources
                and row["seed"] == args.seed
                and row["rounds"] == args.rounds
                and row["aa"] == args.aa
                and row["reverse"] == args.reverse
                and row["rotate"] == args.rotate
            )
            assert row["weights"] == bool(args.weights) and row["actual"] == bool(
                args.inputs
            )
            identity = (row["key"], row["chunk"])
            assert identity not in prior
            prior.add(identity)
    weights = load_weights(args.weights) if args.weights else None
    evict = torch.ones(64 << 20, device="cuda")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("a") as f:
        for n, key in enumerate(order):
            a, m, pitch = parse(key)
            assert a == arch, (a, arch)
            torch.manual_seed(args.seed + m * 97 + pitch)
            specs = plan[key] if isinstance(plan[key], list) else [plan[key]]
            assert specs and (
                not (args.aa or args.rotate or args.profile) or len(specs) == 1
            )
            count = 1
            if args.rotate:
                assert pitch == 272
                count = min(80, max(8, 131072 // m))
            stacked = operands(m, pitch, count, weights, args.inputs)
            independent = (
                None
                if arch == "gfx1151" and m in (1, 2, 4)
                else selectors.get(f"{arch}/{m}/8192/256/256")
            )
            for chunk, lo in enumerate(range(0, len(specs), args.chunk)):
                if (key, chunk) in prior:
                    continue
                choices = specs[lo : lo + args.chunk]
                functions = [isolated(arch, m, None)] * (1 + int(args.aa)) + [
                    isolated(arch, m, independent)
                ]
                functions.extend(fused(spec) for spec in choices)
                graphs = [capture(fn, stacked) for fn in functions]
                errors = check(
                    stacked, graphs, args.aa, not (args.inputs or args.weights)
                )
                if args.profile:
                    trial_stats = profile(graphs, n)
                else:
                    trial_stats = trial(
                        graphs, args.rounds, args.seed + m + chunk, evict, count
                    )
                result = dict(
                    key=key,
                    idx=n,
                    chunk=chunk,
                    source_sha=sources,
                    device=device.name,
                    weights=bool(args.weights),
                    actual=bool(args.inputs),
                    rotate=args.rotate,
                    layers=count,
                    rounds=args.rounds,
                    reverse=args.reverse,
                    aa=args.aa,
                    seed=args.seed,
                    specs=choices,
                    independent=independent,
                    errors=errors,
                    **trial_stats,
                )
                print(
                    json.dumps(result, allow_nan=False, separators=(",", ":")),
                    file=f,
                    flush=True,
                )
                medians = (
                    [
                        round(statistics.median(s), 3)
                        for s in next(iter(result["times"].values()))
                    ]
                    if not args.profile
                    else []
                )
                print(
                    key,
                    chunk,
                    count,
                    medians[:2],
                    min(medians[2:]) if medians else "-",
                    max(max(z) for z in errors),
                    flush=True,
                )
                del graphs, functions
            del stacked


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--routes", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=24)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--aa", action="store_true")
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--profile", action="store_true")
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(ap.parse_args())
