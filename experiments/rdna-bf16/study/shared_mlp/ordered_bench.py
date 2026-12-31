"""Time integer-identical BF16 projections with a fixed wvSplitK reduction tree.

The first two controls are native calls, the third uses the currently
selected independent GEMMs. Confirmations check every hidden value, scale,
and residual output against the same native operation on all 40 layers.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def signature(root, plan, controls):
    digest = sha256()
    for name in ("ordered_bench.py", "ordered.py", "bench.py"):
        digest.update((root / name).read_bytes())
    for path in (root.parent / "hc_gated" / "bench.py", plan, controls):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build(method, table, arch, stage, m, inputs, choices, compiled):
    import torch
    from .bench import native, independent
    from .ordered import parameters, checked, Ordered

    x, w, g, d = inputs[0]
    mid = d.shape[1]
    uk, prior_up = independent(table, arch, m, 2 * mid, 2048, w.stride(0))
    dk, prior_down = independent(table, arch, m, 2048, mid, mid)

    def up(gemm):
        def fn(x, w, g):
            return method(gemm(x, w, None)), torch.sigmoid(native(x, g, None))

        return fn

    def down(gemm):
        return lambda h, d, s: gemm(h, d, None) * s

    def ordered(first, cfg):
        p = parameters(
            m, first, Ordered(**cfg), mid, fused_activation=compiled and first
        )
        return lambda *xs: checked(first, xs, p)

    def join(a, b):
        def fused(x, w, g, d):
            h, s = a(x, w, g)
            return b(h, d, s)

        return fused

    if stage == "up":
        data = [(x, w, g) for x, w, g, d in inputs]
        calls = [up(gemm) for gemm in (native, native, prior_up)]
        calls.extend(ordered(True, c) for c in choices)
    elif stage == "down":
        data = []
        for x, w, g, d in inputs:
            h, s = up(native)(x, w, g)
            data.append((h, d, s))
        calls = [down(gemm) for gemm in (native, native, prior_down)]
        calls.extend(ordered(False, c) for c in choices)
    else:
        assert stage == "shared"
        data = inputs
        calls = [join(up(native), down(native)) for _ in range(2)] + [
            join(up(prior_up), down(prior_down))
        ]
        calls.extend(
            join(ordered(True, c["up"]), ordered(False, c["down"])) for c in choices
        )
    return [uk, dk], data, calls


def equality(graphs):
    import torch
    from .bench import tup

    reference = graphs[0][1]
    samples = []
    for _, ys in graphs:
        hits = []
        for xs, actual in zip(reference, ys, strict=True):
            hits.extend(
                (a.view(torch.int16) != b.view(torch.int16)).sum()
                for a, b in zip(tup(xs), tup(actual), strict=True)
            )
        samples.append(int(torch.stack(hits).sum()))
    return samples


def verify(method, inputs, spec, compiled):
    import torch
    from .bench import native
    from .ordered import Ordered, parameters, checked

    x, w, g, d = inputs[0]
    m, mid = x.size(0), d.size(1)
    u = parameters(m, True, Ordered(**spec["up"]), mid, fused_activation=compiled)
    z = parameters(m, False, Ordered(**spec["down"]), mid)
    rows = []
    for x, w, g, d in inputs:
        raw = native(x, w, None)
        h, s = method(raw), torch.sigmoid(native(x, g, None))
        h1, s1 = checked(True, (x, w, g), u)
        y = native(h, d, None) * s
        y1 = checked(False, (h, d, s), z)
        pairs = ((h, h1), (s, s1), (y, y1))
        rows.append(
            torch.stack(
                [(a.view(torch.int16) != b.view(torch.int16)).sum() for a, b in pairs]
            )
        )
    values = torch.stack(rows).sum(0).tolist()
    return dict(zip(("swiglu", "sigmoid", "isolated_down"), values, strict=True))


def measure(args, method):
    import torch
    from .bench import weights, capture, check, trial
    from integration.shared import _activation_mode

    assert _activation_mode(method) == args.mode and args.rank < args.tp
    compiled = args.mode == "compiled"
    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    pitch = 2048 if arch == "gfx1201" else 2112
    plan = json.loads(args.plan.read_bytes())
    table = json.loads(args.routes.read_bytes())
    assert plan and all(k.startswith(arch + "/") for k in plan)
    code = signature(Path(__file__).parent, args.plan, args.routes)
    torch.manual_seed(args.seed)
    evict = torch.ones(64 << 20, device="cuda")
    matrices = list(weights(pitch, args.layers, args.weights, args.tp, args.rank))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        for key in sorted(plan, reverse=args.reverse):
            _, rows, stage = key.split("/")
            m = int(rows)
            assert 1 <= m <= 8 and (
                (args.phase == "screen") == (stage in ("up", "down"))
            )
            inputs = [
                (w.new_empty((m, 2048)).normal_(), w, g, d) for w, g, d in matrices
            ]
            if args.inputs:
                from safetensors.torch import load_file

                assert args.tp == 1 and args.weights
                capture_data = load_file(str(args.inputs / (rows + ".safetensors")))
                assert capture_data["x"].shape == (40, m, 2048)
                for i, (x, w, g, d) in enumerate(inputs):
                    x.copy_(capture_data["x"][i])
                    assert torch.equal(
                        torch.stack(
                            [w[173, 119], w[721, 192], g[0, 7], d[89, 12]]
                        ).cpu(),
                        capture_data["check"][i],
                    )
            choices = plan[key]
            assert choices and (
                args.phase != "confirm" or len(choices) == 1 and args.rounds % 24 == 0
            )
            for offset in range(0, len(choices), args.chunk):
                specs = choices[offset : offset + args.chunk]
                control, samples, calls = build(
                    method, table, arch, stage, m, inputs, specs, compiled
                )
                work = [capture(call, samples) for call in calls]
                errors = check(work)
                changes = equality(work)
                assert changes[1] == 0
                parts = (
                    verify(method, inputs, specs[0], compiled)
                    if args.phase == "confirm"
                    else {}
                )
                timing = trial(
                    work, args.rounds, args.seed + m + offset, evict, args.layers
                )
                row = dict(
                    key=key,
                    tp=args.tp,
                    rank=args.rank,
                    mode=args.phase,
                    activation=args.mode,
                    source_sha=code,
                    reverse=args.reverse,
                    seed=args.seed,
                    layers=args.layers,
                    weights=bool(args.weights),
                    actual=bool(args.inputs),
                    rounds=args.rounds,
                    control=control,
                    specs=specs,
                    offset=offset,
                    errors=errors,
                    changes=changes,
                    parts=parts,
                    **timing,
                )
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                values = list(
                    map(
                        median, timing["times"]["rotate" if args.layers > 1 else "read"]
                    )
                )
                print(
                    key,
                    args.mode,
                    offset,
                    len(specs),
                    *(round(v, 3) for v in (*values[:3], min(values[3:]))),
                    max(changes[3:]),
                    parts,
                    flush=True,
                )
                del work, samples, calls


if __name__ == "__main__":
    import torch
    from vllm.config import VllmConfig, CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SiluAndMul

    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--routes", type=Path, required=True)
    p.add_argument("--tp", type=int, required=True, choices=(1, 2))
    p.add_argument("--rank", type=int, choices=(0, 1), default=0)
    p.add_argument("--phase", choices=("screen", "joint", "confirm"), default="screen")
    p.add_argument("--mode", choices=("hip", "compiled"), default="compiled")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--chunk", type=int, default=12)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--inputs", type=Path)
    args = p.parse_args()
    cfg = VllmConfig(
        compilation_config=CompilationConfig(
            mode=3, custom_ops=["none" if args.mode == "compiled" else "all"]
        )
    )
    with (
        torch.inference_mode(),
        set_current_vllm_config(cfg),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        measure(args, SiluAndMul())
