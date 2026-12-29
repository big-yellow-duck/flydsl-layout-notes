"""Replay the recorded Qwen4 routing with a seeded NVFP4 W4A16 checkpoint."""

import argparse
import csv
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPLAYS = ROOT / "experiments/qwen4-bf16-comparison/routing/replays/queue1"
LESSONS = ROOT / "lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16"
CASES = {
    "d1": "decode-m1-p50",
    "d4": "decode-m4-p95",
    "d16": "decode-m16-p50",
    "d32": "decode-m32-p95",
    "d64": "decode-m64-p50",
    "hot": "decode-m64-initial-p95",
    "m97": "mixed-1-128-p95",
    "m316": "mixed-129-512-p50",
    "m632": "mixed-513-1023-p95",
    "m1224": "mixed-1024-2048-p50",
    "p8k": "prefill-4097-8192-p50",
    "p8h": "prefill-4097-8192-p95",
}
H, E, I, TOP = 2048, 256, 512, 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module_path(name, source_dir=None):
    if source_dir:
        candidate = Path(source_dir) / f"{name}.py"
        if candidate.is_file():
            return candidate
    # Keep the original six-way replay and its recorded comparisons reproducible.
    archived = {"decode/small/07": "direct.py", "prefil/medium/06": "medium.py"}
    if name in archived:
        return Path(__file__).parent / "archive" / archived[name]
    matches = list(LESSONS.glob(f"{name}-*/solution.py"))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one solution for {name!r}, got {matches}")
    return matches[0]


def load(name, source_dir=None):
    path = module_path(name, source_dir)
    spec = importlib.util.spec_from_file_location(f"trial_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tensors():
    g = torch.Generator(device="cuda").manual_seed(20261222)

    def checkpoint(n, k):
        shape = (E, n, k // 2)
        codes = torch.randint(256, shape, dtype=torch.uint8, device="cuda", generator=g)
        scales = torch.randint(
            36, 65, (E, n, k // 16), dtype=torch.uint8, device="cuda", generator=g
        )
        factors = (0.27 + 0.17 * torch.rand(E, device="cuda", generator=g)) / math.sqrt(
            k
        )
        return codes, scales, factors

    w1, s1, g1 = checkpoint(2 * I, H)
    w2, s2, g2 = checkpoint(H, I)
    return w1, w2, s1, s2, g1, g2


def inputs(name, checkpoint):
    with np.load(REPLAYS / (CASES.get(name, name) + ".npz")) as trace:
        ids, weights = [
            torch.from_numpy(trace[k]).cuda() for k in ("topk_ids", "topk_weights")
        ]
    tokens = ids.size(0)
    g = torch.Generator(device="cuda").manual_seed(tokens + 2003)
    x = torch.randn(tokens, H, generator=g, dtype=torch.bfloat16, device="cuda")
    return (x, *checkpoint, weights, ids)


def prepare_inputs(module, gpu):
    """Convert checkpoint scales before capture for persistent-palette kernels."""
    if not hasattr(module, "prepare_palette"):
        return gpu
    return (*gpu[:5], module.prepare_palette(*gpu[5:7]), *gpu[-2:])


def workspace_args(module, shape, device="cuda"):
    """Return launcher keywords and logical views for intermediate checks."""
    if hasattr(module, "workspace_shapes"):
        layer = module.LayerShape(*shape)
        size13, size2, _ = module.workspace_shapes(layer)
        shared = torch.empty(size13, device=device, dtype=torch.bfloat16)
        parts = shared.new_empty(size2)
        if hasattr(module, "prepare_palette"):
            return (
                {"workspace13": shared, "workspace2": parts},
                {"activated": shared, "parts": parts},
            )
        activated, palette = module._workspace13_views(shared, layer)
        return (
            {"workspace13": shared, "workspace2": parts},
            {"activated": activated, "parts": parts, "palette": palette},
        )
    scratch = {
        key: torch.empty(size, device=device, dtype=dtype)
        for key, size, dtype in module._workspace_spec(shape)
    }
    return {"workspace": scratch}, scratch


def fly(module, gpu):
    x = gpu[0]
    shape = (x.size(0), H, E, I, TOP)
    gpu = prepare_inputs(module, gpu)
    kwargs, scratch = workspace_args(module, shape)
    out = torch.empty_like(x)
    return (lambda: module.moe_nvfp4(*gpu, out=out, **kwargs)), sum(
        t.numel() * t.element_size() for t in scratch.values()
    )


def control(active):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    f = lib.roctxProfilerResume if active else lib.roctxProfilerPause
    if f(ctypes.c_uint64(0)):
        raise RuntimeError("profiler control failed")


def measure(launches, stream, rounds, repeats, seed, copies):
    rng = random.Random(seed)
    samples = {name: [] for name in launches}
    order = list(launches)
    for index in range(rounds):
        if index % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        for name in order:
            launch = launches[name]
            stream.synchronize()
            start = time.perf_counter_ns()
            for _ in range(repeats):
                launch()
            stream.synchronize()
            samples[name].append(
                round((time.perf_counter_ns() - start) / (1000 * repeats * copies), 3)
            )
    return {
        "repeats": repeats,
        "median_us": {name: statistics.median(x) for name, x in samples.items()},
        "samples_us": samples,
    }


def run_case(name, args, checkpoint, modules, dense):
    gpu = inputs(name, checkpoint)
    stream = torch.cuda.current_stream()
    ids = gpu[-1]
    counts = ids.flatten().bincount(minlength=E)
    tokens = len(ids)
    report = {
        "tokens": tokens,
        "active": int((counts > 0).sum()),
        "peak": int(counts.max()),
        "tiles": int(((counts + 15) // 16).sum()),
    }

    fixture = REPLAYS / (CASES.get(name, name) + ".npz")
    report.update(trace=fixture.stem, sha256=digest(fixture))
    # The same experts and exact same bytes on different storage. Even eight
    # experts must stream more than 64 MiB before an address repeats.
    per_expert = (H * I * 3 // 16) * 9
    copies = (
        1
        if args.profile or args.hot
        else math.ceil(64 * 2**20 / (per_expert * report["active"]))
    )
    report.update(
        copies=copies, weight_bytes=per_expert * report["active"], workspace_bytes={}
    )
    buffers = [checkpoint] + [
        tuple(x.clone() for x in checkpoint) for _ in range(copies - 1)
    ]
    expanded = [dense]
    if "bf16" in args.variants:
        expanded.extend(tuple(w.clone() for w in dense) for _ in range(copies - 1))

    expected = None
    if dense:
        expected = reference(gpu, dense)
        changed = (ids + 1) % E
        changed_weights = gpu[-2].flip(1)
        changed_expected = reference((*gpu[:-2], changed_weights, changed), dense)

    graphs, outputs, eager, errors = {}, {}, {}, {}
    for label in args.variants:
        functions = []
        for copy, params in enumerate(buffers):
            operands = (gpu[0], *params, *gpu[-2:])
            if label == "triton":
                launch, report["config"] = triton(operands)
            elif label == "bf16":
                launch = bf16(operands, expanded[copy])
            else:
                launch, nbytes = fly(modules[label], operands)
                report["workspace_bytes"][label] = nbytes
            functions.append(launch)

        def run_all(functions=functions):
            return [f() for f in functions]

        eager[label] = run_all
        for _ in range(2):
            warm = run_all()
        stream.synchronize()
        if expected is not None:
            for out in warm:
                check(out, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run_all()
        if expected is not None:
            old_ids = ids.clone()
            old_weights = gpu[-2].clone()
            ids.copy_(changed)
            gpu[-2].copy_(changed_weights)
            for out in captured:
                out.fill_(float("nan"))
            graph.replay()
            changed_error = max(check(out, changed_expected) for out in captured)
            ids.copy_(old_ids)
            gpu[-2].copy_(old_weights)
            for out in captured:
                out.fill_(float("nan"))
            graph.replay()
            errors[label] = [
                max(check(out, expected) for out in captured),
                changed_error,
            ]
        for _ in range(4):
            graph.replay()
        stream.synchronize()
        graphs[label] = graph
        outputs[label] = captured
    if args.profile:
        for launch in eager.values():
            control(True)
            for _ in range(args.profile):
                launch()
            stream.synchronize()
            control(False)
    else:
        repeats = args.repeats or (
            12 if tokens <= 4 else 4 if tokens <= 128 else 2 if tokens <= 1000 else 1
        )
        report.update(
            measure(
                {v: g.replay for v, g in graphs.items()},
                stream,
                args.rounds,
                repeats,
                args.seed + tokens,
                copies,
            )
        )
        report["comparisons"] = [
            compare(report, old, new)
            for old, new in zip(args.variants, args.variants[1:])
        ]
        print(name, report["median_us"], file=sys.stderr, flush=True)
    report["max_error"] = errors
    return report


def compare(report, old, new):
    a, b = [report["samples_us"][v] for v in (old, new)]
    wins = sum(y < x for x, y in zip(a, b, strict=True))
    speedup = statistics.median(a) / statistics.median(b)
    return {
        "baseline": old,
        "candidate": new,
        "wins": wins,
        "speedup": speedup,
        "passed": bool(speedup > 1 and 2 * wins > len(a)),
    }


def metadata(args):
    data = {
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties().gcnArchName.split(":")[0],
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "flydsl": importlib.metadata.version("flydsl"),
        "harness": digest(Path(__file__)),
    }
    if any(n in args.variants for n in ("triton", "bf16")):
        import triton
        import vllm

        data.update(vllm=vllm.__version__, triton=triton.__version__)
        repo = Path(vllm.__file__).resolve().parent
        data["vllm_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            cwd=repo,
            capture_output=True,
            text=True,
        ).stdout.strip()
        data["vllm_kernel_sha256"] = digest(
            repo / "model_executor/layers/fused_moe/experts/nvfp4_emulation_moe.py"
        )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "variants",
        nargs="+",
        help="Lesson number such as 01, expert path such as prefil/05, triton, or bf16",
    )
    p.add_argument(
        "--cases",
        nargs="+",
        default=list(CASES),
        help="Recorded case aliases or file stems, all or holdout",
    )
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--repeats", type=int)
    p.add_argument(
        "--profile",
        type=int,
        default=0,
        help="Isolated dispatches to count with rocprofv3 --selected-regions",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Unchecked screen only, ineligible for promotion",
    )
    p.add_argument(
        "--hot",
        action="store_true",
        help="Reuse one checkpoint address for small inputs",
    )
    p.add_argument(
        "--source-dir", help="Directory holding candidate sources for development"
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if (
        len(set(args.variants)) != len(args.variants)
        or args.rounds < 1
        or (args.repeats is not None and args.repeats < 1)
        or args.profile < 0
    ):
        p.error(
            "Use distinct variants, positive repeat and round counts, and nonnegative profile counts"
        )
    if args.quick and "bf16" in args.variants:
        p.error("The separate BF16 baseline requires expanded weights")
    if args.cases in (["all"], ["holdout"]):
        with (REPLAYS / "manifest.csv").open() as f:
            names = [r["case"] for r in csv.DictReader(f)]
        args.cases = [
            n for n in names if args.cases == ["all"] or n not in CASES.values()
        ]
    if len(set(args.cases)) != len(args.cases):
        p.error("Use distinct cases")
    modules = {
        name: load(name, args.source_dir)
        for name in args.variants
        if name not in ("triton", "bf16")
    }
    options = {k: v for k, v in vars(args).items() if k not in ("output", "source_dir")}
    data = {
        "args": options,
        "software": metadata(args),
        "sources": {k: digest(Path(m.__file__)) for k, m in modules.items()},
        "cases": {},
    }
    stream = torch.cuda.Stream()
    with torch.no_grad(), torch.cuda.stream(stream):
        ckpt = tensors()
        dense = None if args.quick else expand(ckpt)
        for name in args.cases:
            data["cases"][name] = run_case(name, args, ckpt, modules, dense)
            if args.output:
                args.output.write_text(json.dumps(data, indent=2) + "\n")
    if not args.output:
        print(json.dumps(data, indent=2))


def expand(checkpoint):
    # A PyTorch-only decoder, independent of the tuned kernel. Keep BF16 tiles
    # for the FP32 reference and the separate dense comparison.
    lookup = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    result = []
    for w, s, g in zip(checkpoint[:2], checkpoint[2:4], checkpoint[4:], strict=True):
        expanded = torch.empty(
            *w.shape[:2], w.size(2) * 2, device="cuda", dtype=torch.bfloat16
        )
        for e in range(0, w.shape[0], 8):
            sl = slice(e, e + 8)
            scale = s[sl].view(torch.float8_e4m3fn).float() * g[sl, None, None]
            for half in (0, 1):
                nibble = (w[sl] >> (4 * half)) & 15
                decoded = lookup[nibble.long()].unflatten(-1, (-1, 8))
                expanded[sl, :, half::2] = (decoded * scale.unsqueeze(-1)).flatten(-2)
        result.append(expanded)
    return result


def reference(gpu, dense):
    x, *_, weights, ids = gpu
    w1, w2 = dense
    sorted_routes = torch.argsort(ids.flatten())
    counts = ids.flatten().bincount(minlength=E).tolist()
    parts = torch.empty(ids.numel(), H, device=x.device, dtype=x.dtype)
    first = 0
    for e, count in enumerate(counts):
        if count:
            routes = sorted_routes[first : first + count]
            y = x[routes // TOP].float() @ w1[e].float().T
            gate, up = y.bfloat16().chunk(2, dim=1)
            act = torch.nn.functional.silu(gate) * up
            projected = act.float() @ w2[e].float().T
            parts[routes] = (projected * weights.view(-1, 1)[routes]).bfloat16()
            first += count
    return parts.view(len(x), TOP, H).float().sum(1).bfloat16()


def check(out, expected):
    torch.testing.assert_close(out, expected, rtol=0.018, atol=0.008)
    return (out.float() - expected.float()).abs().max().item()


def triton(gpu):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts import nvfp4_emulation_moe as nv

    x, w1, w2, s1, s2, g1, g2, weights, ids = gpu
    config = nv.try_get_optimal_moe_config(
        w1.size(), w2.size(), TOP, None, len(x), block_shape=None
    )
    cfg = {
        k: config[k]
        for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M")
    }
    first = x.new_empty((len(x), TOP, 2 * I))
    act = x.new_empty((len(x) * TOP, I))
    parts = x.new_empty((len(x), TOP, H))
    out = torch.empty_like(x)
    invoke = nv.invoke_fused_moe_nvfp4_emulation_kernel

    def launch():
        aligned = nv.moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], E, None)
        invoke(
            x, w1, first, s1, None, g1, None, *aligned, False, TOP, cfg, nv.tl.bfloat16
        )
        torch.ops._C.silu_and_mul(act, first.view(-1, 2 * I))
        invoke(
            act,
            w2,
            parts,
            s2,
            None,
            g2,
            weights,
            *aligned,
            True,
            1,
            cfg,
            nv.tl.bfloat16,
        )
        ops.moe_sum(parts, out)
        return out

    return launch, cfg


def bf16(gpu, dense):
    sys.path.insert(0, str(ROOT / "tools"))
    from compare_expert_ownership import triton_experts_call

    shape = (len(gpu[0]), H, E, I, TOP)
    return triton_experts_call(shape, (gpu[0], *dense, *gpu[-2:]))


if __name__ == "__main__":
    main()
