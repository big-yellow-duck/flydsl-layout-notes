"""Replay the complete set of FP8 attention projections as independent matmuls."""

import argparse
import hashlib
import json
import random
import runpy
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import flydsl
import torch

LESSON = (
    Path(__file__).resolve().parents[2]
    / "lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16"
)
sys.path.insert(0, str(LESSON))
from benchmark import SEEDS, capture, paired_test
from fixtures import MODEL, PROJECTIONS, SNAPSHOT, activations, inventory, projection
from separate import matmul_fp8 as separate

SOLUTION = LESSON / "03-dispatch/solution.py"
MS = (1, 8, 32, 64, 128, 256, 384, 512, 1024)
ROUNDS = 11


def plan(info):
    """Require exact one-to-one coverage, including the two kinds of output weight."""
    pending = {
        (item["name"], layer, *item["shape"])
        for item in info["projections"]
        for layer in item["layers"]
    }
    tasks = []
    for stacked, output in (("qkv", "out"), ("qkvz", "linear-out")):
        for layer in info["layers_with_equal_scales"][stacked]:
            for name in (stacked, output):
                base, group, parts, k = PROJECTIONS[name]
                for suffix, n in parts:
                    pending.remove((f"{group}.{suffix}", layer, n, k))
                idx = (layer - base) // (4 if group == "self_attn" else 1)
                tasks.append((layer, name, idx))
    if pending or info["weight_count"] != 94 or len(tasks) != 52:
        raise ValueError("expected 94 weights grouped into 52 projections")
    return sorted(tasks, key=lambda item: (item[0], item[1] in ("out", "linear-out")))


def one_size(m, weights, fused, tests, audit_controls, previous=None):
    xs = [
        torch.empty((m, b.size(1)), device="cuda", dtype=torch.bfloat16)
        for b, _, _ in weights
    ]
    buffers = [
        torch.full((m + 2, b.size(0)), -99, device="cuda", dtype=torch.bfloat16)
        for b, _, _ in weights
    ]
    ys = [buf[1:-1] for buf in buffers]

    def set_inputs(seed):
        for i, x in enumerate(xs):
            x.copy_(activations(m, x.size(1), seed + i))

    set_inputs(SEEDS[0])
    calls = {"fused": []}
    if previous is None:
        calls.update(separate=[], resident=[])
        check_order = ("fused", "resident", "separate")
    else:
        calls["previous"] = []
        check_order = ("fused", "previous")
    for x, (b, s, w), y in zip(xs, weights, ys, strict=True):
        calls["fused"].append(partial(fused, x, b, s, out=y))
        if previous is None:
            calls["separate"].append(partial(separate, x, b, s, out=y))
            calls["resident"].append(partial(torch.mm, x, w.T, out=y))
        else:
            calls["previous"].append(partial(previous, x, b, s, out=y))
    graphs = {name: capture(group) for name, group in calls.items()}
    timed = {"fused": graphs["fused"]} if audit_controls else graphs
    misses = []

    def validate(seed):
        saved = []
        for name in check_order:
            for y in ys:
                y.fill_(float("nan"))
            graphs[name].replay()
            for i, (x, (b, s, w), y, buf) in enumerate(
                zip(xs, weights, ys, buffers, strict=True)
            ):
                if not (buf[[0, -1]] == -99).all().item():
                    raise AssertionError(f"{name} changed a guard at projection {i}")
                if name == "separate":
                    torch.testing.assert_close(y, saved[i], atol=0, rtol=0)
                    continue
                ref = (
                    (x.float() @ b.float().T) * s
                    if name in ("fused", "previous")
                    else x.float() @ w.float().T
                )
                if name == "resident" and audit_controls:
                    bad = ~torch.isclose(y.float(), ref, rtol=0.004, atol=0.0001)
                    for r, c in bad.nonzero().tolist():
                        misses.append(
                            {
                                "seed": seed,
                                "projection_index": i,
                                "row": r,
                                "channel": c,
                                "bf16": float(y[r, c]),
                                "fp32": float(ref[r, c]),
                                "fp64": float(x[r].double().dot(w[c].double())),
                            }
                        )
                    continue
                torch.testing.assert_close(
                    y.float(),
                    ref,
                    rtol=0.004,
                    atol=0.0001,
                    msg=lambda desc, i=i, name=name: (
                        f"{name}, M={m}, projection {i}, seed {seed}: {desc}"
                    ),
                )
            if name == "resident":
                saved = [y.clone() for y in ys]

    stream = torch.cuda.current_stream()
    batches = []
    for seed in SEEDS:
        set_inputs(seed)
        validate(seed)
        for _ in range(2):
            for graph in timed.values():
                graph.replay()
        stream.synchronize()
        rng = random.Random(seed + m)
        samples = {name: [] for name in timed}
        orders = []
        order = list(timed)
        for step in range(ROUNDS):
            if step % 2 == 0:
                rng.shuffle(order)
            else:
                order.reverse()
            orders.append(order.copy())
            for name in order:
                start = perf_counter_ns()
                timed[name].replay()
                stream.synchronize()
                samples[name].append((perf_counter_ns() - start) / 1e6)
        batches.append({"seed": seed, "orders": orders, "ms": samples})
    return {
        "m": m,
        "median_ms": {
            name: median(t for b in batches for t in b["ms"][name]) for name in timed
        },
        "over_fused": {
            name: paired_test(
                [
                    [
                        l / r
                        for l, r in zip(b["ms"][name], b["ms"]["fused"], strict=True)
                    ]
                    for b in batches
                ],
                tests,
            )
            for name in timed
            if name != "fused"
        },
        "samples": batches,
        **({"control_misses": misses} if audit_controls else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--m", type=int, nargs="+", default=MS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--audit-controls",
        action="store_true",
        help="Time only the fused graph and record FP64 dot products at all BF16 control misses",
    )
    mode.add_argument(
        "--previous",
        type=Path,
        help="Compare both fused dispatchers using an earlier standalone solution.py",
    )
    args = parser.parse_args()
    if min(args.m) <= 0 or len(set(args.m)) != len(args.m):
        parser.error("supply distinct positive row counts")
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    fused = runpy.run_path(str(SOLUTION))["matmul_fp8"]
    previous = None
    sources = {"solution.py": SOLUTION}
    if args.previous:
        previous = runpy.run_path(str(args.previous))["matmul_fp8"]
        sources["previous"] = args.previous
    else:
        sources["separate.py"] = LESSON / "separate.py"
    info = inventory(args.snapshot)
    tasks = plan(info)
    weights = []
    for _, name, repeat in tasks:
        b, s = projection(name, args.snapshot, repeat)
        dense = (b.float() * s).bfloat16() if previous is None else None
        weights.append((b, s, dense))
    if sum(b.nbytes for b, _, _ in weights) != info["weight_bytes"]:
        raise ValueError("incomplete FP8 payload")
    comparisons_per_size = 2 if previous is None else 1
    stats = torch.cuda.get_device_properties(0)
    result = {
        "model": MODEL,
        "revision": info["revision"],
        "device": stats.name,
        "arch": stats.gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "weight_bytes": info["weight_bytes"],
        "kernels": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in sources.items()
        },
        "tasks": [{"layer": layer, "name": name} for layer, name, _ in tasks],
        "timer": "synchronized wall time in ms for all 52 projections",
        "tests": 0 if args.audit_controls else comparisons_per_size * len(args.m),
        "cases": [],
    }
    print(f"Loaded {len(tasks)} projections", file=sys.stderr, flush=True)
    for m in args.m:
        try:
            case = one_size(
                m, weights, fused, result["tests"], args.audit_controls, previous
            )
        except AssertionError as exc:
            case = {"m": m, "failed": str(exc)}
        result["cases"].append(case)
        print(m, case.get("failed", case.get("median_ms")), file=sys.stderr, flush=True)
    print(json.dumps(result, allow_nan=False))
    if any("failed" in case for case in result["cases"]):
        raise SystemExit("See the recorded validation failures")


if __name__ == "__main__":
    main()
