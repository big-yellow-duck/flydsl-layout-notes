"""Interleave complete forward graphs for FP8 lessons and BF16 reference paths."""

import argparse
import hashlib
import json
import math
import random
import runpy
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import flydsl
import torch
from fixtures import MODEL, PROJECTIONS, SNAPSHOT, activations, projection

ROOT = Path(__file__).resolve().parent
PROTOCOL_M = (1, 8, 16, 32, 64, 128, 256, 512, 1024)
PROTOCOL_WEIGHTS = ("out", "qkv", "qkvz")
SEEDS = (619, 2501, 5393)
ROTATION = 3


def paired_test(ratios, test_count):
    """A conservative order statistic for the paired median under independent samples."""
    values = sorted(x for seed in ratios for x in seed)
    # For Y ~ Binomial(n, 1/2), require P(Y < rank) <= 0.01 / comparisons.
    n = len(values)
    rank = 0
    cumulative = 0
    for i in range(n):
        cumulative += math.comb(n, i)
        if cumulative * 100 * test_count > 2**n:
            break
        rank += 1
    lower = values[rank - 1] if rank else 0
    medians = list(map(median, ratios))
    return {
        "paired_median": median(values),
        "seed_medians": medians,
        "lower_rank": rank,
        "lower": lower,
        "win": lower > 1.02 and min(medians) > 1.05,
    }


def capture(fns):
    # One replay visits three independent layers and includes every required launch.
    for fn in fns:
        fn()
    stream = torch.cuda.current_stream()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    for fn in fns:
        fn()
    graph.capture_end()
    graph.replay()
    stream.synchronize()
    return graph


def elapsed(graph, replays):
    stream = torch.cuda.current_stream()
    stream.synchronize()
    start = perf_counter_ns()
    for _ in range(replays):
        graph.replay()
    stream.synchronize()
    return (perf_counter_ns() - start) / (1000 * replays * ROTATION)


def load_modules(paths):
    result = {}
    for name, path in paths.items():
        result[name] = runpy.run_path(str(path))
    return result


def case(
    m, weights, dense, modules, rounds, replays, tests, include_resident, separate
):
    n, k = weights[0][0].shape
    a = [activations(m, k, SEEDS[0] + j) for j in range(ROTATION)]
    storage = [
        torch.full((m + 2, n), -99.0, dtype=torch.bfloat16, device="cuda") for _ in a
    ]
    outputs = [v[1:-1] for v in storage]
    graphs = {}
    measured = dict(modules)
    if separate:
        measured["separate"] = separate
    for name, module in measured.items():
        f = module["matmul_fp8"]
        graphs[name] = capture(
            [
                partial(f, x, b, s, out=c)
                for x, (b, s), c in zip(a, weights, outputs, strict=True)
            ]
        )
    if include_resident:
        graphs["resident"] = capture(
            [
                partial(torch.mm, x, w.T, out=c)
                for x, w, c in zip(a, dense, outputs, strict=True)
            ]
        )
    order = list(graphs)
    summaries = []

    def check(name, expected, factor=1.0):
        for out in outputs:
            out.fill_(float("nan"))
        graphs[name].replay()
        errors = []
        for idx, (out, ref, buf) in enumerate(
            zip(outputs, expected, storage, strict=True)
        ):
            ref = ref * factor
            torch.testing.assert_close(
                out.float(),
                ref,
                rtol=0.004,
                atol=0.0001,
                msg=lambda desc, idx=idx: f"{name}, layer {idx}, M={m}: {desc}",
            )
            if not (buf[[0, -1]] == -99).all().item():
                raise AssertionError("output sentinel changed")
            errors.append((out.float() - ref).abs().max().item())
        return max(errors)

    for seed in SEEDS:
        for i, x in enumerate(a):
            x.copy_(activations(m, k, seed + i))
        ref = [
            (x.float() @ b.float().T) * s for x, (b, s) in zip(a, weights, strict=True)
        ]
        if dense:
            resident_ref = [
                x.float() @ w.float().T for x, w in zip(a, dense, strict=True)
            ]
        references = {name: ref if name in modules else resident_ref for name in graphs}
        errors = {name: check(name, references[name]) for name in graphs}
        if seed == SEEDS[0]:
            # Graphs must actually consume both checkpoint tensors on replay.
            for b, _ in weights:
                b.view(torch.uint8).bitwise_xor_(128)
            try:
                for name in measured:
                    check(name, references[name], -1)
            finally:
                for b, s in weights:
                    b.view(torch.uint8).bitwise_xor_(128)
            for b, s in weights:
                s.mul_(0.5)
            try:
                for name in measured:
                    check(name, references[name], 0.5)
            finally:
                for b, s in weights:
                    s.mul_(2.0)
            for name in measured:
                check(name, references[name])
        for _ in range(2):
            for graph in graphs.values():
                graph.replay()
        torch.cuda.synchronize()
        samples = {name: [] for name in order}
        rng = random.Random(seed + m + n)
        orders = []
        for step in range(rounds):
            if step % 2 == 0:
                rng.shuffle(order)
            else:
                order.reverse()
            orders.append(order.copy())
            for name in order:
                samples[name].append(round(elapsed(graphs[name], replays), 4))
        summaries.append(
            {
                "seed": seed,
                "orders": orders,
                "us": samples,
                "max_abs_fp32_error": errors,
            }
        )
    medians = {
        name: median(x for batch in summaries for x in batch["us"][name])
        for name in graphs
    }

    def compare(left, right):
        ratios = [
            [l / r for l, r in zip(row["us"][left], row["us"][right], strict=True)]
            for row in summaries
        ]
        return paired_test(ratios, tests)

    last = list(modules)[-1]
    comparisons = {
        f"{left}/{right}": compare(left, right)
        for left, right in zip(modules, list(modules)[1:])
    }
    return {
        "m": m,
        "n": n,
        "k": k,
        "replays": replays,
        "median_us": medians,
        "comparisons": comparisons,
        "rounds": summaries,
        "schedules": {
            name: module["select_schedule"](m, n, k)
            for name, module in modules.items()
            if "select_schedule" in module
        },
        "resident_over_fused": compare("resident", last) if include_resident else None,
        "separate_over_fused": compare("separate", last) if separate else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        nargs="?",
        const=SNAPSHOT,
        type=Path,
        help="Use a local NVIDIA snapshot (default fixture is synthetic)",
    )
    parser.add_argument("--m", nargs="+", type=int, default=PROTOCOL_M)
    parser.add_argument(
        "--projections", nargs="+", choices=PROJECTIONS, default=PROTOCOL_WEIGHTS
    )
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--replays", type=int)
    parser.add_argument("--without-resident", action="store_true")
    parser.add_argument(
        "--separate",
        action="store_true",
        help="Also time per-replay FP8 decode to BF16 followed by torch.mm",
    )
    parser.add_argument(
        "--kernel",
        action="append",
        metavar="NAME=PATH",
        help="Order the lessons from first to last.",
    )
    opt = parser.parse_args()
    if (
        min(opt.m) <= 0
        or opt.rounds <= 0
        or (opt.replays is not None and opt.replays <= 0)
    ):
        parser.error("sizes, rounds and replays must be positive")
    paths = {
        p.parent.name[:2]: p for p in sorted(ROOT.glob("[0-9][0-9]-*/solution.py"))
    }
    if opt.kernel:
        paths = {
            name: Path(p) for name, p in (item.split("=", 1) for item in opt.kernel)
        }
    if (
        not paths
        or set(paths) & {"resident", "separate"}
        or (opt.kernel and len(paths) != len(opt.kernel))
    ):
        parser.error(
            "specify kernels with distinct names other than resident and separate"
        )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    modules = load_modules(paths)
    separate_path = ROOT / "separate.py"
    separate = runpy.run_path(str(separate_path)) if opt.separate else None
    stats = torch.cuda.get_device_properties(0)
    tests = (
        max(1, len(paths) - int(opt.without_resident) + int(opt.separate))
        * len(opt.projections)
        * len(opt.m)
    )
    report = {
        "device": stats.name,
        "arch": stats.gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "model": MODEL if opt.snapshot else "synthetic",
        "revision": opt.snapshot.resolve().name if opt.snapshot else None,
        "kernels": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in paths.items()
        },
        "separate": hashlib.sha256(separate_path.read_bytes()).hexdigest()
        if separate
        else None,
        "timer": "synchronized graph wall time, microseconds per projection",
        "rotation": ROTATION,
        "cases": [],
        "seeds": list(SEEDS),
        "rounds_per_seed": opt.rounds,
        "order": "shuffle on even-indexed rounds, reverse for odd-indexed rounds",
        "criterion": "each seed median above 1.05x and paired lower order statistic above 1.02x",
        "tests": tests,
    }
    for proj in opt.projections:
        weights = [projection(proj, opt.snapshot, j) for j in range(ROTATION)]
        dense = (
            []
            if opt.without_resident and not separate
            else [(b.float() * s).bfloat16() for b, s in weights]
        )
        for m in opt.m:
            replays = opt.replays or (3 if m <= 64 else 2 if m <= 256 else 1)
            row = case(
                m,
                weights,
                dense,
                modules,
                opt.rounds,
                replays,
                tests,
                not opt.without_resident,
                separate,
            )
            row["projection"] = proj
            row["scales"] = [s.item() for _, s in weights]
            report["cases"].append(row)
            print(
                proj,
                m,
                {k: round(v, 2) for k, v in row["median_us"].items()},
                {
                    k: (round(v["lower"], 2), v["win"])
                    for k, v in row["comparisons"].items()
                },
                file=sys.stderr,
                flush=True,
            )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
