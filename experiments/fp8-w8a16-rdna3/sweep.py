"""Screen candidate geometries with rotating projections. Use benchmark.py for promotion."""

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

LESSON = (
    Path(__file__).resolve().parents[2]
    / "lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16"
)
sys.path.insert(0, str(LESSON))
from fixtures import PROJECTIONS, SNAPSHOT, activations, projection

GROUPS = (
    "direct",
    "dot",
    "short",
    "medium",
    "large",
    "pipeline",
    "boundaries",
    "overlap",
    "split",
    "finalists",
    "rotate",
    "fences",
    "occupancy",
    "irregular",
    "clusters",
)


def candidates(group, m):
    if group == "irregular":
        # Compare three 128-row tiles with a partially occupied 256-row tile.
        for bm, bn, wm, wn in [
            (128, 128, 2, 2),
            (128, 128, 4, 2),
            (128, 128, 2, 4),
            (128, 256, 2, 4),
            (128, 64, 4, 1),
            (256, 128, 4, 2),
        ]:
            rows = math.ceil(m / bm)
            for g in sorted({1, rows}):
                for swizzle in (False, True):
                    for rotate in (0, 2):
                        slots = 2 if bn == 64 else 1
                        yield (
                            "overlap",
                            (bm, bn, 64, wm, wn, slots, g, swizzle, 4, False, rotate),
                        )
    if group == "clusters":
        for bm, bn, wm, wn in [(256, 128, 4, 2), (128, 128, 2, 2)]:
            for fence in (4, *range(14, 30)):
                yield (
                    "overlap",
                    (bm, bn, 64, wm, wn, 1, min(4, m // bm), False, fence, False, 2),
                )

    if group == "occupancy":
        for bm, bn, wm, wn in [
            (256, 128, 4, 2),
            (128, 256, 2, 4),
            (128, 128, 2, 2),
            (128, 128, 2, 4),
            (128, 128, 4, 2),
            (256, 256, 4, 4),
            (256, 128, 4, 4),
            (128, 256, 4, 4),
            (256, 64, 4, 1),
            (512, 128, 8, 2),
            (512, 64, 8, 1),
        ]:
            for bk in (32, 64):
                if bk * bn % (16 * 32 * wm * wn):
                    continue
                for swiz in (True, False):
                    if (bk if swiz else bk + 8) * (bm + bn) > 32768:
                        continue
                    for rot in (0, 2):
                        yield (
                            "overlap",
                            (
                                bm,
                                bn,
                                bk,
                                wm,
                                wn,
                                1,
                                min(4, m // bm),
                                swiz,
                                4,
                                False,
                                rot,
                            ),
                        )
    if group == "fences":
        for bk, slots in [(64, 1), (32, 2)]:
            for fence in (1, *range(4, 14)):
                for ahead in (False, True):
                    yield (
                        "overlap",
                        (
                            256,
                            128,
                            bk,
                            4,
                            2,
                            slots,
                            min(4, m // 256),
                            False,
                            fence,
                            ahead,
                            2,
                        ),
                    )
    if group == "rotate":
        for bm, bn, wm, wn in [
            (256, 128, 4, 2),
            (128, 256, 2, 4),
            (128, 128, 4, 2),
            (128, 128, 2, 2),
            (128, 128, 2, 4),
        ]:
            for shift in (0, 1, 2, 4):
                yield (
                    "overlap",
                    (bm, bn, 64, wm, wn, 1, min(4, m // bm), False, 1, False, shift),
                )
    if group == "finalists":
        if m <= 128:
            for bm, bn, bk, wm, wn, slots, swiz in [
                (64, 64, 128, 2, 2, 1, True),
                (64, 128, 64, 2, 2, 2, False),
                (128, 64, 64, 4, 1, 2, False),
                (128, 128, 64, 2, 4, 1, False),
                (128, 64, 64, 4, 1, 2, True),
                (128, 128, 64, 4, 2, 1, True),
            ]:
                for fence in (0, 1):
                    yield "overlap", (bm, bn, bk, wm, wn, slots, 1, swiz, fence, False)
        else:
            for bm, bn, bk, wm, wn, swiz in [
                (256, 128, 64, 4, 2, False),
                (256, 128, 64, 4, 2, True),
                (128, 128, 64, 4, 2, True),
                (128, 128, 64, 2, 2, False),
                (128, 256, 64, 2, 4, False),
                (256, 256, 64, 4, 4, True),
                (256, 64, 64, 4, 1, False),
                (128, 128, 64, 2, 4, False),
            ]:
                for g in (1, 2, 4):
                    if g * bm > m:
                        continue
                    yield "overlap", (bm, bn, bk, wm, wn, 1, g, swiz, 1, False)
    if group == "split":
        bm = m
        for bn in (16, 32, 64):
            for bk in (64, 128, 256):
                for wm in (1, 2, 4):
                    if bm // wm < 16 or bm // wm > 64:
                        continue
                    threads = 32 * wm
                    if (bn * bk) % (threads * 16) or (bm * bk) % (threads * 8):
                        continue
                    if max(bn, bm) * bk > threads * 160:
                        continue
                    for split in (1, 2, 4):
                        for swizzle in (True, False):
                            sizes = (bm + bn) * (bk if swizzle else bk + 8) * 2
                            slots = min(
                                2,
                                (65536 // split - (bm * bn * 4 if split > 1 else 0))
                                // sizes,
                            )
                            if slots < 1:
                                continue
                            yield (
                                "pipeline",
                                (bm, bn, bk, wm, 1, slots, 1, swizzle, 1, False, split),
                            )
    if group == "overlap":
        for bm, bn, bk, wm, wn, slots, x in [
            (128, 128, 64, 4, 2, 1, True),
            (128, 128, 64, 4, 2, 2, True),
            (128, 128, 64, 2, 4, 1, True),
            (128, 128, 64, 2, 2, 1, False),
            (128, 128, 32, 2, 2, 2, False),
            (128, 128, 32, 2, 4, 2, True),
            (128, 256, 64, 2, 4, 1, False),
            (128, 256, 64, 4, 4, 1, True),
            (256, 128, 64, 4, 2, 1, False),
            (256, 128, 64, 4, 4, 1, True),
            (256, 256, 32, 4, 4, 1, False),
            (256, 256, 64, 4, 4, 1, True),
            (128, 64, 64, 4, 1, 2, True),
        ]:
            for fence in (0, 1, 2, 3):
                for ahead in (True, False):
                    yield (
                        "overlap",
                        (bm, bn, bk, wm, wn, slots, min(4, m // bm), x, fence, ahead),
                    )
    if group == "boundaries":
        for lanes, u, cols, waves in [
            (32, 1, 1, 1),
            (32, 2, 1, 4),
            (16, 2, 1, 4),
            (32, 1, 2, 2),
            (16, 1, 2, 1),
        ]:
            for rows in [r for r in (4, 8, 12, 16) if r >= m or r * 2 == m]:
                yield "dotlut", (rows, lanes, u, cols, waves)
        for bm, bn, bk, wm, wn in [
            (16, 16, 128, 1, 1),
            (16, 32, 128, 1, 1),
            (32, 16, 64, 1, 1),
            (32, 32, 64, 1, 1),
            (32, 16, 128, 1, 1),
            (32, 32, 128, 1, 1),
            (16, 64, 128, 1, 2),
        ]:
            for style in (True, False):
                yield "pipeline", (bm, bn, bk, wm, wn, 2, 1, style, 1, False)
    if group == "pipeline":
        if m <= 32:
            shapes = [
                (16, 32, 64, 1, 1),
                (16, 64, 64, 1, 2),
                (32, 32, 64, 1, 1),
                (32, 64, 64, 1, 2),
                (32, 128, 64, 1, 4),
                (32, 64, 128, 1, 2),
                (32, 64, 32, 1, 1),
            ]
        elif m <= 64:
            shapes = [
                (64, 32, 64, 2, 1),
                (64, 64, 64, 2, 2),
                (64, 128, 64, 2, 2),
                (64, 128, 64, 2, 4),
                (64, 64, 128, 2, 2),
                (64, 64, 32, 2, 1),
                (64, 128, 32, 2, 2),
            ]
        elif m <= 128:
            shapes = [
                (128, 64, 64, 2, 2),
                (128, 64, 64, 4, 1),
                (128, 64, 32, 4, 1),
                (128, 64, 32, 2, 2),
                (128, 128, 32, 2, 2),
                (128, 128, 64, 2, 2),
                (128, 128, 64, 4, 2),
                (128, 128, 64, 2, 4),
                (128, 256, 64, 2, 4),
            ]
        else:
            shapes = [
                (128, 64, 32, 2, 2),
                (128, 64, 64, 2, 2),
                (128, 128, 32, 2, 2),
                (128, 128, 32, 4, 2),
                (128, 128, 64, 2, 2),
                (128, 128, 64, 4, 2),
                (128, 128, 64, 2, 4),
                (128, 256, 32, 2, 4),
                (128, 256, 64, 2, 4),
                (256, 128, 32, 4, 2),
                (256, 128, 64, 4, 2),
                (256, 128, 64, 4, 4),
                (256, 256, 32, 4, 4),
                (256, 256, 64, 4, 4),
            ]
        for bm, bn, bk, wm, wn in shapes:
            for swizzle in (False, True):
                max_slots = min(2, 32768 // ((bm + bn) * (bk if swizzle else bk + 8)))
                if not max_slots:
                    continue
                for slots in range(max_slots, 0, -1):
                    if slots == 1 and max_slots == 2 and bk == 32:
                        continue
                    for early, unroll in [(False, 1), (True, 1), (True, 2)]:
                        if unroll == 2 and slots == 1:
                            continue
                        g = min(4, max(1, m // bm))
                        yield (
                            "pipeline",
                            (bm, bn, bk, wm, wn, slots, g, swizzle, unroll, early),
                        )
    if group == "direct":
        for packed in (False, True):
            for u in (1, 2, 4, 8):
                yield "direct", (16, 16, u, packed, 1)
    if group == "dot":
        for rows in sorted({m, max(1, math.ceil(m / 2))}):
            for lanes, u, cols, waves in [
                (32, 1, 1, 4),
                (32, 2, 1, 4),
                (16, 2, 1, 4),
                (16, 4, 1, 4),
                (32, 1, 2, 2),
                (32, 1, 2, 4),
                (32, 1, 2, 1),
                (16, 1, 2, 1),
                (16, 1, 2, 4),
                (8, 2, 1, 4),
                (16, 1, 4, 1),
                (32, 1, 4, 1),
                (8, 1, 4, 1),
                (16, 1, 2, 8),
                (32, 1, 1, 8),
                (32, 1, 1, 1),
            ]:
                if rows * cols <= 48 and rows <= 24 and rows * u <= 32:
                    yield "dot", (rows, lanes, u, cols, waves)
    if group in ("medium", "large", "short"):
        tiles = {
            "short": [
                (16, 16, 1, 1),
                (16, 32, 1, 1),
                (16, 64, 1, 2),
                (16, 128, 1, 4),
                (32, 16, 1, 1),
                (32, 32, 1, 1),
                (32, 64, 1, 2),
                (32, 64, 1, 1),
                (32, 128, 1, 4),
                (32, 128, 1, 2),
            ],
            "medium": [
                (32, 32, 1, 1),
                (32, 64, 1, 2),
                (32, 128, 1, 4),
                (64, 16, 2, 1),
                (64, 32, 2, 1),
                (64, 32, 1, 1),
                (64, 64, 2, 1),
                (64, 64, 2, 2),
                (64, 128, 2, 2),
                (64, 128, 2, 4),
                (64, 256, 2, 4),
                (128, 32, 2, 1),
                (128, 64, 2, 2),
                (128, 64, 4, 1),
                (128, 128, 2, 2),
                (128, 128, 2, 4),
                (128, 128, 4, 2),
            ],
            "large": [
                (64, 64, 2, 1),
                (64, 128, 2, 2),
                (128, 32, 2, 1),
                (128, 64, 2, 1),
                (128, 64, 2, 2),
                (128, 64, 4, 1),
                (128, 128, 2, 2),
                (128, 128, 4, 2),
                (128, 128, 2, 4),
                (128, 256, 2, 4),
                (128, 256, 4, 4),
                (256, 64, 4, 1),
                (256, 128, 4, 2),
                (256, 128, 4, 4),
                (256, 256, 4, 4),
                (256, 128, 8, 2),
            ],
        }[group]
        for bm, bn, wm, wn in tiles:
            threads = 32 * wm * wn
            for bk in (32, 64, 128):
                if (bn * bk) % (threads * 16) or (bm * bk) % (threads * 8):
                    continue
                if max(bn, bm) * bk > threads * 80:
                    continue
                for slots in (1, 2):
                    if slots * (bm + bn) * (bk + 8) > 32768:
                        continue
                    for g in (1, 2, 4, 8) if group == "large" else (1,):
                        if g * bm > max(bm, m) or g > 4:
                            continue
                        yield "staged", (bm, bn, bk, wm, wn, slots, g, False)


def capture(fns):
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


def timed(graph, count, repeat):
    stream = torch.cuda.current_stream()
    stream.synchronize()
    start = perf_counter_ns()
    for _ in range(repeat):
        graph.replay()
    stream.synchronize()
    return (perf_counter_ns() - start) / (count * repeat * 1000)


def screen(proj, m, weights, groups, rounds, repeat):
    n, k = weights[0][0].shape
    a = [activations(m, k, 233 + i) for i in range(len(weights))]
    ref = [(x.float() @ b.float().T) * s for x, (b, s) in zip(a, weights, strict=True)]
    out = [torch.empty((m, n), dtype=torch.bfloat16, device="cuda") for _ in a]

    def prepare(mod, cfg):
        if mod == "dotlut":
            f = partial(import_module("dot").matmul_fp8, lut=True)
        else:
            f = import_module(mod).matmul_fp8
        fns = [
            partial(f, x, b, s, out=y, config=cfg)
            for x, (b, s), y in zip(a, weights, out, strict=True)
        ]
        graph = capture(fns)
        for y in out:
            y.fill_(float("nan"))
        graph.replay()
        for y, r in zip(out, ref, strict=True):
            torch.testing.assert_close(y.float(), r, rtol=0.004, atol=0.0001)
        return graph

    cases = dict.fromkeys(pair for g in groups for pair in candidates(g, m))
    print(proj, m, len(cases), file=sys.stderr, flush=True)
    graphs = {}
    samples = defaultdict(list)
    for idx, key in enumerate(cases):
        graph = prepare(*key)
        graphs[key] = graph
        if not idx % 20:
            print(f"  compiled {idx + 1}/{len(cases)}", file=sys.stderr, flush=True)
    rng = random.Random(189 + m)
    order = list(cases)
    for i in range(rounds):
        rng.shuffle(order)
        for key in order:
            samples[key].append(round(timed(graphs[key], len(a), repeat), 3))
    rows = sorted(
        (
            {"kernel": name, "config": cfg, "us": times}
            for (name, cfg), times in samples.items()
        ),
        key=lambda r: median(r["us"]),
    )
    print(
        [(row["config"], median(row["us"])) for row in rows[:5]],
        file=sys.stderr,
        flush=True,
    )
    return {"projection": proj, "m": m, "n": n, "k": k, "results": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", choices=GROUPS)
    p.add_argument("--m", type=int, nargs="+", required=True)
    p.add_argument(
        "--projections", nargs="+", choices=PROJECTIONS, default=["qkv", "out"]
    )
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--replays", type=int, default=2)
    p.add_argument("--rotation", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--snapshot", default=None, nargs="?", const=SNAPSHOT)
    args = p.parse_args()
    if min(args.m) <= 0 or min(args.rounds, args.replays) <= 0:
        p.error("M, rounds and replays must be positive")
    if "split" in args.groups and any(m not in (32, 64, 128) for m in args.m):
        p.error("the split grid has M equal to 32, 64 or 128")
    if "occupancy" in args.groups and min(args.m) < 512:
        p.error("the occupancy grid starts at M=512")
    if (
        set(args.groups) & {"rotate", "fences", "overlap", "clusters"}
        and min(args.m) < 256
    ):
        p.error("the large overlap grids start at M=256")
    if "dot" in args.groups and max(args.m) > 32:
        p.error("the dot grid covers at most 32 rows")
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    for proj in args.projections:
        weights = [projection(proj, args.snapshot, i) for i in range(args.rotation)]
        for m in args.m:
            row = screen(proj, m, weights, args.groups, args.rounds, args.replays)
            row.update(
                rotation=args.rotation,
                replays=args.replays,
                real=args.snapshot is not None,
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
