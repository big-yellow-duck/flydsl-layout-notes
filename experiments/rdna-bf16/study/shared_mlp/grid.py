"""Offline spill check and per-device nomination for the two shared projections."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import random
from statistics import median
from unittest.mock import patch


def candidates(m, up):
    from .kernels import Tile

    rng = random.Random(7431 + 7 * m + up)
    grid = []
    for rows in dict.fromkeys([m, max(1, m // 2)]):
        if m % rows:
            continue
        for waves in (1, 2, 4, 8) if up else (1, 2):
            for lanes in (1, 2, 4, 8) if not up and waves == 1 else (1,):
                if up and rows >= 6 and waves == 1:
                    continue
                for j in range(7 if rows == m else 3):
                    c = Tile(
                        rows=rows,
                        waves=waves,
                        chains=1 if j == 0 else (2 if j < 4 else rng.choice([1, 2, 4])),
                        cache=6 if j < 4 else rng.choice((0, 1, 3, 6)),
                        reduction=1 if j < 3 else rng.choice((0, 1, 2)),
                        first=int(up and j % 2 == 0),
                        contiguous=int(up and 1 < waves < 8 and j == 3),
                        pack=lanes,
                        fold=int(waves > 1 and j in (2, 4, 5)),
                    )
                    if c not in grid:
                        grid.append(c)
    return grid


def geometry(m, pitch, up, width=512):
    import torch

    def x(rows, n, k=None):
        return torch.empty(rows, n, dtype=torch.bfloat16)[:, :k]

    return (
        (x(m, 2048), x(width * 2, pitch, 2048), x(1, pitch, 2048), x(m, width), x(m, 1))
        if up
        else (x(m, width), x(2048, width), x(m, 1), x(m, 2048))
    )


def compile_grid(args):
    import torch
    import flydsl.expr as fx
    import os
    from .kernels import compile_tile, parameters
    from lab1151.isa import inspect_code

    assert os.environ.get("FLYDSL_GPU_ARCH") == args.arch
    pitch = 2048 if args.arch == "gfx1201" else 2112
    plans = {}
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
        args.path.with_suffix(".isa.jsonl").open("x") as f,
    ):
        for m, up in product(args.ms, (True, False)):
            key = f"{args.arch}/{m}/" + ("up" if up else "down")
            width = 512 // args.tp
            inputs = geometry(m, pitch, up, width)
            specs = []
            seen = set()
            grid = [v for v in candidates(m, up) if up or v.waves <= width // 256]
            for c in grid:
                params = parameters(m, up, c, width)
                stats = inspect_code(compile_tile(up, inputs, params, fx.Stream(None)))
                assert stats["wavefront_size"] == 32 and stats["dot"] > 0
                good = not any(
                    stats[k]
                    for k in (
                        "private_segment_fixed_size",
                        "vgpr_spill_count",
                        "sgpr_spill_count",
                        "scratch",
                    )
                )
                fresh = stats["digest"] not in seen
                seen.add(stats["digest"])
                if good and fresh:
                    specs.append(asdict(c))
                print(
                    json.dumps(
                        dict(
                            key=key, config=asdict(c), accepted=good and fresh, **stats
                        )
                    ),
                    file=f,
                    flush=True,
                )
            assert specs
            plans[key] = specs
            print(key, len(specs), "/", len(grid), flush=True)
    args.path.write_text(json.dumps(plans, indent=2, sort_keys=True) + "\n")


def nominate(args):
    source = json.loads(args.plan.read_bytes())
    grades = {k: [] for k in source}
    for path in args.runs:
        rows = {k: [] for k in source}
        for l in path.read_text().splitlines():
            r = json.loads(l)
            k = r["key"]
            scores = [median(s) for s in r["times"]["rotate"]]
            ctrl = min(scores[:2])
            for spec, t in zip(r["specs"], scores[2:], strict=True):
                rows[k].append((spec, t / ctrl))
        for k, values in rows.items():
            assert [v[0] for v in values] == source[k]
            grades[k].append([v[1] for v in values])
    result = {}
    for key, values in grades.items():
        ranking = sorted(
            range(len(source[key])), key=lambda i: max(g[i] for g in values)
        )
        top = ranking[0]
        result[key] = [source[key][i] for i in ranking[: args.keep]]
        print(key, round(100 * (1 - max(g[top] for g in values)), 2), result[key][0])
    args.path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("compile", "nominate"))
    p.add_argument("path", type=Path)
    p.add_argument("--tp", type=int, choices=(1, 2), default=1)
    p.add_argument("--arch", default="gfx1151")
    p.add_argument(
        "--ms",
        type=lambda v: list(map(int, v.split(","))),
        default=[1, 8, 4, 2, 3, 5, 6, 7],
    )
    p.add_argument("--plan", type=Path)
    p.add_argument("--runs", type=Path, nargs="+")
    p.add_argument("--keep", type=int, default=1)
    args = p.parse_args()
    (compile_grid if args.mode == "compile" else nominate)(args)
