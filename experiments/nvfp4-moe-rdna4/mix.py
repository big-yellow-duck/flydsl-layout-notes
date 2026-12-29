"""Compare a worklist on just one projection with sorting both, or neither."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from rank import canonical, unique
from tune import best, rows, variants


def mixed(gp, dp):
    g, _, gd, head = gp
    _, d, dd, end = dp
    assert gd != dd
    # The two projections must agree on the format of each FP8 buffer.
    n, post = divmod(head, 1 << 18)
    if gd:
        n = end >> 18
        if g[3] < 0:
            # Fused activation conversion needs no launch for the input.
            n = 0
            post = 0
    return canonical((g, d, False, (n << 18) + (post // 8192) * 8192 + (end % 8192)))


def plans(model, m, table, pool):
    current = table[model, m]
    yield from current

    def choices(direct, idx):
        out = {}
        for t in unique((m, 16 if direct else 32, 8 if direct else 64, 32, 128), 5):
            for p in [*table[model, t], *pool.get((model, t), [])[:30]]:
                if p[2] != direct:
                    continue
                tile = p[idx]
                if not direct and not (
                    len(tile) == 4 and (tile[0] < 16 or tile[1] >= 100)
                ):
                    continue
                out.setdefault(tile, p)
        return list(out.values())[:5]

    for direction in (False, True):
        left = choices(direction, 0)
        right = choices(not direction, 1)
        for i, g in enumerate(left):
            for j, d in enumerate(right):
                if min(i, j) > 2:
                    continue
                yield mixed(g, d)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=RESULTS / "thirteenth.jsonl")
    parser.add_argument(
        "--first",
        type=Path,
        nargs="+",
        default=[
            RESULTS / f"{n}.jsonl"
            for n in ("shortlist", "combine", "confirmed", "tiny")
        ],
    )
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--time-us", type=int, default=6400)
    args = parser.parse_args()
    baseline = decisions(args.base)
    pool = best(args.first)
    mod = load(args.source)
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "base": digest(args.base),
        "first": [digest(t) for t in args.first],
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, meta)
    for name in args.models:
        for m in args.ms:
            key = name, m
            if key in done:
                continue
            options = list(dict.fromkeys(plans(name, m, baseline, pool)))
            case = matched_inputs(name, m, mib=256)
            assert samples(name, m)["counts"] == case[-2]
            random.Random(case[-1]).shuffle(options)
            result = variants(mod, name, m, case, options, args.rounds, args.time_us)
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
