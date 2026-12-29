"""Match active WMMA bands to the route count in each workgroup."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import RESULTS, SHAPES, append, digest
from compile_stripes import compile_one, initialize
from rank import projections, unique
from tune import rows


def layouts(ranks, model, side):
    # One representative of each height and number of cooperating waves.
    def frontier():
        for m in (128, 256, 512, 1024):
            found = ranks[model, m, side]
            yield from found[:3]
            for height, split in ((16, 4), (16, 8), (32, 2), (32, 4), (48, 2), (64, 2)):
                group = [c for c in found if c[0] == height and c[3] == split]
                yield from group[:1]

    def candidates():
        for layout in dict.fromkeys(frontier()):
            bm, key, _, split = layout
            for policy in (0, 128, 256, 384, 512, 640, 768, 896):
                if (bm == 16 and policy & 128) or (split == 1 and policy & 512):
                    continue
                yield (bm, key + 4 * policy, False, split)
            # Use 32 rows of capacity with a narrow path on light experts.
            if bm == 16 and split <= 4:
                yield (32, key + 4 * 128, False, split)
            if bm == 32:
                yield (48, key + 4 * 128, False, split)
        for m in (128, 256, 512, 1024):
            for bm, key, _, split in ranks[model, m, side][:2]:
                for policy in (1, 2, 4, 6):
                    for extra in (0, 256, 896 if bm > 16 else 768):
                        yield bm, key + 4 * (1024 * policy + extra), False, split

    yield from dict.fromkeys(candidates())


def layer_candidates(plans, stages, model, m):
    ranked = [p for p in plans if not p[2]]
    yield from ranked[:2]
    g, d, _, post = ranked[0]

    def nominees(side):
        found = stages[model, m, side]
        yield from found[:4]
        for flag in (128, 256, 512, 1024):
            yield from [c for c in found if ((c[1] - 100) // 4) & flag][:1]

    gates = unique(nominees("gate"), 8)
    downs = unique(nominees("down"), 8)
    for gate in gates:
        yield gate, d, False, post
    for down in downs:
        yield g, down, False, post
    for gate in gates[:3]:
        for down in downs[:3]:
            yield gate, down, False, post


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=Path, default=RESULTS / "stripes.jsonl")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    meta = {
        "source": digest(args.source),
        "kind": "adaptive",
        "driver": digest(__file__),
        "first": digest(args.first),
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["stage"] == "gate", tuple(r["config"])) for r in data}
    else:
        append(args.out, meta)
    ranks = projections([args.first])
    pending = [
        (name, side == "gate", cfg)
        for name in SHAPES
        for side in ("gate", "down")
        for cfg in layouts(ranks, name, side)
        if (name, side == "gate", cfg) not in done
    ]
    print(len(pending), "pending", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize,
        initargs=(args.source,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for j, record in enumerate(pool.map(compile_one, pending)):
            append(args.out, record)
            if j % 25 == 0:
                print(
                    j,
                    record["model"],
                    record["stage"],
                    record["vgpr_count"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
