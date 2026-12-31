"""Test the global-read lookahead with full and partial WMMA tiles."""

import json, csv, sys
from collections import defaultdict
from random import Random

from plans import dump, runs
from prepare import shapes
from panels import make

tiles = [
    (128, 128, 64, 4, 2),
    (128, 128, 64, 2, 4),
    (128, 128, 32, 4, 2),
    (128, 128, 32, 2, 4),
    (128, 128, 32, 2, 2),
    (64, 128, 64, 2, 2),
    (128, 64, 64, 2, 2),
    (128, 64, 64, 4, 2),
    (64, 128, 64, 2, 4),
    (64, 64, 64, 2, 2),
    (64, 64, 128, 2, 2),
    (64, 96, 64, 2, 2),
    (96, 64, 64, 2, 2),
    (96, 128, 64, 2, 4),
    (128, 96, 64, 4, 2),
    (96, 96, 64, 2, 2),
    (32, 64, 128, 1, 2),
    (32, 128, 64, 1, 4),
    (64, 32, 128, 2, 1),
    (128, 32, 64, 4, 1),
    (128, 256, 32, 4, 4),
    (256, 128, 32, 4, 4),
    (96, 128, 32, 2, 2),
    (128, 96, 32, 2, 2),
]


def grid(m, n, k):
    for tile in tiles:
        bm, bn, bk, wm, wn = tile
        if bm > m or (m >= 128 and bm < 64) or (n >= 2048 and bn < 64):
            continue
        if m >= 256 and bm == 64 and bn == 64 and n >= 2048:
            continue
        if (bm + bn) * bk > 16384 or k % (2 * bk):
            continue
        if (
            bm % (wm * 16)
            or bn % (wn * 16)
            or bm % (wm * wn * 256 // bk)
            or bn % (wm * wn * 256 // bk)
        ):
            continue
        for order in range(11, 17):
            for gm, gn, ac, bc, cc in [
                (-8, 16, 0, 1, 3),
                (8, 8, 0, 0, 3),
                (-4, -8, 0, 0, 0),
                (4, 16, 0, 6, 3),
            ]:
                yield dict(make(*tile, 2, gm, gn, order, ac, bc, cc), kernel="pipeline")


def key(sid, m):
    row = shapes[sid]
    n, k = int(row["n"]), int(row["k"])
    return f"gfx1151/{m}/{n}/{k}/{k + 64 if k % 1024 == 0 else k}", n, k


def plan():
    data = {}
    pilot = {}
    for sid, ms in [
        (109, [32, 64, 128, 256, 512, 2048, 8192]),
        (110, [128, 512, 2048]),
        (119, [512, 2048]),
        (24, [256, 512, 2048, 8192]),
        (117, [128, 512, 2048]),
        (116, [128, 512, 2048]),
        (111, [512, 2048]),
        (112, [512, 2048]),
        (126, [128, 512, 2048]),
        (141, [128, 512, 2048]),
        (155, [128, 512, 2048]),
    ]:
        for m in ms:
            route, n, k = key(sid, m)
            options = list(grid(m, n, k))
            if sid == 109 and m in (64, 512, 2048):
                data[route] = options
            else:
                data[route] = Random(n + m).sample(
                    options, min(len(options), 154 if m < 4096 else 48)
                )
    for sid, m in [(111, 64), (126, 127), (109, 512), (155, 2048)]:
        route, n, k = key(sid, m)
        sample = []
        for start in [0, 24, 48]:
            sample.extend(list(grid(m, n, k))[start : start + 24 : 4])
        pilot[route] = sample
    dump("ahead_raw", data)
    dump("ahead_sample", pilot)


def prune():
    data = json.loads((runs / "ahead_raw.json").read_bytes())
    eligible = defaultdict(list)
    seen = set()
    with (runs / "isa_ahead.csv").open() as f:
        for r in csv.DictReader(f):
            pair = (r["key"], r["digest"])
            if pair in seen:
                continue
            if any(
                int(r[s])
                for s in [
                    "scratch",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                ]
            ):
                continue
            seen.add(pair)
            eligible[r["key"]].append(json.loads(r["spec"]))
    assert set(eligible) == set(data)
    dump("ahead_grid", eligible)


if __name__ == "__main__":
    prune() if "--prune" in sys.argv else plan()
