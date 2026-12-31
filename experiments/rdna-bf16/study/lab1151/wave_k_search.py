"""Compile and prune wave-local K candidates before a compact weight race."""

from collections import Counter
from itertools import product
from pathlib import Path
import csv
import json
import random
import sys

ROOT = Path(__file__).resolve().parent / "runs"


def config(bm, bn, bk, w, rot, cont, order, cache, sw):
    return dict(
        kernel="wave_k",
        tile_m=bm,
        tile_n=bn,
        stage_k=bk,
        waves_k=w,
        cache=cache,
        contiguous=cont,
        rotate=rot,
        schedule=order,
        swizzle=sw,
    )


def candidates():
    rand = random.Random(889723)
    for bm, bn, bk, w in product(
        (16, 32, 64), (16, 32, 64, 128), (32, 64, 128, 256), (1, 2, 4, 8)
    ):
        size = 2 * w * (bm + bn) * bk + (4 * bm * bn * w if w > 1 else 16)
        if size > 65536 or bm * bn > 2048 or (bm + bn) * bk > 8192:
            continue
        yield config(bm, bn, bk, w, 1, 0, 0, 6, 1)
        yield config(bm, bn, bk, w, 0, 0, 1, 6, 1)
        if w > 1:
            yield config(bm, bn, bk, w, w, 1, 1, 6, 1)
        yield config(
            bm,
            bn,
            bk,
            w,
            rand.choice([0, 1, 3, 5, 7]),
            rand.randrange(2) if w > 1 else 0,
            2,
            rand.choice([0, 1, 3, 6]),
            1,
        )
        if bk == 32 or bk == 64:
            yield config(bm, bn, bk, w, 3, 0, 1, 6, 0)


def refine():
    rng = random.Random(951437)
    for bm, bn, bk, w, da in product(
        (16, 32, 64), (16, 32), (32, 64, 128, 256), (1, 2, 4, 8), (0, 1)
    ):
        size = (
            (16 if da else 2 * w * bm * bk)
            + 2 * w * bn * bk
            + (4 * bm * bn * w if w > 1 else 16)
        )
        if (
            size > 65536
            or (bm * (not da) + bn) * bk > 8192
            or (w == 1 and da and bk >= 128)
        ):
            continue
        count = (
            5 if bn == 32 else (16 if bm > 16 and w >= 2 and bk in (32, 64, 128) else 8)
        )
        options = set()
        for i in range(count):
            order = rng.choice([0, 1, 1, 1, 2])
            cont = rng.choice([0, 1, 1]) if w > 1 else 0
            rot = rng.choice([1, 2, 3, 4, 5, w, w, 7, 8])
            ac = rng.choice([0, 0, 0, 1, 3])
            bc = rng.choice([0, 1, 3, 4, 5, 6, 6, 6])
            cc = rng.choice([3, 3, 3, 0])
            unroll = int(w >= 4 and rng.randrange(3) == 0)
            if i < 4:
                cont = int(w > 1)
                order, rot, ac, bc, cc = (
                    1,
                    (w if i < 2 else (3 if i == 2 else 7)),
                    0,
                    6,
                    3,
                )
                unroll = int(i == 1 and w >= 2)
            if unroll and (bm > 32 and w == 2 or bn > 16 and w < 4):
                continue
            key = (order, cont, rot, ac, bc, cc, unroll)
            if key in options:
                continue
            options.add(key)
            yield dict(
                config(bm, bn, bk, w, rot, cont, order, bc, 1),
                direct_a=da,
                cache_a=ac,
                store_cache=cc,
                unroll=unroll,
            )


def prune(name):
    with (ROOT / f"isa_{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    plans = json.loads((ROOT / (name + "_raw.json")).read_text())
    assert len(rows) == len(next(iter(plans.values())))
    good = {}
    for r in rows:
        if any(
            int(r[k])
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch",
                "private_segment_fixed_size",
            )
        ):
            continue
        c = json.loads(r["spec"])
        assert int(r["wmma"]) > 0 and int(r["wavefront_size"]) == 32
        good.setdefault(r["digest"], c)
    candidates = list(good.values())
    print(len(rows), len(good), Counter(c["waves_k"] for c in candidates))
    assert candidates
    table = {}
    for m in (16, 32, 64):
        items = [
            c
            for c in candidates
            if c["tile_m"] == m
            or (c["tile_m"] == m // 2 and (c["waves_k"] == 1 or c["tile_n"] == 16))
        ]
        table[f"gfx1151/{m}/248320/2048/2048"] = items
    return table


if __name__ == "__main__":
    name = sys.argv[1]
    if sys.argv[2] == "raw":
        fname = name + "_raw"
        table = {
            "gfx1151/32/248320/2048/2048": list(
                refine() if name == "wave_fast" else candidates()
            )
        }
    else:
        fname = name + "_grid"
        table = prune(name)
    print(fname, {k: len(v) for k, v in table.items()})
    (ROOT / (fname + ".json")).write_text(
        json.dumps(table, sort_keys=True, indent=2) + "\n"
    )
