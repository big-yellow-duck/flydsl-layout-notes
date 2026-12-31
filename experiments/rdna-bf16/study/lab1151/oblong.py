"""Tune WMMA tail waste, reuse and staging for HC down and GDN projections.

A width of 96 covers N=272 with three tiles. The reduction in masked work
only helps when there are enough independent waves and no VGPR spills.
"""

import json, csv, sys
from plans import dump, runs
from prepare import shapes
from panels import make


def geometries(m, n, k):
    for bm, bn, bk, wm, wn in [
        (128, 96, 64, 4, 2),
        (96, 96, 64, 3, 2),
        (96, 96, 64, 2, 2),
        (64, 96, 64, 2, 2),
        (64, 96, 128, 2, 2),
        (32, 96, 128, 1, 2),
        (96, 48, 128, 2, 3),
        (96, 48, 64, 2, 1),
        (64, 48, 64, 2, 1),
        (128, 48, 64, 4, 1),
        (32, 48, 128, 1, 1),
        (64, 48, 128, 2, 1),
        (32, 48, 128, 2, 1),
        (48, 48, 128, 1, 1),
        (48, 48, 128, 1, 3),
        (48, 48, 64, 1, 3),
        (48, 96, 64, 1, 2),
        (48, 32, 128, 1, 1),
        (96, 32, 128, 2, 1),
        (96, 64, 64, 2, 2),
        (96, 64, 128, 2, 2),
        (96, 128, 64, 2, 4),
        (96, 128, 64, 2, 2),
        (128, 128, 64, 4, 2),
        (128, 128, 64, 2, 4),
        (128, 64, 64, 2, 2),
        (128, 64, 128, 4, 2),
        (64, 64, 128, 2, 2),
        (64, 64, 64, 2, 2),
        (64, 64, 128, 2, 4),
        (64, 32, 128, 2, 2),
        (32, 32, 128, 1, 1),
    ]:
        if bm > m or bn > n or k % bk:
            continue
        if n > 1024 and (bm < 64 or bn < 64):
            continue
        if n == 272 and m >= 2048 and bn < 48:
            continue
        if n != 272 and bn == 48:
            continue
        if m >= 1024 and bm < 64 and n > 128:
            continue
        if n <= 128 and bm < 48 and m > 512:
            continue
        if bm % (16 * wm) or bn % (16 * wn) or 32 * wm * wn % (bk // 8):
            continue
        rows = 32 * wm * wn // (bk // 8)
        if bm % rows or bn % rows:
            continue
        for st in (1, 2):
            if (bm + bn) * bk * st > 32768 or k % (bk * st):
                continue
            yield bm, bn, bk, wm, wn, st


def generate(m, n, k):
    for bm, bn, bk, wm, wn, st in geometries(m, n, k):
        narrow = n <= 272
        gn = (n + bn - 1) // bn if narrow else 16
        for gm, order, a, b, cc, rot in [
            (4, 1, 0, 0, 3, 0),
            (-8, 3, 0, 1, 3, 0),
            (8, 5, 0, 0, 3, 0),
            (-4, 8, 0, 0, 0, 0),
            (8, 1, 6, 0, 0, 1),
            (4, 6, 0, 0, 3, 3),
        ]:
            if rot and not narrow:
                continue
            cfg = make(bm, bn, bk, wm, wn, st, gm, gn, order, a, b, cc, rot)
            if order >= 5:
                cfg.update(kernel="pipeline")
            yield cfg
        if bm < 64 or bn < 48:
            continue
        for walk, pace, order in [(1, 0, 1), (3, 4, 1), (2, -4, 4)]:
            yield dict(
                kernel="wmma_schedule",
                group_tile_m=bm,
                group_tile_n=bn,
                stage_k=bk,
                waves_m=wm,
                waves_n=wn,
                group_m=8,
                stages=st,
                pad=-1,
                schedule=order,
                traversal=walk,
                cadence=pace,
                right_cache_modifier=0,
            )
        if m < 256 or not narrow:
            continue
        for parts in (2, 4, 8):
            if n * parts * ((m + bm - 1) // bm) * bm > 2**22 or k % (bk * st * parts):
                continue
            if parts * ((m + bm - 1) // bm) * ((n + bn - 1) // bn) * wm * wn > 1200:
                continue
            yield dict(
                kernel="split_k",
                group_tile_m=bm,
                group_tile_n=bn,
                stage_k=bk,
                waves_m=wm,
                waves_n=wn,
                group_m=8,
                stages=st,
                pad=-1,
                schedule=1,
                parts=parts,
                right_cache_modifier=0,
            )


def create():
    plan = {}
    for sid in (155, 115, 114, 116, 117, 24, 109, 110, 120, 154, 126, 141):
        n, k = [int(shapes[sid][f]) for f in ("n", "k")]
        stride = k + 64 * (k % 1024 == 0)
        ms = (
            (64, 128, 256, 512, 1024, 2048, 4096, 8192)
            if n <= 272
            else (128, 256, 512, 1024, 2048, 8192)
        )
        for m in ms:
            values = list(generate(m, n, k))
            if sid not in (155, 115):
                values = values[:: 3 if n <= 4096 else 5]
            if values:
                plan[f"gfx1151/{m}/{n}/{k}/{stride}"] = values
    dump("oblong_raw", plan)


def prune():
    raw = json.loads((runs / "oblong_raw.json").read_bytes())
    accepted = {}
    bykey = {}
    with (runs / "isa_oblong.csv").open() as f:
        for row in csv.DictReader(f):
            combo = (row["key"], row["spec"])
            bad = any(
                int(row[f])
                for f in (
                    "private_segment_fixed_size",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "scratch",
                )
            )
            ok, digests = accepted.setdefault(combo, (True, []))
            digests.append(row["digest"])
            accepted[combo] = (ok and not bad, digests)
    for key, group in raw.items():
        seen = set()
        for spec in group:
            ok, machine = accepted[
                key, json.dumps(spec, sort_keys=True, separators=(",", ":"))
            ]
            if not ok or tuple(machine) in seen:
                continue
            bykey.setdefault(key, []).append(spec)
            seen.add(tuple(machine))
    dump("oblong_grid", bykey)
    dump(
        "oblong_sample",
        {
            k: v
            for k, v in bykey.items()
            if k in ["gfx1151/512/272/8192/8256", "gfx1151/128/9216/2048/2112"]
        },
    )


if __name__ == "__main__":
    if "--prune" in sys.argv:
        prune()
    else:
        create()
