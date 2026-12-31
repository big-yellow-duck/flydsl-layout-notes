"""Avoid a nearly empty final tile on Qwen4's 272×8192 HC projections.

Two 144-column CTAs or three 96-column CTAs cover 288 lanes of output.
The weight is reused across M, and each activation row is needed by each CTA.
Resident-wave count and K staging determine which layout wins on a given GPU.
"""

from itertools import product
import argparse
from random import Random


def geometry(m, n=272, k=8192):
    for bm, bn, bk, wm, wn, st in product(
        (48, 64, 96, 128, 144, 192),
        (144, 96, 48),
        (32, 64, 128),
        (1, 2, 3, 4),
        (1, 2, 3),
        (1, 2),
    ):
        # Only whole waves, equal 128-bit cooperative copies and legal LDS size.
        waves = wm * wn
        if bm > m or bm % (wm * 16) or bn % (wn * 16) or not 2 <= waves <= 12:
            continue
        if (
            (bm + bn) * bk * st > 32768
            or k % (bk * st)
            or bm * bn // (waves * 32) > 128
        ):
            continue
        stride = waves * 256 // bk
        if bm % stride or bn % stride or (bm * bn < 4096 and m >= 2048):
            continue
        yield bm, bn, bk, wm, wn, st


def presets(m, n=272, k=8192, limit=250):
    rng = Random(41417 + m)
    tiles = list(geometry(m, n, k))
    # The ordinary prefetch implementation is common across the labs.
    pool = []
    for geom in tiles:
        bm, bn, bk, wm, wn, st = geom
        for group, b, order in [(8, 1, 0), (-8, 0, 1), (4, 3, 1)]:
            choice = dict(
                kernel="prefetch",
                group_tile_m=bm,
                group_tile_n=bn,
                stage_k=bk,
                waves_m=wm,
                waves_n=wn,
                group_m=group,
                stages=st,
                pad=-1,
                schedule=order,
                right_cache_modifier=b,
            )
            pool.append(choice)
    rng.shuffle(pool)
    pool.sort(key=lambda v: v["group_tile_n"] != 144)
    return pool[:limit]


def search(m, n=272, k=8192):
    rng = Random(123487 + m)
    raw = presets(m, n, k, limit=100)
    pool = []
    for bm, bn, bk, wm, wn, st in geometry(m, n, k):
        base = dict(
            group_tile_m=bm,
            group_tile_n=bn,
            stage_k=bk,
            waves_m=wm,
            waves_n=wn,
            stages=st,
            pad=-1,
        )
        for gm, gn, order, ac, bc, rot, spec in [
            (8, 1, 0, 6, 0, 1, 1),
            (-4, 2, 1, 0, 1, 0, 2),
            (-8, 3, 3, 0, 0, 0, 0),
            (4, 2, 6, 6, 0, 3, 2),
            (8, 3, 7, 1, 1, 0, 1),
            (4, -2, 8, 0, 0, 1, 0),
            (-2, 2, 11, 6, 0, 0, 2),
            (-8, 3, 13, 0, 0, 0, 1),
            (8, -4, 15, 6, 0, 0, 0),
        ]:
            if order >= 10 and st != 2:
                continue
            pool.append(
                dict(
                    base,
                    kernel="pipeline",
                    left_cache_modifier=ac,
                    right_cache_modifier=bc,
                    group_m=gm,
                    group_n=gn,
                    schedule=order,
                    rotate=rot,
                    specialize=spec,
                    store_cache=3,
                )
            )
        if m <= 2048:
            for parts in (2, 4, 8):
                blocks = (m + bm - 1) // bm
                if (
                    parts * blocks * bm * n > 2**23
                    or parts * blocks * ((n + bn - 1) // bn) * wm * wn > 1600
                ):
                    continue
                pool.append(
                    dict(
                        base,
                        kernel="split_k",
                        parts=parts,
                        left_cache_modifier=6,
                        right_cache_modifier=0,
                        group_m=4,
                        schedule=1,
                        rotate=0,
                    )
                )
    rng.shuffle(pool)
    # Keep the longest probes bounded and still include every 144-column geometry.
    pool.sort(key=lambda v: v["group_tile_n"] != 144 and v["kernel"] != "split_k")
    raw.extend(pool[: (180 if m <= 2048 else 70)])
    return raw


def build():
    from plans import dump
    from collections import Counter

    table = {}
    for m in (128, 256, 512, 1024, 1856, 2048, 4096, 6336, 8192):
        table[f"gfx1151/{m}/272/8192/8256"] = search(m)
    print(Counter((c["kernel"], c["group_tile_n"]) for v in table.values() for c in v))
    dump("hc_tiles_raw", table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prune", action="store_true")
    if ap.parse_args().prune:
        from addons import prune

        prune("hc_tiles")
    else:
        build()
