"""Search intermediate-batch BF16 heads on gfx1151 at native row pitches.

The power-of-two compact embedding and +64 padded projection have different
memory traffic. Keep the two control pairs distinct at every transfer.
"""

import argparse
from random import Random
from itertools import product
from collections import Counter
from plans import dump, rows
from addons import prune
from prepare import dims, shapes


def geometry(m, k):
    # Order K16 computations and stage 32..256 continuous input values per row.
    for bm, bn, bk, wm, wn, buf in product(
        (16, 32, 64, 128),
        (16, 32, 64, 128, 256),
        (32, 64, 128, 256),
        (1, 2, 4),
        (1, 2, 4, 8),
        (1, 2),
    ):
        waves = wm * wn
        if (
            bm < m
            or bm > 2 * m
            or waves > 8
            or bm % (16 * wm)
            or bn % (16 * wn)
            or k % (buf * bk)
        ):
            continue
        stride = waves * 256 // bk
        if bm % stride or bn % stride or (bm + bn) * bk * buf > 32768:
            continue
        if bm * bn // (waves * 32) > 80 or (m >= 64 and bn < 32):
            continue
        yield bm, bn, bk, wm, wn, buf


def choices(m, k, seed, limit):
    rng = Random(seed)
    options = list(geometry(m, k))
    if m == 16:
        for w in (8, 4, 16, 9, 3, 2, 1):
            if k % (w * 256):
                continue
            for chain, fold in [(1, 0), (2, 0), (1, 1)]:
                if fold and w & (w - 1):
                    continue
                yield dict(
                    kernel="packed",
                    fixed_k=1,
                    waves=w,
                    cols=1,
                    fold=fold,
                    cache=6,
                    chains=chain,
                )
    for index in range(limit):
        if index % len(options) == 0:
            rng.shuffle(options)
        bm, bn, bk, wm, wn, buf = options[index % len(options)]
        if index < len(options) and index % 2 == 0:
            schedule = int(buf == 2)
            ac = 0
            bc = 6
            cc = 3
            r = 1
            static = 1
            direct = 0
        else:
            schedule = rng.choice(
                [0, 1, 1, 2, 3, 5, 6, 7] + ([11, 12, 14] if buf == 2 else [])
            )
            bc = rng.choice((1, 3, 4, 5, 6, 6, 6))
            cc = rng.choice((3, 3, 0))
            ac = rng.choice((0, 0, 0, 1))
            r = rng.choice((0, 1, 1, 1, 3))
            static = rng.choice((0, 1, 2))
            direct = rng.choice((0, 0, 0, 0, 1)) if schedule < 5 else 0
        yield dict(
            kernel="pipeline",
            group_m=1,
            group_n=8,
            group_tile_m=bm,
            group_tile_n=bn,
            stage_k=bk,
            waves_m=wm,
            waves_n=wn,
            stages=buf,
            pad=-1,
            left_cache_modifier=ac,
            right_cache_modifier=bc,
            store_cache=cc,
            direct=direct,
            rotate=r,
            specialize=static,
            schedule=schedule,
        )


def build():
    table = {}
    for r in rows(["p0"]):
        if shapes[r["id"]]["kind"] != "head" or r["m"] < 16:
            continue
        key = r["route"]
        m, n, k, s = dims(key)
        if r["id"] not in (4, 5, 127, 128, 142, 143):
            continue
        count = 120 if r["id"] == 4 else 50
        table[key] = list(choices(m, k, 91448 + m + s, count))
    dump("head_band_raw", table)
    print(Counter(c["kernel"] for l in table.values() for c in l))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prune", action="store_true")
    if ap.parse_args().prune:
        prune("head_band")
    else:
        build()
