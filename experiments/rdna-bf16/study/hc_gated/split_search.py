"""Small-M K-split pilot spanning all legal partition counts."""

import argparse
import itertools
import random
from pathlib import Path
from .plans import ARCHES, route_key, pack
from .split import SplitConfig
from .review import packed, save


def splits(arch, m, n):
    rng = random.Random(99117 + 13 * m + int(arch[3:]))
    options = {}
    for bm, wk, u, act in itertools.product(
        (16, 32, 48), (1, 2, 4, 8), (1, 2, 4, 8), (False, True)
    ):
        if bm > 16 and bm > m + 8 or bm * wk > 256 or u * wk > 16 or (act and u > 4):
            continue
        for j in range(3):
            option = SplitConfig(
                tile_m=bm,
                waves_k=wk,
                unroll=u,
                contiguous=bool(j % 2 and wk > 1),
                silu=act,
                cache=rng.choice([0, 1, 3] if arch == "gfx1201" else [0, 1, 6]),
                early_x=bool(rng.randrange(2)),
                row_first=bool(m > bm and rng.randrange(2)),
            )
            key = pack("split", option)
            options[packed(key)] = key
    variants = list(options.values())
    rng.shuffle(variants)
    # A first pass covers all tile sizes and all K splits in both SiLU modes.
    variants.sort(key=lambda v: abs(v["unroll"] * v["waves_k"] - 8))
    pool = {}
    for v in variants:
        pool.setdefault((v["tile_m"], v["waves_k"], v["silu"]), v)
    rng.shuffle(variants)
    return list({packed(v): v for v in [*pool.values(), *variants]}.values())[:n]


def main(args):
    cases = {}
    for m in args.ms:
        key = route_key(args.arch, m, 272)
        cases[key] = splits(args.arch, m, args.limit)
    save(args.out, cases)
    print(len(cases), sum(map(len, cases.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=ARCHES)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--ms",
        type=lambda z: tuple(map(int, z.split(","))),
        default=(8, 16, 24, 32, 40, 64, 128),
    )
    p.add_argument("--limit", default=70, type=int)
    main(p.parse_args())
