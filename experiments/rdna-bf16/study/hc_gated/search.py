"""Build reproducible HC up candidate sets for a single architecture."""

import argparse, json
import itertools
from dataclasses import replace
from pathlib import Path
from random import Random

from .plans import ARCHES, GRAPHS, PREFILLS, pack, route_key, resolve, parse


def tiles(arch, m, limit=80):
    from .wmma import WmmaConfig as C, parameters

    small = m <= 24
    rdna4 = arch == "gfx1201"
    area = [16, 32] if small else [32, 64] if m <= 64 else [32, 64, 128]
    initial = [
        (16, 16, 1, 1, 32),
        (16, 32, 1, 2, 32),
        (16, 32, 1, 2, 64),
        (32, 16, 2, 1, 32),
        (32, 32, 2, 2, 32),
        (32, 32, 2, 2, 64),
        (32, 16, 1, 1, 32),
        (32, 32, 1, 2, 32),
        (32, 64, 2, 4, 64),
        (64, 16, 2, 1, 32),
        (64, 32, 2, 2, 32),
        (64, 32, 2, 2, 64),
        (64, 16, 4, 1, 32),
        (64, 32, 4, 2, 64),
        (64, 64, 2, 4, 64),
        (128, 16, 4, 1, 32),
        (128, 32, 4, 2, 32),
        (128, 32, 4, 2, 64),
        (128, 64, 4, 4, 64),
        (128, 32, 8, 2, 64),
    ]

    def valid(bm, n, wm, wn, bk):
        if bm not in area or (wm * wn > 8 and arch == "gfx1151"):
            return False
        # Keep at most two 16x16 WMMA groups in M and eight in N per wave.
        if bm // wm > 32 or n // wn > 32 or bm * n // (wm * wn) > 768:
            return False
        if bm * n > 2048 and m <= 128:
            return False
        try:
            parameters(m, C(bm, n, bk, wm, wn))
        except ValueError:
            return False
        return True

    full = itertools.product(area, (16, 32, 64), (1, 2, 4, 8), (1, 2, 4), (32, 64, 128))
    first = [v for v in initial if valid(*v)]
    rest = [t for t in full if valid(*t) and t not in first]
    rng = Random(982144 + int(arch[3:]) * 37 + m)
    rng.shuffle(rest)
    seen = set()

    def plans():
        for act in (True, False):
            for bm, n, wm, wn, bk in first:
                yield C(bm, n, bk, wm, wn, silu=act)
        for it in range(4):
            for bm, n, wm, wn, bk in rest + first if it < 2 else first + rest:
                choices = [g for g in (1, 2, 4, 8) if not ((m + bm - 1) // bm) % g]
                gm = rng.choice(choices)
                bc = rng.choice([0, 1, 3] if rdna4 else [0, 1, 3, 6])
                yield C(
                    bm,
                    n,
                    bk,
                    wm,
                    wn,
                    gm,
                    bc,
                    rng.randrange(2),
                    bool(it % 2),
                    bool(rng.randrange(2)),
                )

    for cfg in plans():
        if cfg not in seen:
            seen.add(cfg)
            yield cfg
            if len(seen) >= limit:
                return


def build(arch, ms, pitch, limit, kernel):
    from .dot import candidates as dots

    result = {}
    for m in ms:
        if kernel == "dot" and m > 8:
            continue
        choices = []
        if kernel in ("dot", "all") and m <= 8:
            choices.extend(pack("dot", c) for c in dots(arch, m))
        if kernel in ("wmma", "all") and (m >= 4 or kernel == "wmma"):
            choices.extend(pack("wmma", c) for c in tiles(arch, m, limit))
        if choices:
            result[route_key(arch, m, pitch)] = choices
    return result


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=ARCHES)
    p.add_argument("out", type=Path)
    p.add_argument("--pitch", type=int, choices=(272, 256), default=272)
    p.add_argument(
        "--ms",
        type=lambda x: tuple(map(int, x.split(","))),
        default=(*GRAPHS, *PREFILLS),
    )
    p.add_argument("--limit", type=int, default=88)
    p.add_argument("--kernel", choices=("wmma", "dot", "all"), default="all")
    return p.parse_args()


if __name__ == "__main__":
    a = args()
    plan = build(a.arch, a.ms, a.pitch, a.limit, a.kernel)
    assert plan
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    print(a.arch, len(plan), sum(map(len, plan.values())))
