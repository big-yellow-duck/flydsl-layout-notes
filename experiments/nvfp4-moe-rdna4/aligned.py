"""Run consecutive gate, conversion and down slices on identical route descriptors."""

from common import SHAPES
from extensions import BANDS, OUTPUT
from panels import valid


def plain(cfg):
    if len(cfg) != 7:
        return None
    bm, bn, bk, gm, gn, flags, u = cfg
    if flags & ((1 << 54) | 32 | 98304) or u & ((511 << 17) | (1 << 31)):
        return None
    flags &= ~(BANDS | OUTPUT | (1 << 62))
    return bm, bn, bk, gm, gn, flags, u & ~(3 << 47)


def panels(shape, g, d):
    h, i = shape[:2]
    seen = set()
    for bm, gm, bk in (
        (64, 16, 128),
        (64, 32, 64),
        (96, 48, 64),
        (128, 32, 64),
        (128, 64, 64),
        (192, 48, 128),
    ):
        # Start from a gate and down kernel that agree on their row count.
        ga = (bm, 64, bk, gm, 16, 4612 | (71 << 47), 1)
        dn = (bm, 128, 64, 32 if bm == 64 else gm, 32, 4868 | (1 << 51), 1)
        if i % bk == 0 and gm == 16:
            dn = (bm, 128, bk, gm, 32, 4868 | (5 << 30), 1)
        if valid(True, i, h, ga) and valid(False, h, i, dn):
            seen.add((ga, dn))
            if g and g[0] == bm:
                seen.add((g, dn))
            if d and d[0] == bm:
                seen.add((ga, d))
    if g and d and g[0] == d[0]:
        seen.add((g, d))
    yield from sorted(seen)


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or m < 512:
        return
    shape = SHAPES[model]
    h, i, e, top = shape
    rows = m * top
    for g, d in panels(shape, plain(gate), plain(down)):
        capacity = (rows - 1) // g[0] + e
        for band in (32, 64, 96, 128, 192, 256):
            if band >= capacity or band * 26 < capacity:
                continue
            if g[0] * i * band * 2 > 72 * 2**20:
                continue
            lhs = (*g[:5], g[5] | band << 36, g[6])
            for sort in (False, True):
                rhs = (*d[:5], d[5] | band << 36 | int(sort) << 17, d[6])
                red = 196 if h % 128 == 0 else 194
                yield lhs, rhs, False, (post & ~255) | red
