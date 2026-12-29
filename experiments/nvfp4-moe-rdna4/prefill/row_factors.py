"""Compute an output multiplier once per route, then broadcast within 16 lanes."""

from bias import encode
from common import SHAPES
from late_rows import anchors
from tune import incompatible

SHIFT = 244


def choices(tile, gate):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    if (
        f & ((2047 << 36) | 32 | (1 << 54) | (1 << 62))
        or u
        & ((7 << 73) | (511 << 17) | (1 << 31) | (63 << 64) | (3 << 91) | (15 << 184))
        or u >> 148
    ):
        return
    # Compare the same issue schedule with a different metadata distribution,
    # multiplication order, and BF16 rounding sequence. The reference tile is
    # always included by options, even if it uses a vectorized epilogue.
    flags = f | (1 << 53) | ((3 << 47) if gate else 0)
    tag = u & ~((7 << 76) | (3 << 14) | (1 << 27))
    for combine in range(2 if gate else 4):
        for rounding in (0, 1, 2):
            mix = combine + 4 * rounding
            if not mix:
                continue
            for fetch in (1, 2, 3):
                code = tag | (fetch << 14) | (mix << SHIFT)
                base = bm, bn, bk, gm, gn, flags, code
                yield base
                if fetch != 1 and combine in (1, 3):
                    yield bm, bn, bk, gm, gn, flags ^ (1 << 51), code
                    if (u >> 70) & 7 != 6:
                        yield encode(base, 6)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, direct, post
    for a in choices(g, True):
        if not incompatible(SHAPES[model], (a, d, False, post)):
            yield a, d, False, post
    for b in choices(d, False):
        if not incompatible(SHAPES[model], (g, b, False, post)):
            yield g, b, False, post
