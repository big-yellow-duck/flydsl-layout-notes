"""Issue two K16 operands per LDS read and retire their products in K order."""

from common import SHAPES
from late_rows import anchors
from tune import incompatible

SHIFT = 236


def choices(tile, gate, k):
    bm, bn, bk, gm, gn, f, u = tile
    cols = gn // 16 * (2 if gate else 1)
    if (
        gm not in (16, 32, 48, 64)
        or cols != 2
        or bk not in (64, 128)
        or k % bk
        or not f & 4
        or f & (1 | 2 | 32 | 128 | (2047 << 36) | (7 << 54) | (7 << 59))
        or u
        & (
            (3 << 9)
            | (511 << 17)
            | (1 << 31)
            | (63 << 33)
            | (63 << 64)
            | (7 << 84)
            | (31 << 93)
            | (15 << 98)
            | (7 << 102)
            | (127 << 117)
        )
        or u >> 148
    ):
        return
    # Keep Flex from shortening the live tile in the handwritten loop.
    flags = (f & ~((3 << 9) | (3 << 13) | (3 << 57))) | 2048 | 4096 | (3 << 59)
    tag = u & ~((3 << 3) | (3 << 7) | (7 << 11) | (511 << 49) | (3 << 124))
    for partial in (0, 1) if gm > 16 else (0,):
        for issue in (0, 1, 2):
            for packed in (0, 1):
                for order in (0, 1) if gm > 16 else (0,):
                    code = partial + order * 2 + issue * 4 + packed * 24
                    variants = [code, code + 48]
                    if issue < 2 and order == 0:
                        variants.extend((code + 12, code + 96))
                    for policy in variants:
                        yield bm, bn, bk, gm, gn, flags, tag | (policy + 1) << SHIFT


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    h, i = SHAPES[model][:2]
    yield g, d, direct, post
    for a in choices(g, True, h):
        if not incompatible(SHAPES[model], (a, d, False, post)):
            yield a, d, False, post
    for b in choices(d, False, i):
        if not incompatible(SHAPES[model], (g, b, False, post)):
            yield g, b, False, post
