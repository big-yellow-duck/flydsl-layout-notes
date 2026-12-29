"""Schedule LDS reads with the next group of matrix products."""

from common import SHAPES
from positions import control

SHIFT = 208


def choices(tile, gate, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    # The byte offsets in the assembly require K8 swizzle, bit 7, and
    # exact 16-row blocks. The two projections keep the same K order.
    cols = gn // 16 * (2 if gate else 1)
    rows = gm // 16
    if (
        bk not in (64, 128)
        or k % bk
        or rows * cols not in (2, 4, 8)
        or not f & 4
        or f & (1 | 32 | 2048 | (3 << 13) | (2047 << 36) | (1 << 54) | (7 << 59))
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
        or u >> 126
    ):
        return
    tag = u & ~((3 << 3) | (3 << 7) | (7 << 11) | (511 << 49) | (3 << 124))
    flags = f & ~((3 << 57) | (3 << 9))
    for order in range(4):
        if order & 1 and min(rows, cols) == 1:
            continue
        if order & 2 and rows * cols <= 4:
            continue
        for issue in range(4):
            for dual in range(2):
                for position in (0, 2):
                    code = 1 + dual + 2 * order + 8 * issue + 32 * position
                    yield bm, bn, bk, gm, gn, flags, tag | (code << SHIFT)


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in choices(g, True, h):
            yield a, d, False, post
        for b in choices(d, False, i):
            yield g, b, False, post
