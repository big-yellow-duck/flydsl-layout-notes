"""Run four or eight matrix operations before scaling their outputs."""

from common import SHAPES
from positions import control

SHIFT = 200


def choices(tile, gate, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    if (
        bk not in (64, 128)
        or k % bk
        or gm not in (16, 32, 64)
        or f & (1 | 32 | (2047 << 36) | (1 << 54) | (3 << 55) | (7 << 59))
        or u
        & (
            (3 << 9)
            | (511 << 17)
            | (1 << 31)
            | (63 << 64)
            | (7 << 84)
            | (31 << 93)
            | (15 << 98)
            | (7 << 102)
            | (127 << 117)
        )
    ):
        return
    cols = gn // 16 * (2 if gate else 1)
    rows = gm // 16
    # Remove hints for LLVM's generated FMAs. Issue and pairing here are explicit.
    tag = u & ~((3 << 3) | (3 << 7) | (7 << 11) | (511 << 49) | (3 << 124))
    flags = f & ~((3 << 57) | (3 << 9))
    for power in range(3):
        total = (rows * cols) << power
        if total not in (4, 8):
            continue
        for style in (0, 1, 4, 5):
            if rows == 1 and style % 2:
                continue
            for offset in range(4):
                code = 1 + power + 3 * style + 18 * offset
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
