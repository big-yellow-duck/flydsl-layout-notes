"""Put the 32 eight-byte operands of each WMMA instruction next to one another."""

from itertools import product

import numpy as np
from common import SHAPES
from positions import control

LEFT = 176
RIGHT = 180


def address(row, column, rows, width, rule, drop):
    small = min(width // 16, 1 << ((rule - 1) % 4))
    level = column // 16
    pos = (
        column % 8
        + 8 * (row % 16)
        + 128 * (column // 8 % 2)
        + 256 * (level % small)
        + 256 * small * (row // 16)
        + 16 * rows * small * (level // small)
    )
    if rule <= 4:
        return pos
    bits = (width // (16 << drop)).bit_length() - 1
    target = 7 - bits
    power = (rows // 16).bit_length() - 1
    source = 8 + drop + (power if small == 1 else 0)
    if 9 <= rule <= 12:
        source = 8 + drop
        target = 3
    elif rule > 12:
        source = 8 + drop + power
    return pos ^ (((pos >> source) & ((1 << bits) - 1)) << target)


def validate():
    for rows, width, drop in product(
        (32, 48, 64, 96, 128, 144, 192), (64, 128), (0, 1)
    ):
        r, k = np.indices((rows, width))
        for rule in range(1, 16):
            pos = address(r, k, rows, width, rule, drop)
            assert np.array_equal(np.sort(pos.ravel()), np.arange(rows * width))
            assert np.array_equal(pos % 8, k % 8)
            # Check that both half-wave reads occupy one aligned span.
            groups = pos.reshape(rows // 16, 16, width // 16, 16)
            assert np.all(np.ptp(groups // 256, axis=(1, 3)) == 0)


def choices(tile, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    if (
        bk not in (64, 128)
        or k % bk
        or not f & 4
        or f & (1 | 32 | 128 | (2047 << 36) | (1 << 54) | (7 << 59))
        or u
        & (
            (3 << 3)
            | (3 << 9)
            | (511 << 17)
            | (1 << 31)
            | (63 << 33)
            | (63 << 64)
            | (15 << 98)
            | (7 << 102)
            | (127 << 117)
        )
        or f >> 55 & 3 == 3
        and f >> 57 & 3
        and u % 8 == 1
    ):
        return
    modes = [1, 2, 5, 6, 9, 10, 14]
    full = (bk // 16).bit_length()
    modes += [full, 4 + full, 8 + full]
    if full == 4:
        modes.extend((3, 7, 11, 15))
    # Separate the effects of changing just one side from their combination.
    for mode in modes:
        for lhs, rhs in ((mode, mode), (mode, 0), (0, mode)):
            yield bm, bn, bk, gm, gn, f & ~2048, u | (lhs << LEFT) | (rhs << RIGHT)


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in choices(g, h):
            yield a, d, False, post
        for b in choices(d, i):
            yield g, b, False, post


if __name__ == "__main__":
    validate()
