"""Read two independent eight-byte WMMA operands with one 16-byte LDS load."""

from itertools import product

import numpy as np
from common import SHAPES
from positions import control

SHIFT = 216


def mapping(rows, width, gate, weight, rule):
    """Map each eight-byte packet to a vector and a half of that vector."""
    r, p = np.indices((rows, width // 8))
    if weight and gate:
        row, side = r % (rows // 2), r // (rows // 2)
    else:
        row, side = r // 32 * 16 + r % 16, r // 16 % 2
    step = p // (4 if weight else 2)
    chunks = width // (32 if weight else 16)
    flip = (
        0,
        step * (16 // chunks),
        step // 2 * (16 // chunks),
        step // 2 * (32 // chunks),
        p % 2 * 8 + step // 2 * (16 // chunks),
        p % 8,
    )[rule - 1]
    if 3 <= rule <= 5:
        side ^= step % 2
    slot = row // 16 * (2 * width) + p * 16 + (row % 16 ^ flip)
    return slot, side


def validate():
    for rows, width, rule, role in product(
        (32, 64, 96, 128, 192, 256), (64, 128), range(1, 7), ("a", "gate", "down")
    ):
        slot, side = mapping(rows, width, role == "gate", role != "a", rule)
        ids = slot * 2 + side
        assert np.array_equal(np.sort(ids.ravel()), np.arange(ids.size))
        # Bit 0 of the packet is the lane's half wave. Exchanging the
        # upper and lower operand may depend on K16, never on this bit.
        assert np.array_equal(side[:, ::2], side[:, 1::2])
        for low in range(
            0, rows // 2 if role == "gate" else rows, 16 if role == "gate" else 32
        ):
            high = low + (rows // 2 if role == "gate" else 16)
            assert np.array_equal(slot[low : low + 16], slot[high : high + 16])
            assert np.all(side[low : low + 16] + side[high : high + 16] == 1)


def choices(tile, gate, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    if (
        bk not in (64, 128)
        or k % bk
        or not f & 4
        or f & (1 | 32 | 2048 | (2047 << 36) | (1 << 54) | (7 << 59))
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
    tag = u & ~((3 << 3) | (3 << 7) | (7 << 11) | (511 << 49))
    flags = f & ~(3 << 9)
    # Pair the same channel of gate and up, or adjacent down fragments.
    # A height must be a multiple of 32 for each pair of row fragments.
    for a, b in product(range(7), repeat=2):
        if (not a and not b) or (a and gm % 32) or (b and not gate and gn % 32):
            continue
        if (
            a
            and b
            and a != b
            and (a, b) not in ((3, 4), (4, 3), (4, 5), (5, 4), (2, 5), (5, 2))
        ):
            continue
        cfg = tag & ~(3 << 124) if a else tag
        policy = flags & ~(3 << 57) if a else flags
        yield bm, bn, bk, gm, gn, policy, cfg | ((a + 16 * b) << SHIFT)


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, end = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in choices(g, True, h):
            yield a, d, False, end
        for b in choices(d, False, i):
            yield g, b, False, end
