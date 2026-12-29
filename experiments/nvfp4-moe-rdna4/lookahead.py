"""Cache several consecutive K16 scales while reading two or three tiles ahead."""

from common import SHAPES
from panels import valid


def choices(tile, gate, n, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, flags, u = tile
    if (
        bk not in (64, 128)
        or k % (2 * bk)
        or k < 4 * bk
        or flags & (1 | 2 | 16 | 32 | 64)
    ):
        return
    if u & ((511 << 17) | (63 << 64) | (1 << 31) | (15 << 98)):
        return
    keep = u & (
        (7 << 14)
        | (1 << 27)
        | (7 << 44)
        | (3 << 47)
        | (1 << 63)
        | (7 << 70)
        | (7 << 76)
        | (31 << 79)
        | (15 << 87)
        | (3 << 91)
    )
    for span in (2, 4):
        if k % (bk * span) or bk * span > 256:
            continue
        for distance in (1, 2, 3):
            for variant in (0, 1, 2, 3):
                if variant == 0:
                    f = flags
                elif variant == 1:
                    f = flags ^ (5 << 33)
                elif variant == 2:
                    f = flags ^ (1 << 51)
                else:
                    f = flags ^ (1 << 9)
                plan = (
                    bm,
                    bn,
                    bk,
                    gm,
                    gn,
                    f,
                    keep | span | (1 << 28) | (distance << 29),
                )
                if valid(gate, n, k, plan):
                    yield plan


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    h, i = SHAPES[model][:2]
    if direct or m < 256:
        return
    left = list(choices(gate, True, i, h))
    right = list(choices(down, False, h, i))
    for a in left:
        yield a, down, False, post
    for b in right:
        yield gate, b, False, post
    for a, b in zip(left[::4], right[::4]):
        yield a, b, False, post
