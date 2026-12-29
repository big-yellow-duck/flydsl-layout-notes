"""Schedule paired FP32 multiply-adds directly after groups of FP8 WMMA."""

from itertools import islice


def modes(gm):
    if gm % 64 == 0:
        yield from (5, 7, 3, 4, 6, 8)
    if gm % 32 == 0:
        yield from (1, 2)


def choices(tile, gate):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, flags, u = tile
    if flags & 32 or u & ((511 << 17) | (63 << 64) | (1 << 31)):
        return
    count = gm * gn * (2 if gate else 1) // 32
    if gm < 32 or count > 128:
        return
    # Use a uniform number of rows and reserve the temporary bank
    # immediately after the live output registers.
    f = flags & ~((15 << 57) | (1 << 61) | (3 << 9))
    other = u & ~((15 << 3) | (511 << 49))
    for mode in modes(gm):
        for base in (0, 16):
            if count + base > 128:
                continue
            yield bm, bn, bk, gm, gn, f, other | ((base + mode) << 93)


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or m < 512:
        return
    for g in choices(gate, True):
        yield g, down, False, post
    for d in choices(down, False):
        yield gate, d, False, post
    for g in islice(choices(gate, True), 2):
        for d in islice(choices(down, False), 2):
            yield g, d, False, post
