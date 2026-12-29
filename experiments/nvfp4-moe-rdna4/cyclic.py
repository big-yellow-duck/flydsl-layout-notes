"""Transfer whole-panel K rotations to tuned tiles and both projections together."""

from common import SHAPES


def schedules(tile, k):
    if len(tile) != 7:
        return
    _, _, bk, _, _, flags, mode = tile
    steps, partial = divmod(k, bk)
    if partial or steps < 2 or flags & (2 | 32 | 1 << 61):
        return
    # Alternatives with their own loop over K and one-sided preloads
    # do not participate in the same cyclic sequence.
    if mode & ((511 << 17) | (1 << 31) | (1 << 62) | (63 << 64) | (15 << 98)):
        return
    width = mode & 7 if mode & (1 << 28) else 1
    if steps % width:
        return
    if mode >> 39 & 31:
        yield 0
    # A scale cache entry serves width successive K panels. Rotation
    # must start with the first panel covered by one of these loads.
    for shift in (3, 2, 1, 0):
        stride = 1 << shift
        if stride % width or stride % steps == 0:
            continue
        for base in (1, 9, 5, 13):
            yield base + shift
    if width == 1:
        for mod in range(4):
            if 2 << mod < steps:
                yield 17 + mod
    for mod in range(4):
        span = 2 << mod
        distance = steps // span
        if distance and distance % width == 0 and distance * span < steps:
            yield 21 + mod


def rotate(tile, code):
    return *tile[:6], (tile[6] & ~(31 << 39)) | (code << 39)


def options(table, model, m):
    g, d, direct, post = table[model, m][1]
    if direct:
        return
    h, i = SHAPES[model][:2]
    gate = {k: rotate(g, k) for k in schedules(g, h)}
    down = {k: rotate(d, k) for k in schedules(d, i)}
    for left in gate.values():
        yield left, d, False, post
    for right in down.values():
        yield g, right, False, post
    for code in sorted(gate.keys() & down.keys()):
        if 0 < code <= 12:
            yield gate[code], down[code], False, post
    for left, right in zip(gate.values(), down.values()):
        yield left, right, False, post
