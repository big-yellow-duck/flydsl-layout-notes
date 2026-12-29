"""Change the ordering of workgroups without moving a weight or activation."""

from common import SHAPES


def complete_columns(code, count):
    """Does this visit order permute the recipient's entire column grid?"""
    if code <= 4:
        return True
    if code <= 12:
        # Codes 5–8 transpose groups. Codes 9–12 XOR their low bits.
        width = 2 << ((code - 5) % 4)
    else:
        width = 1 << ((code - 13) % 4)
    return count % width == 0


def fits(tile, shape, gate):
    """Check _visit after changing either the dimensions or the output windows."""
    if len(tile) == 7:
        code = tile[6] >> 79 & 31
        if not code or tile[6] >> 64 & 63:
            return True
        count = columns(tile, shape, gate)
        if gate and tile[5] & 32:
            count = 2 * shape[1] // tile[1]
    elif len(tile) == 4 and tile[0] >= 16 and tile[1] >= 100:
        policy = (tile[1] - 100) // 4
        code = policy >> 30 & 31
        count = columns(tile, shape, gate)
        width = policy >> 35 & 15
        if width:
            blocks = (4 if width <= 4 else 8) // (2 if gate else 1)
            count = shape[1 if gate else 0] // (16 * blocks)
    else:
        return True
    return count > 0 and complete_columns(code, count)


def encode(tile, code):
    if len(tile) == 7:
        if tile[6] & ((511 << 17) | (63 << 64)):
            return tile
        return *tile[:6], (tile[6] & ~(31 << 79)) | (code << 79)
    if len(tile) == 4 and tile[0] >= 16 and tile[1] >= 100:
        return (
            tile[0],
            100 + (((tile[1] - 100) & ~(31 << 32)) | (code << 32)),
            *tile[2:],
        )
    return tile


def columns(tile, shape, gate):
    n = shape[1 if gate else 0]
    if len(tile) == 7:
        parts = 1 if gate else (tile[5] >> 21 & 63 or 1)
        return n // (parts * tile[1])
    if len(tile) == 4 and tile[0] >= 16 and tile[1] >= 100:
        return n // (32 if not gate and (tile[1] - 100) & 64 else 16)
    return 1


def patterns(count):
    if count < 2:
        return
    yield 1
    for step in (3, 5):
        if count > step:
            yield 1 + step // 2
    yield 4
    for index in range(4):
        span = 2 << index
        if count > span and count % span == 0:
            yield 5 + index
        if count % span == 0:
            yield 9 + index
    for index in range(16):
        width = 1 << (index % 4)
        if width < count and count % width == 0:
            yield index + 13


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    left = set(patterns(columns(gate, SHAPES[model], True)))
    right = set(patterns(columns(down, SHAPES[model], False)))
    for code in sorted(left | right):
        if code in left:
            yield encode(gate, code), down, direct, post
        if code in right:
            yield gate, encode(down, code), direct, post
        if code in left & right and code in (1, 4, 5, 6, 10, 14, 19, 24):
            yield encode(gate, code), encode(down, code), direct, post
