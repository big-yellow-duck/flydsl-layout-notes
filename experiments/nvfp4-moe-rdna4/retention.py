"""Cross BF16 write hints with read hints on the same final projection layouts."""

from itertools import product


def request(tile, store, *, inputs=None, scales=None, packed=None):
    if len(tile) != 7:
        return tile
    flags, mode = tile[5:]
    # A full-row producer or an atomic sum uses a different output path.
    if flags & (32 | (1 << 54)) or mode & ((1 << 31) | (63 << 64)):
        return tile
    if store is not None:
        flags |= 256
        mode = (mode & ~(7 << 44)) | store << 44
    if not flags & 64:
        for code, pos in ((inputs, 27), (packed, 30), (scales, 33)):
            if code is not None:
                flags = (flags & ~(7 << pos)) | code << pos
    return *tile[:5], flags, mode


def choices(tile):
    if len(tile) != 7:
        return
    # Reuse the selected output hint when varying the three producer reads.
    for hint in range(7):
        yield request(tile, None, inputs=hint)
        yield request(tile, None, packed=hint)
        yield request(tile, None, scales=hint)
    for store in (3, 7):
        for hint in (0, 1, 2, 5):
            yield request(tile, store, inputs=hint)
        for weight, scale in ((5, 5), (5, 0), (0, 5), (2, 2)):
            yield request(tile, store, packed=weight, scales=scale)


def options(table, model, m):
    g, d, direct, post = table[model, m][1]
    if direct or m < 32 or max(len(g), len(d)) != 7:
        return
    # The earlier store sweep changed both writers together, or just one at a
    # time. In particular the route and down intermediates have different sizes.
    for left, right in product((None, 0, 2, 3, 4, 7), repeat=2):
        yield request(g, left), request(d, right), False, post
    for a in choices(g):
        yield a, d, False, post
    for b in choices(d):
        yield g, b, False, post
