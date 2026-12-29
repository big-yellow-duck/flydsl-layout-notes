"""Vary the cache policies of BF16 intermediates with channel windows in down."""

from common import SHAPES
from extensions import OUTPUT

INVERSE = 1 << 17


def stores(tile, key):
    if not key:
        return tile
    return (*tile[:5], tile[5] | 256, tile[6] | key << 44)


def options(table, model, m):
    h = SHAPES[model][0]
    gate, down, direct, post = table[model, m][1]
    if direct or min(gate[0], down[0]) < 16:
        return
    # Work on the selected tiles and on the nearest compatible down tile
    # where the current choice uses split K.
    if len(gate) == 7 and not gate[6] >> 31 & 1:
        for code in range(1, 8):
            yield stores(gate, code), down, False, post
    if len(down) != 7:
        if len(gate) == 7 and gate[6] >> 31 & 1:
            return
        sizes = sorted((256, 512, 1024, 2048, 4096), key=lambda size: abs(size - m))
        alternatives = [table[model, size][1][1] for size in sizes]
        down = next((d for d in alternatives if len(d) == 7), None)
        if down is None:
            return
    bm, bn, bk, gm, gn, flags, u = down
    original = (flags >> 21) % 64 or 1
    if u >> 27 & 1 and post % 16 == 1:
        post = (post & ~255) | 130
    for code in range(1, 8):
        yield gate, stores(down, code), False, post
        if len(gate) == 7 and not gate[6] >> 31 & 1:
            yield stores(gate, code), stores(down, code), False, post
    # Favor enough space to keep the weighted BF16 contributions close to
    # the subsequent reduction without needing many extra calls.
    target = 2 * h * m * SHAPES[model][-1]
    counts = [
        count for count in range(1, min(32, h // bn) + 1) if h % (count * bn) == 0
    ]
    counts = sorted(counts, key=lambda count: abs(target / count - 8 * 1024**2))
    for count in dict.fromkeys([original, 1, *counts[:4]]):
        if (h // count) % 64:
            continue
        window = count << 21 if count > 1 else 0
        for inverse in (flags & INVERSE, (flags & INVERSE) ^ INVERSE):
            bits = (flags & ~OUTPUT) | window | inverse
            tile = bm, bn, bk, gm, gn, bits, u
            for code in (0, 1, 2, 3, 5, 7):
                yield gate, stores(tile, code), False, post
                if code in (0, 2, 3) and inverse == flags & INVERSE:
                    key = 196 if (h // count) % 128 == 0 else 194
                    yield gate, stores(tile, code), False, (post & ~255) | key
