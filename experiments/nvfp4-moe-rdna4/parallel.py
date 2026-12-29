"""Reduce one hidden-width slice while the next projection slice is in flight."""

from common import SHAPES
from extensions import OUTPUT


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or m < 256:
        return
    h, _, _, k = SHAPES[model]
    if len(down) != 7:
        if len(gate) == 7 and gate[6] >> 31 & 1:
            return
        # Compare with both the single-stream and two-stream panel alternative.
        width = 128 if model != "Gemma4" else 64
        down = 48, 128, width, 16, 32, 4868 | (5 << 30), 1
    bm, bn, bk, gm, gn, flags, u = down
    if flags >> 54 & 1:
        return
    for count in range(2, min(h // bn, 32) + 1):
        if h % (bn * count) or (h // count) % 64:
            continue
        size = m * k * 2 * (h // count)
        if size < 2**20 or size > 96 * 2**20:
            continue
        width = h // count
        column = count << 21
        for inverse in (flags & (1 << 17), (flags & (1 << 17)) ^ (1 << 17)):
            bits = (flags & ~OUTPUT) | column | inverse
            for extra in (0, 1, 2):
                if extra == 2 and (count <= 2 or inverse != (flags & (1 << 17))):
                    continue
                layout = bm, bn, bk, gm, gn, bits, u | extra << 47
                yield gate, layout, False, post
                if extra <= 1 and inverse == flags & (1 << 17):
                    red = 196 if width % 128 == 0 else 194
                    yield gate, layout, False, post & ~255 | red
