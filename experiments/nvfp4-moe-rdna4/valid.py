"""Check the live route count once before summing the BF16 contributions."""

from common import SHAPES


def reduction(code, width):
    index = code - 117
    vector = min((2, 4, 8, 2, 4, 2, 4, 8, 4, 2, 4)[index], (width & -width) // 32)
    nt = (32, 32, 32, 64, 64, 32, 32, 32, 64, 128, 128)[index]
    return vector, nt, index >= 5, 10 + index


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or down[0] < 2 or gate[0] < 2:
        return
    flags = down[5] if len(down) == 7 else 0
    if flags & (1 << 54):
        return
    width = SHAPES[model][0] // ((flags >> 21) & 63 or 1)
    if width % 64:
        return
    for code in range(117, 128):
        yield gate, down, direct, (post & ~255) | code
        # Restoring original route order at the projection store lets
        # a full batch avoid all inverse indices at reduction time.
        if len(down) == 7 and flags & (1 << 17):
            tile = (*down[:5], flags & ~(1 << 17), down[6])
            yield gate, tile, direct, (post & ~255) | code
