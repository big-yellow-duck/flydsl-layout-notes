"""Read a zero instead of a poisoned slot using a masked BF16 buffer offset."""

from common import SHAPES


def reduction(code, width):
    source = (code >> 4) - 8
    choice = code % 16 - 9
    nt = 32 << (choice // 3 + 2 * (source == 7))
    size = min(2 << (choice % 3), (width & -width) // 32)
    return size, nt, True, source + 21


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
    for mode in range(8):
        for shape in range(6):
            code = 128 + (mode << 4) + 9 + shape
            if 2 << (shape % 3) > (width & -width) // 32:
                continue
            yield gate, down, direct, (post & ~255) | code
            if len(down) == 7 and mode in (0, 4, 6) and shape < 3:
                tile = (*down[:5], flags ^ (1 << 17), down[6])
                yield gate, tile, direct, (post & ~255) | code
