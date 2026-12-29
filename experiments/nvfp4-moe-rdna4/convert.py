"""Double buffer just the BF16 activation rows and quantize the preceding panel."""

from common import SHAPES
from extensions import BANDS


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or len(gate) != 7 or m < 1024:
        return
    bm, _, _, _, _, flags, u = gate
    if flags & (98304 | 32) or u & ((511 << 17) | (1 << 31)):
        return
    if len(down) == 7 and down[5] & (1 << 62):
        down = (*down[:5], down[5] & ~(1 << 62), down[6])
    _, i, e, k = SHAPES[model]
    rows = m * k
    capacity = (rows + min(rows, e) * (bm - 1)) // bm
    for band in (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512):
        if band >= capacity or capacity > 24 * band:
            continue
        if bm * band * i * 2 > 80 * 2**20:
            continue
        f = (flags & ~BANDS) | (band << 36)
        for blocks in (0, 1, 2):
            if blocks == 2 and capacity <= 2 * band:
                continue
            tile = (*gate[:5], f, (u & ~(3 << 47)) | (blocks << 47))
            yield tile, down, False, post
            if blocks < 2:
                for style in (2, 4, 10, 12):
                    yield tile, down, False, (post & ~(31 << 8)) | (style << 8)
