"""Accumulate BF16 expert contributions with pairs of adjacent columns or slots."""

from common import SHAPES
from drain_sweep import collect
from fuse import supported

SHIFT = 172


def options(table, model, m):
    gate, down, direct, finish = table[model, m][1]
    h, _, e, top = SHAPES[model]
    if m < 1024 or top % 2 or direct or not supported(gate) or not supported(down):
        return
    front = finish >> 18
    if not front or not ((front - 1) & 8) or 128 << ((front - 1) % 4) < max(e, h // 8):
        finish = (finish & ((1 << 18) - 1)) | (27 << 18)
        yield gate, down, False, finish
    bn = down[1]
    for mode in (7, 8, 11, 12):
        stripe = 2 * bn if mode > 8 and h % (2 * bn) == 0 else 0
        tile = collect(down, mode, stripe)
        for method in range(6):
            proposal = *tile[:6], tile[6] | (method << SHIFT)
            yield gate, proposal, False, finish
