"""Combine counter initialization with token encoding in the scheduling launch."""

from common import SHAPES
from fuse import commit, supported


def options(table, model, m):
    gate, down, direct, finish = table[model, m][1]
    if direct or not (supported(gate) and supported(down)):
        return
    h, _, e, _ = SHAPES[model]
    front = finish >> 18
    if not front or not ((front - 1) & 8) or 128 << ((front - 1) % 4) < max(e, h // 8):
        finish = (finish & ((1 << 18) - 1)) | (27 << 18)
    # Compare each half alone, then test common joint choices.
    for mode in range(1, 7):
        yield commit(gate, mode, True), down, False, finish
    for mode in (2, 3, 4):
        yield gate, commit(down, mode, False), False, finish
    for layer, final in ((1, 3), (2, 4), (3, 4), (5, 3)):
        yield commit(gate, layer, True), commit(down, final, False), False, finish
