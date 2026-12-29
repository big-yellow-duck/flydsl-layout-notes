"""Reduce completed tokens together and group partial stores into column slices."""

from common import SHAPES
from fuse import commit, supported

WIDTHS = (0, 32, 64, 128, 256, 512, 1024, 2048)


def collect(down, mode, stripe):
    tile = commit(down, mode, False)
    assert not stripe or stripe % tile[1] == 0
    return *tile[:5], tile[5] | (WIDTHS.index(stripe) << 18), tile[6]


def options(table, model, m):
    gate, down, direct, finish = table[model, m][1]
    if direct or not (supported(gate) and supported(down)):
        return
    h, _, e, _ = SHAPES[model]
    front = finish >> 18
    if not front or not ((front - 1) & 8) or 128 << ((front - 1) % 4) < max(e, h // 8):
        finish = (finish & ((1 << 18) - 1)) | (27 << 18)
        yield gate, down, False, finish
    for mode in (1, 2, 3, 4, 5, 6):
        yield commit(gate, mode, True), down, False, finish
    bn = down[1]
    for step in (0, 1, 2, 4):
        stripe = bn * step
        if stripe and h % stripe:
            continue
        for mode in (3, 4, 7, 8, 11, 12):
            yield gate, collect(down, mode, stripe), False, finish
        if step in (1, 2):
            for left, right in ((1, 7), (5, 7), (5, 8), (5, 12)):
                yield (
                    commit(gate, left, True),
                    collect(down, right, stripe),
                    False,
                    finish,
                )
