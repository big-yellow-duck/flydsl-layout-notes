"""Reuse four operand registers immediately after their final matrix read."""

from common import SHAPES
from k_pairs import SHIFT, choices
from late_rows import anchors
from tune import incompatible


def variants(tile, gate, k):
    # Match the paired K16 LDS layout and its eligibility check. Bit 7
    # selects the rotating schedule. Vary how many unscaled results stay
    # live and which operand has a second bank for the next read.
    first = next(choices(tile, gate, k), None)
    if first is None:
        return
    bm, bn, bk, gm, gn, f, u = first
    tag = u & ~(255 << SHIFT)
    for depth, live in enumerate((2, 3, 4, 6)):
        if live > gm // 8:
            continue
        for reserve in range(4):
            for order in (0, 1) if gm > 16 else (0,):
                # Either loop order consumes the last LDS reads early.
                for packed in (0, 1):
                    mode = 128 | depth | (order << 2) | (packed << 3) | (reserve << 4)
                    yield bm, bn, bk, gm, gn, f, tag | (mode << SHIFT)
                    if reserve in (0, 2) and live in (2, 4):
                        yield bm, bn, bk, gm, gn, f, tag | ((mode + 64) << SHIFT)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    h, i = SHAPES[model][:2]
    yield g, d, direct, post
    for a in variants(g, True, h):
        if not incompatible(SHAPES[model], (a, d, False, post)):
            yield a, d, False, post
    for b in variants(d, False, i):
        if not incompatible(SHAPES[model], (g, b, False, post)):
            yield g, b, False, post
