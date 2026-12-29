"""Retune the last live slot's column reads on fused down projections."""

from bias import encode
from common import SHAPES
from drain_sweep import WIDTHS, collect
from finish_codes import setup
from fuse import OFFSET
from late_rows import METHOD, WRAP, anchors, reset, threads
from tune import incompatible


def variants(tile, h):
    # The unfused down kernel can slice the launch into several windows.
    # The new reduction always acts on all logical columns in a single grid.
    mode = tile[6] >> OFFSET & 15
    stripe = WIDTHS[tile[5] >> 18 & 7] if mode else 0
    n = tile[1]
    for target in (7, 8, 11, 12):
        width = 1 << ((target - 1) % 4)
        if n % width or threads(tile) % (n // width):
            continue
        for window in dict.fromkeys((stripe, n, 2 * n, 4 * n, 0)):
            if window not in WIDTHS or window and h % window:
                continue
            base = collect(reset(tile), target, window)
            for method in (1, 2):
                for ballot in (0, 1):
                    tag = base[6] | (method << METHOD) | (ballot << WRAP)
                    current = *base[:6], tag
                    yield current
                    if window == stripe and target in (mode, 12):
                        for code in (2, 5, 6, 7):
                            yield encode(current, code)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    h, _, e, _ = SHAPES[model]
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for b in dict.fromkeys(variants(d, h)):
        if not incompatible(SHAPES[model], (g, b, False, finish)):
            yield g, b, False, finish
