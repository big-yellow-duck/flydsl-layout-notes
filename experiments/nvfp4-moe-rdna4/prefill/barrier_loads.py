"""Fetch part or all of the next panel before waiting for the other waves."""

from commit_shapes import (
    DOUBLE,
    EARLY,
    GRID,
    MASKED,
    PACK_OUT,
    REUSE,
    SCALE_LANES,
    SHIFT,
    STATIC,
    VECTORS,
    XOR,
)
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import anchors
from tune import incompatible

WINDOW = 162
ORDER = 208


def heights(mean):
    if mean <= 96:
        yield 64, 16, 128
    if mean <= 160:
        yield 64, 32, 64
        yield 64, 32, 128
    if mean >= 64:
        yield 128, 32, 128
        yield 128, 64, 64
    if mean >= 120:
        yield 128, 64, 128
        yield 64, 64, 64


def designs(gate, k, mean):
    bn, gn = (64, 16) if gate else (128, 32)
    flags = XOR | MASKED | SCALE_LANES | STATIC | EARLY | PACK_OUT | REUSE
    if gate:
        flags |= GRID | SHIFT | (3 << 47)
    for bm, gm, bk in heights(mean):
        if k % bk:
            continue
        nt = (bm // gm) * 128
        # All lanes have a full list of aligned input vectors.
        assert (bm * bk) % (16 * nt) == 0
        assert (128 * bk) % (32 * nt) == 0
        for double in (False, True):
            if double and (bk == 128 or k % (2 * bk)):
                continue
            style = flags | (DOUBLE if double else 0)
            for policy in (69, 70, 77, 78) if gm == 64 else (65, 66, 73):
                bits = (2 if double else 1) | VECTORS | (6 << 70) | (policy << ORDER)
                for early in (
                    range(8) if policy in (66, 70) and not double else (0, 3, 7)
                ):
                    tile = bm, bn, bk, gm, gn, style, bits | (early << WINDOW)
                    if gate:
                        yield commit(tile, 5, True)
                    else:
                        yield collect(tile, 12, 128)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    h, i, e, top = SHAPES[model]
    mean = m * top / e
    if direct or mean < 64:
        return
    yield g, d, False, post
    finish = setup(post, h, e)
    for j, k in enumerate((h, i)):
        for tile in designs(not j, k, mean):
            plan = (g if j else tile, tile if j else d, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
