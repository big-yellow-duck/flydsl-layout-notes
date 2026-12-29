"""Reuse a lane's activation vector across four WMMA columns of output."""

from itertools import product

from commit_shapes import (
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
from k_pairs import SHIFT as POLICY
from late_rows import anchors
from paired_planes import LANES
from tune import incompatible


def schedules(height):
    # At height 64 a lane holds 128 running sums. Use a short queue
    # for the unscaled results and let each operand occupy one bank.
    if height == 64:
        return (128, 129, 130, 134, 138, 142, 194, 206)
    if height == 48:
        return (2, 10, 130, 131, 142, 155, 178, 195)
    return (1, 5, 9, 128, 130, 142, 174, 194)


def shapes(average):
    if average <= 100:
        yield 64, 32
        yield 96, 32
        yield 96, 48
    else:
        yield 128, 32
        yield 144, 48
        yield 128, 64
        if average >= 160:
            yield 192, 48
            yield 192, 64


def variants(gate, mean):
    bn, gn = (64, 32) if gate else (128, 64)
    f = XOR | SCALE_LANES | MASKED | STATIC | PACK_OUT | 2048 | (3 << 59)
    if gate:
        f |= (3 << 47) | GRID | SHIFT
    for bm, gm in shapes(mean):
        for policy, layout in product(schedules(gm), (0, 1, 2)):
            tag = 1 | VECTORS | (6 << 70) | policy << POLICY | layout * 17 << LANES
            for flags in (f | EARLY, f | REUSE) if layout == 1 else (f | EARLY,):
                tile = bm, bn, 64, gm, gn, flags, tag
                if gate:
                    yield commit(tile, 5, True)
                else:
                    yield collect(tile, 11, 128)


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if (model, m) not in anchors() or m * top < 56 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct and i % 64 == h % 128 == 0
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for tile in variants(gate, m * top / e):
            plan = (tile, d, False, finish) if gate else (g, tile, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
