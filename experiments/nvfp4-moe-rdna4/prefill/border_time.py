"""Amortize the K16 scale on the two prefill cases with 48-row blocks."""

from boundary_products import products
from common import SHAPES
from lds_planes import LEFT, RIGHT
from ordered_reads import SHIFT as ORDER
from panels import valid
from prompt_boundary import anchors, lead, start
from pulses import SHIFT as BATCH
from time_tiles import groups
from tune import incompatible


def variants(tile, gate, k):
    # Keep the load, scale and routing hints of the original schedule.
    # LLVM's scheduling flags only applied to the original FMA loop.
    base = next(products(tile, gate, k))
    bm, bn, bk, gm, gn, f, u = base
    assert (bm, bn, bk, gm, gn) == (
        48,
        64 if gate else 128,
        128,
        16,
        16 if gate else 32,
    )
    assert f & 4 and not f & (
        1 | 32 | 2048 | (3 << 13) | (2047 << 36) | (1 << 54) | (7 << 59)
    )
    assert u >> BATCH == 2
    u &= (1 << BATCH) - 1

    for program in groups(gm, bk):
        policy = program >> ORDER
        tag = u | program
        raw = *base[:6], tag
        yield raw
        if policy not in (65, 66, 69, 70, 74, 78):
            continue
        for level in (1, 2, 4, 8, 12):
            if level == 1 and policy % 2 == 0:
                continue
            yield *base[:6], tag | (level << LEFT) | (level << RIGHT)
        for prefetch in (1, 4, 5):
            yield lead(raw, prefetch, 1)
        if gate:
            for phase, index in ((0, 0), (4, 1), (16, 1), (32 + 256 + 17, 4)):
                yield start(raw, phase, index)
        else:
            for windows in (1, 2, 4, 5, 8, 10, 16, 20):
                flags = f & ~(63 << 21)
                if windows > 1:
                    flags |= windows << 21
                yield *base[:5], flags, tag


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    h, i = SHAPES[model][:2]
    for j, t in enumerate((g, d)):
        width, depth = (h, i) if j else (i, h)
        for tile in dict.fromkeys(variants(t, not j, depth)):
            if j and width % (tile[1] * ((tile[5] >> 21) & 63 or 1)):
                continue
            if not valid(not j, width, depth, tile):
                continue
            plan = (g if j else tile, tile if j else d, False, post)
            if not incompatible(SHAPES[model], plan):
                yield plan
