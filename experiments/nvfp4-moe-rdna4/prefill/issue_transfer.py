"""Transfer the fastest two-column LDS schedule to both real projections."""

from commit_shapes import (
    BANK,
    EARLY,
    GRID,
    MASKED,
    PACK_OUT,
    REUSE,
    SCALE_LANES,
    SHIFT,
    STATIC,
    TIE,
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
from panels import valid
from phase import encode
from tune import incompatible


def geometries(avg):
    if avg <= 100:
        yield 64, 32
        yield 64, 64
        yield 96, 32
    else:
        yield 128, 32
        if avg >= 160:
            yield 192, 64
            yield 256, 64
    yield 128, 64


def variants(gate, n, k, avg):
    bn, gn = (64, 16) if gate else (128, 32)
    # Policy 1 issues all four or eight products in a K16 group
    # before touching the first result with a dual FP32 multiply-add.
    f = XOR | SCALE_LANES | 2048 | STATIC | MASKED | PACK_OUT | (3 << 59)
    code = 1 | VECTORS | (6 << 70) | (1 << POLICY)
    if gate:
        f |= 3 << 47
    order = (GRID | SHIFT) if gate else 0
    # Keep the number of channels in the bank fixed. The scale reads
    # span four K64 stages if the projection width allows it.
    span = 2 if k % 256 == 0 else 1 if k % 128 == 0 else 0
    bank = BANK | (span << 11)
    for bm, gm in geometries(avg):
        for lane in (0, 17):
            for flags, loads in (
                (TIE | EARLY | order, 0),
                (TIE | EARLY | order | REUSE, 0),
                (TIE | EARLY, encode(21)),
                (EARLY | order, bank),
                (EARLY | order, bank | (1 << 152) | encode(424)),
                (order | REUSE, bank | (4 << 152) | encode(21)),
            ):
                tile = bm, bn, 64, gm, gn, f | flags, code | loads | lane << LANES
                assert valid(gate, n, k, tile)
                assert (bm + 128) * 64 + 128 * (k // 16) < 62 * 1024
                if gate:
                    yield commit(tile, 5, True)
                else:
                    yield collect(tile, 11, 128)
                if not loads:
                    # Retain a separate activation or reduction if it
                    # avoids register pressure in the projection.
                    yield tile


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if (model, m) not in anchors() or m * top < 56 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for tile in variants(gate, i if gate else h, h if gate else i, m * top / e):
            plan = (tile, d, False, finish) if gate else (g, tile, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
