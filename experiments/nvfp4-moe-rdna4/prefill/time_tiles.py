"""Use consecutive K16 steps to fill an issue group on short row tiles."""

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
    VECTORS,
    XOR,
)
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import anchors
from lds_planes import LEFT, RIGHT
from ordered_reads import SHIFT as ORDER
from pulses import SHIFT as BATCH
from tune import incompatible

TILES = ((64, 16), (80, 16), (64, 32), (96, 32))


def groups(gm, bk):
    # Keep two output fragments per group of 16 rows. Any one sum sees
    # its contributions in K order, even when four steps coexist.
    for depth in (2, 3) if gm == 16 else (2,):
        span = 1 << (depth - 1)
        assert span * gm // 8 in (4, 8)
        for policy in (65, 66, 69, 70, 73, 74, 78, 82, 86, 90):
            issue = (policy - 1) // 8 % 4
            if span == bk // 16 and issue:
                continue
            yield (policy << ORDER) | (depth << BATCH)


def variants(gate, k, tiles=TILES):
    bn, gn = (64, 16) if gate else (128, 32)
    f = XOR | EARLY | STATIC | SCALE_LANES | PACK_OUT | MASKED
    if gate:
        f |= (3 << 47) | GRID | SHIFT
    for bm, gm in tiles:
        for bk in (64, 128):
            if k % bk:
                continue
            for program in groups(gm, bk):
                u = program | 1 | VECTORS | (6 << 70)
                policy = program >> ORDER
                paths = [(f | REUSE, u)]
                if policy in (65, 66, 70, 73, 74):
                    level = (bk // 16).bit_length()
                    paths.append((f | REUSE, u | (level << LEFT) | (level << RIGHT)))
                if policy in (65, 66, 69, 70, 74, 78):
                    stages = 1 if k % (2 * bk) == 0 else 0
                    assert (bm + 128) * bk + 128 * (k // 16) < 62 * 1024
                    paths.append((f, u | BANK | (stages << 11) | (1 << 152)))
                for flags, tag in paths:
                    yield bm, bn, bk, gm, gn, flags, tag


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if (model, m) not in anchors() or m * top / e not in (64, 80):
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for tile in variants(gate, h if gate else i):
            a, b = (commit(tile, 5, True), d) if gate else (g, collect(tile, 8, 0))
            plan = (a, b, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
