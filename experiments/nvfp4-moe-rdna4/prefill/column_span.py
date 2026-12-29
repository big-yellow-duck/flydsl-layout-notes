"""Give each 16-row wave four or eight output fragments on a short expert."""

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
from late_rows import anchors, threads
from paired_planes import LANES
from panels import valid
from tune import incompatible


def groups(mean):
    # The five-wave case holds 80 rows. A sixth wave trades idle work at
    # the mean for a single weight read at row counts from 81 through 96.
    if mean <= 80:
        for rows in (64, 80, 96, 112):
            yield rows, 64
            yield rows, 128
    else:
        for rows in (128, 144, 160, 176, 192):
            yield rows, 128


def protocols(span, bk):
    for policy in (1, 5, 25, 73) if span == 64 else (1, 2, 6, 10, 26):
        if span == 128 and bk == 128 and policy in (1, 6):
            continue
        yield policy, 0, REUSE, 0
        if policy not in (5, 6, 25, 26):
            yield policy, 17, TIE, 0
        if policy in (1, 2, 25):
            yield policy, 0, 0, BANK | (1 << 152)


def variants(gate, n, k, mean):
    count = 2 if gate else 1
    bn = 128 // count
    flags = XOR | EARLY | SCALE_LANES | MASKED | STATIC | PACK_OUT | 2048 | (3 << 59)
    if gate:
        flags |= (3 << 47) | GRID | SHIFT
    for bm, span in groups(mean):
        for bk in (64, 128):
            if k % bk:
                continue
            for policy, layout, reuse, bank in protocols(span, bk):
                if bank:
                    step = k // bk
                    bank |= (
                        min(2 if bk == 64 else 1, (step & -step).bit_length() - 1) << 11
                    )
                    if (bm + 128) * bk + 128 * (k // 16) >= 62 * 1024:
                        continue
                tag = (
                    bank
                    | 1
                    | VECTORS
                    | (6 << 70)
                    | (policy << POLICY)
                    | (layout << LANES)
                )
                t = bm, bn, bk, 16, span // count, flags | reuse, tag
                assert valid(gate, n, k, t) and 128 <= threads(t) <= 512
                yield commit(t, 5, True) if gate else collect(t, 8, 0)


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    mean = m * top / e
    if mean not in (64, 80, 128, 160) or (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for t in variants(gate, i if gate else h, h if gate else i, mean):
            plan = (t, d, False, finish) if gate else (g, t, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
