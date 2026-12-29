"""Measure distributing full FP32 scales and rotating the rows of a byte plane."""

from common import SHAPES

PRECAST = 148
ROTATE = 152
BANK = 1 << 62


def proposals(tile, gate, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    if (
        bk < 64
        or k % bk
        or f & (1 | 16 | 32 | 64 | (2047 << 36))
        or u
        & (
            (3 << 9)
            | (511 << 17)
            | (1 << 31)
            | (31 << 49)
            | (63 << 64)
            | (7 << 84)
            | (31 << 93)
            | (15 << 98)
        )
    ):
        return
    if (u >> 3 & 15 or u >> 29 & 3) and not u & BANK:
        return
    width = bn * (2 if gate else 1)
    pad = 0 if f & 4 else 8
    base = (bm + width) * (bk + pad)
    if u >> 33 & 63:
        return
    ret = u & ~(BANK | (1 << 28) | (7 << 11) | (1 << 63))
    if base + 4 * width * (bk // 16) <= 65536:
        yield bm, bn, bk, gm, gn, f | 2, ret
        for code in range(1, 13):
            yield bm, bn, bk, gm, gn, f | 2, ret | (code << PRECAST)
    # The resident bank is indexed by logical stage. A shifted stream
    # must permute the independently fetched scale plane as well.
    if u >> 39 & 31 or u >> 112 & 31:
        return
    if base + width * (k // 16) > 65536 or width & (width - 1):
        return
    levels = k // bk
    for tr in (0, 1, 2):
        span = 1 << tr
        if levels % span or span * bk > 256:
            continue
        for code in (0, 1, 2, 3, 4, 7, 11, 15, 19):
            yield bm, bn, bk, gm, gn, f & ~2, ret | BANK | (tr << 11) | (code << ROTATE)


def candidates(plan, model):
    gate, down, direct, finish = plan
    if direct:
        return
    h, i = SHAPES[model][:2]
    for a in proposals(gate, True, h):
        yield a, down, False, finish
    for b in proposals(down, False, i):
        yield gate, b, False, finish


def options(table, model, m):
    yield from candidates(table[model, m][1], model)
