"""Retune K16 issue order and scale reads on the winning partial-row tiles."""

from bias import encode
from commit_shapes import BANK, EARLY, GRID, MASKED, REUSE, WHOLE
from common import SHAPES
from late_rows import anchors as selected
from lds_planes import LEFT, RIGHT
from ordered_reads import SHIFT as ORDER
from pulses import SHIFT as BATCH
from tune import incompatible

RECORD = "partial-check"
SKEW = 152


def anchors():
    return selected(RECORD)


def changes(tile, gate, k):
    bm, bn, bk, gm, gn, f, u = tile
    policy = u >> ORDER & 255
    if policy < 128:
        return
    assert policy in (194, 197, 198, 201) and k % bk == 0
    assert (gm, bk) in {(32, 64), (32, 128), (48, 64), (48, 128), (64, 64), (64, 128)}
    assert not (u & (BANK | (7 << 11) | (255 << LEFT) | (127 << BATCH)))
    assert not f & (1 | 2 | 16 | 32 | 2048 | (3 << 13) | (7 << 59))

    # The high bit selects the live prefix of the wave. The lower bits
    # decide load grouping, independent products and register placement.
    raw = u & ~(255 << ORDER)
    for j in range(32):
        code = 193 + j
        if gm == 32 and j & 4:
            continue
        yield *tile[:6], raw | (code << ORDER)
        if gm == 32 and j in (0, 1, 8, 9, 16, 17, 24, 25):
            yield *tile[:6], raw | (code << ORDER) | (2 << BATCH)
    for origin in (0, 32, 96):
        yield *tile[:6], raw | ((policy - 64 + origin) << ORDER)
    for flag in (MASKED, GRID, EARLY, REUSE, 5 << 27):
        yield bm, bn, bk, gm, gn, f ^ flag, u
    for code in (0, 2, 5, 7):
        yield encode(tile, code)
    yield *tile[:6], u ^ WHOLE
    yield *tile[:6], u ^ (1 << 63)
    # Give both operands the same K16 lane layout. The partial wave
    # keeps the original leading dimension for its unused registers.
    for layout in (2, 3, 4, 8, 12):
        yield *tile[:6], u | layout << LEFT | layout << RIGHT

    channels = bn * (2 if gate else 1)
    budget = (bm + channels) * bk + channels * (k // 16)
    if budget > 62 * 1024:
        return
    count = k // bk
    span = min(256 // bk, count & -count)
    for log in dict.fromkeys((0, span.bit_length() - 1)):
        bank = u | BANK | (log << 11)
        for skew in (0, 1, 4, 12):
            tag = bank | (skew << SKEW)
            yield *tile[:6], tag
            if not skew:
                yield bm, bn, bk, gm, gn, f ^ REUSE, tag


def options(table, model, m):
    if (model, m) not in anchors():
        return
    h, i, _, _ = SHAPES[model]
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, direct, post
    for gate, base, k in ((True, g, h), (False, d, i)):
        for tile in dict.fromkeys(changes(base, gate, k)):
            plan = (tile, d, False, post) if gate else (g, tile, False, post)
            if tile != base and not incompatible(SHAPES[model], plan):
                yield plan
