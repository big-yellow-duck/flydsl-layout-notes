"""Give short expert descriptors a different wave tile in the fused layer."""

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
from late_rows import anchors
from tune import incompatible


def partitions(tile, gate):
    """One descriptor list, one of two independent producers per descriptor."""
    if len(tile) != 7 or not tile[6] >> 260:
        return (tile,)
    bm, bn, _, _, gn, f, u = tile
    options = u >> 260
    u &= (1 << 260) - 1
    cap = 16 * (options & 15)
    assert 0 < cap <= bm and not f & ((3 << 15) | (2047 << 36))
    assert not u & (1023 << 17) and (u >> 144) & 15
    threshold = min(cap, bm - 1)
    main = (*tile[:6], u | (threshold << 17))
    # Both launches see the same counter for a given descriptor (gate)
    # or token and output interval (down). Keep BN and the formats fixed.
    gm = 16 * (1 + ((options >> 4) & 3))
    bk = 128 if options & 64 else 64
    assert cap % gm == 0 and cap // gm <= 4
    flags = 4 | 256 | 4096 | (1 << 49) | (1 << 51) | (1 << 53)
    flags |= (5 << 30) | (5 << 33) | (f & (3 << 47))
    if gate:
        flags |= (1 << 50) | (1 << 52)
    else:
        flags |= f & (7 << 18)
    tag = 1 | (2 << 14) | (6 << 70) | (u & (15 << 144))
    if options & 128:
        # Two-column K16 reads and paired FP32 multiply-adds.
        tag |= (66 if gm <= 32 else 70 if gm == 64 else 194) << 208
        if gm == 16:
            tag |= 2 << 200
    short = (cap, bn, bk, gm, gn, flags, tag | (threshold << 17) | (1 << 26))
    return (short, main) if options & 256 else (main, short)


def main_tiles(gate, mean):
    bn, gn = (64, 16) if gate else (128, 32)
    flags = XOR | MASKED | STATIC | SCALE_LANES | EARLY | PACK_OUT | REUSE
    if gate:
        flags |= GRID | SHIFT | (3 << 47)
    for bm, gm in ((64, 32), (128, 64), (192, 64)):
        if bm == 192 and mean < 112 or bm == 64 and mean > 160:
            continue
        tag = 1 | VECTORS | (6 << 70) | ((70 if gm == 64 else 66) << 208)
        tile = bm, bn, 64, gm, gn, flags, tag
        yield commit(tile, 5, True) if gate else collect(tile, 12, 128)


def splits(tile, gate, k, mean):
    bm = tile[0]
    for cap in (16, 32, 48, 64, 96, 128, bm):
        if cap > bm or cap == 128 and bm == 192 and mean >= 256:
            continue
        if cap > mean + 32 and cap != bm:
            continue
        for gm in (16, 32, 48, 64):
            if cap % gm or cap > 4 * gm or gm == 16 and cap >= 64:
                continue
            for bk in (64, 128):
                if k % bk or (cap + 128) * bk > 60 * 1024:
                    continue
                for packed in (0, 1):
                    if gm == 48 and not packed:
                        continue
                    variant = (
                        (cap // 16)
                        | ((gm // 16 - 1) << 4)
                        | ((bk == 128) << 6)
                        | (packed << 7)
                    )
                    for reverse in (0, 1) if packed and bk == 64 else (0,):
                        options = variant | (reverse << 8)
                        yield *tile[:6], tile[6] | (options << 260)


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
        for main in main_tiles(not j, mean):
            # Include the matching single-launch control.
            for t in dict.fromkeys([main, *splits(main, not j, k, mean)]):
                plan = g if j else t, t if j else d, False, finish
                if not incompatible(SHAPES[model], plan):
                    yield plan
