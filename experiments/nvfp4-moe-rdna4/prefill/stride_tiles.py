"""Issue K16 reads two fragments at a time when a wave needs 48–128 sums."""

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
    WHOLE,
    XOR,
)
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import anchors
from ordered_reads import SHIFT as ORDER
from tune import incompatible


def wave_tiles(avg):
    # Channel counts cover the gate and up together. A 48-row wave
    # gets one paired and one single 64-bit read for the activation.
    if avg < 160:
        yield 96, 48, 32
        yield 96, 48, 64
        yield 96, 96, 32
    if avg > 100:
        yield 144, 48, 32
        yield 144, 48, 64
        yield 192, 48, 32
        yield 192, 96, 32
        yield 192, 48, 64
        yield 128, 64, 64
        yield 192, 64, 64
        if avg > 200:
            yield 256, 64, 64


def variants(gate, k, mean):
    pair = 1 + int(gate)
    bn = 128 // pair
    f = XOR | STATIC | SCALE_LANES | PACK_OUT | EARLY
    if gate:
        f |= (3 << 47) | GRID | SHIFT
    else:
        f |= MASKED
    for bm, gm, channels in wave_tiles(mean):
        for bk in (64, 128):
            if k % bk or (bk == 128 and gm * channels > 3072):
                continue
            nt = 32 * (bm // gm) * (128 // channels)
            assert 128 <= nt <= 512
            for order in (66, 68, 70, 74, 78, 82, 85, 90):
                # Keep at most two operand banks with eight pending WMMA
                # results when the running sum already occupies 128 VGPRs.
                if order == 90 and gm * channels > 3072:
                    continue
                u = 1 | VECTORS | (order << ORDER)
                programs = [(f | REUSE | MASKED, u | (6 << 70))]
                if order in (66, 70, 74, 78):
                    programs.append((f, u | WHOLE | (5 << 70)))
                if order in (66, 74) and (bm + 128) * bk + 128 * (k // 16) <= 62 * 1024:
                    programs.append((f | MASKED, u | BANK | (2 << 70)))
                for flags, tag in programs:
                    tile = bm, bn, bk, gm, channels // pair, flags, tag
                    if gate:
                        yield commit(tile, 5, True)
                    else:
                        yield collect(tile, 12, 128)


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if (model, m) not in anchors() or m * top < 56 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for tile in variants(gate, h if gate else i, m * top / e):
            plan = (tile, d, False, finish) if gate else (g, tile, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
