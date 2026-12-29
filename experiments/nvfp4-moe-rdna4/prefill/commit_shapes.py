"""Search wave and workgroup shapes after fusing the last row or token."""

from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import anchors, threads
from panels import valid
from tune import incompatible

# Keep the K16 accumulation order and 16-byte loads. A projection uses
# 128 channels per block, split equally between gate and up if paired.
XOR = 4
DOUBLE = 16
MASKED = 256
TIE = 512
SCALE_LANES = 4096
STATIC = 1 << 49
GRID = 1 << 50
EARLY = 1 << 51
SHIFT = 1 << 52
PACK_OUT = 1 << 53
TRIM = 2 << 57
BANK = 1 << 62
WHOLE = 1 << 16
VECTORS = 2 << 14
REUSE = 5 << 30 | 5 << 33
STORE = 4 << 44
SHAPES_M = (
    (32, 16),
    (48, 16),
    (64, 16),
    (64, 32),
    (96, 32),
    (128, 32),
    (96, 48),
    (144, 48),
    (192, 48),
    (64, 64),
    (128, 64),
    (192, 64),
    (256, 64),
)


def geometries(avg):
    # On a partial tile let the idle waves share loading or drop one
    # group. Include a wider tile when most experts need a second one.
    for bm, gm in SHAPES_M:
        if avg < 40 and bm > 96 or avg < 80 and bm > 160:
            continue
        if avg >= 64 and gm == 16 or avg >= 192 and bm < 96:
            continue
        for bk in (64, 128):
            if bk == 64 and gm == 16 or bk == 128 and gm == 64 and bm == 64:
                continue
            yield bm, gm, bk


def projection(gate, bm, gm, bk):
    base = XOR | TIE | STATIC | EARLY | PACK_OUT
    if gate:
        base |= 3 << 47
        yield base | SCALE_LANES | GRID | SHIFT | TRIM, VECTORS | WHOLE | 1 | 6 << 70, 5
        yield (
            base | SCALE_LANES | MASKED | GRID | SHIFT | REUSE,
            VECTORS | 1 | 2 << 70,
            6,
        )
        yield base | SCALE_LANES | MASKED, VECTORS | 1 | 6 << 70, 4
        if gm < 64 or bk == 64:
            yield base | REUSE | MASKED, VECTORS | WHOLE | 1 | 5 << 70, 5
        if bk == 64 and bm <= 128 and gm >= 32:
            yield base | SCALE_LANES | DOUBLE | MASKED, VECTORS | 2 | 6 << 70, 5
    else:
        base |= MASKED
        yield base | SCALE_LANES | REUSE, VECTORS | 1 | 6 << 70, 12
        yield base | SCALE_LANES, VECTORS | 1 | 5 << 70 | BANK | STORE, 11
        yield base | SCALE_LANES, VECTORS | 1 | 2 << 70, 7
        yield base, VECTORS | 1 | 7 << 70 | STORE, 8
        if bk == 64 and bm <= 128 and gm >= 32:
            yield base | DOUBLE, VECTORS | WHOLE | 2 | 6 << 70 | STORE, 11


def tiles(gate, n, k, avg):
    bn, gn = (64, 16) if gate else (128, 32)
    for bm, gm, bk in geometries(avg):
        if k % bk:
            continue
        for flags, code, mode in projection(gate, bm, gm, bk):
            tile = (bm, bn, bk, gm, gn, flags, code)
            if not valid(gate, n, k, tile):
                continue
            storage = (bm + 128) * bk * (2 if flags & DOUBLE else 1)
            if code & BANK:
                storage += 128 * (k // 16)
            # Leave space for completion counters, broadcasts and alignment.
            if storage > 62 * 1024:
                continue
            width = 1 << ((mode - 1) % 4)
            span = (32, 16, 64)[(mode - 1) % 3] if gate else bn // width
            if threads(tile) % span:
                continue
            if gate:
                yield commit(tile, mode, True)
            else:
                stripe = 2 * bn if n % (2 * bn) == 0 else bn
                yield collect(tile, mode, stripe if mode > 8 else 0)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    h, i, e, top = SHAPES[model]
    avg = m * top / e
    finish = setup(post, h, e)
    yield g, d, False, post
    for a in tiles(True, i, h, avg):
        if not incompatible(SHAPES[model], (a, d, False, finish)):
            yield a, d, False, finish
    for b in tiles(False, h, i, avg):
        if not incompatible(SHAPES[model], (g, b, False, finish)):
            yield g, b, False, finish
