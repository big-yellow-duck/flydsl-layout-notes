"""Cover 64–80 routes with a single descriptor and a 64-channel weight panel."""

from commit_shapes import (
    BANK,
    DOUBLE,
    EARLY,
    GRID,
    MASKED,
    PACK_OUT,
    REUSE,
    SCALE_LANES,
    SHIFT,
    STATIC,
    TRIM,
    VECTORS,
    WHOLE,
    XOR,
)
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import anchors, threads
from panels import valid
from tune import incompatible

# Two waves along N leave room for more rows at GM=16. With a K256
# panel each row of weights supplies a full 128 consecutive bytes.
ROWS = ((64, 16), (80, 16), (96, 16), (96, 32), (96, 48), (128, 32), (128, 64))


def recipes(gate, gm, bk, k):
    base = XOR | STATIC | EARLY | PACK_OUT | SCALE_LANES
    if gate:
        base |= (3 << 47) | GRID | SHIFT
    masked = base | MASKED
    trim = (base | TRIM) if gm > 16 else masked
    regular = VECTORS | (6 << 70)
    yield masked | REUSE, regular | 1
    yield trim | 512, (VECTORS | 1 | WHOLE) | (2 << 70)
    if bk <= 128:
        yield masked | DOUBLE, regular | 2
    # Bank four, two or one panel's scales with a single 128-bit load.
    if k % 256 == 0:
        shift = {64: 2, 128: 1, 256: 0}[bk]
        yield trim, regular | 1 | BANK | (shift << 11)
    elif bk < 256:
        yield trim, regular | 1 | BANK


def tiles(gate, n, k):
    bn, gn = (32, 16) if gate else (64, 32)
    for bm, gm in ROWS:
        for bk in (64, 128, 256):
            if k % bk:
                continue
            for f, u in recipes(gate, gm, bk, k):
                tile = bm, bn, bk, gm, gn, f, u
                if not valid(gate, n, k, tile):
                    continue
                storage = (bm + 64) * bk * (2 if f & DOUBLE else 1)
                if u & BANK:
                    storage += 64 * (k // 16)
                if storage > 62 * 1024:
                    continue
                assert n % bn == 0 and threads(tile) % 32 == 0
                if gate:
                    yield commit(tile, 5 if gm <= 32 else 4, True)
                else:
                    yield collect(
                        tile, 8 if not u & BANK else 12, 0 if not u & BANK else 128
                    )


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if not 64 * e <= m * top <= 80 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    finish = setup(post, h, e)
    yield g, d, False, post
    for gate, n, k in ((True, i, h), (False, h, i)):
        for tile in dict.fromkeys(tiles(gate, n, k)):
            plan = (tile, d, False, finish) if gate else (g, tile, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
