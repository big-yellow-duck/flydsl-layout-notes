"""Write the spare K64 panel between matrix instructions on the current one."""

from commit_shapes import (
    DOUBLE,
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
from tune import incompatible

REFILL = 248


def design(bm, gm, gate, mode, policy, ahead, full=False):
    f = (
        XOR
        | DOUBLE
        | TIE
        | SCALE_LANES
        | 2048
        | (3 << 59)
        | STATIC
        | PACK_OUT
        | MASKED
        | REUSE
    )
    f |= 8 if full else 0
    if gate:
        f |= (3 << 47) | GRID | SHIFT
    elif bm == 128:
        f |= EARLY
    u = 2 | VECTORS | (6 << 70) | (ahead << 29) | (policy << POLICY) | (mode << REFILL)
    tile = (bm, 64 if gate else 128, 64, gm, 16 if gate else 32, f, u)
    assert bm * 4 % threads(tile) == 256 % threads(tile) == 0
    return commit(tile, 5, True) if gate else collect(tile, 11, 128)


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if (model, m) not in anchors() or m * top < 48 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct and h % 128 == i % 64 == 0
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for bm, gm in ((64, 32), (128, 64), (64, 64)):
            if m * top >= 192 * e and gm < 64:
                continue
            if m * top < 100 * e and bm > 64:
                continue
            for policy in (128, 138, 168, 218):
                for mode in (1, 2, 3, 4, 6, 7):
                    for ahead in (0, 1) if mode in (1, 3) else (1,):
                        tile = design(bm, gm, gate, mode, policy, ahead)
                        plan = (
                            (tile, d, False, finish)
                            if gate
                            else (g, tile, False, finish)
                        )
                        if not incompatible(SHAPES[model], plan):
                            yield plan
