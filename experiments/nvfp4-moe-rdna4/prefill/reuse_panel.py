"""Wait for the final LDS reads, then reuse one K64 stage during the matrix loop."""

from common import SHAPES
from finish_codes import setup
from late_rows import anchors
from refill import design
from tune import incompatible


def variants(bm, gm, gate):
    # Reserve two register sets for both operands. At K64 all old
    # vectors then fit in these registers before the first overwrite.
    for policy in (176, 178, 186, 191, 242):
        for mode in range(9, 16):
            for distance in (0, 1) if mode in (9, 11, 14) else (1,):
                tile = design(bm, gm, gate, mode, policy, distance, full=True)
                # A single LDS panel permits one iteration per unrolled body.
                f, u = tile[5:]
                yield *tile[:5], f & ~16, (u & ~7) | 1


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
            for tile in variants(bm, gm, gate):
                plan = (tile, d, False, finish) if gate else (g, tile, False, finish)
                if not incompatible(SHAPES[model], plan):
                    yield plan
