"""Try the successful LDS swizzles with scale banks and independent prefetch."""

from itertools import product

from bias import encode
from common import SHAPES
from lds_planes import choices
from prompt_boundary import anchors, lead, start
from tune import incompatible

ROUTE_HINTS = 127 << 117


def layouts(seed, gate, k):
    # Route conversion hints do not change how the projection stages a tile.
    hint = seed[6] & ROUTE_HINTS
    plain = (*seed[:6], seed[6] & ~ROUTE_HINTS)
    for tile in dict.fromkeys(choices(plain, k)):
        base = *tile[:6], tile[6] | hint
        yield base
        yield lead(base, 1 if gate else 4, 1)
        yield encode(base, 5 if (base[6] >> 70 & 7) == 2 else 2)
        if gate:
            yield lead(base, 3, 1)
            yield start(base, 21, 4)
        else:
            yield lead(base, 5, 1)
            yield *base[:6], base[6] ^ (1 << 27)
    for lhs, rhs in product((0, 3, 4, 7, 8, 11, 12), repeat=2):
        if lhs == rhs or not lhs or not rhs:
            continue
        tag = seed[6] | lhs << 176 | rhs << 180
        yield *seed[:6], tag
        yield lead((*seed[:6], tag), 1 if gate else 4, 1)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, _, post = anchors()[model, m]
    h, i = SHAPES[model][:2]
    yield g, d, False, post
    for a in dict.fromkeys(layouts(g, True, h)):
        if not incompatible(SHAPES[model], (a, d, False, post)):
            yield a, d, False, post
    for b in dict.fromkeys(layouts(d, False, i)):
        if not incompatible(SHAPES[model], (g, b, False, post)):
            yield g, b, False, post
