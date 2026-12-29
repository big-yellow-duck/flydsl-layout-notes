"""Combine clocked projection pairs, then vary the conversion and reduction."""

from itertools import product, zip_longest
from random import Random

import batch
import compact
import join
import route_cache
import valid
import zero
from ablate import supported
from common import SHAPES
from prompt_boundary import anchors
from rank import unique

ROUTE = 31 << 8
LOW = (1 << 13) - 1
HINTS = 127 << 117


def ranked(model, m, ranking):
    g, d, _, post = anchors()[model, m]
    trials = ranking[model, m]
    left = unique((a for a, b, _, f in trials if b == d and f == post), 12)
    right = unique((b for a, b, _, f in trials if a == g and f == post), 12)
    assert left and right
    for a, b in product([g, *left], [d, *right]):
        yield a, b, False, post
    for a, b in ((left[0], right[0]), (g, d)):
        ref = a, b, False, post
        table = {(model, m): (ref, ref)}
        for source in (compact, batch, join, valid, zero, route_cache):
            for plan in source.options(table, model, m):
                if plan[0] == a and plan[1][:6] == b[:6]:
                    yield plan
        for variant in range(1, 17):
            code = (post & ~ROUTE) | variant << 8
            yield a, (*b[:6], b[6] & ~HINTS), False, code


def adjust(tile, hint):
    return *tile[:6], (tile[6] & ~HINTS) | hint


def combine(model, m, ranking):
    g, d, _, post = anchors()[model, m]
    plans = ranking[model, m]
    # Rank unchanged schedules for the projection pair. Preserve the
    # conversion hint independently of the down kernel selection.
    pairs = unique(
        ((a, b) for a, b, _, f in plans if f == post and b[6] & HINTS == d[6] & HINTS),
        9,
    )
    heads = unique((f & ~LOW for _, _, _, f in plans), 4)
    routes = unique(((f & ROUTE, b[6] & HINTS) for _, b, _, f in plans), 6)
    finishes = unique((f & 255 for _, _, _, f in plans), 8)
    # Force independent confirmation of the projection and post changes.
    for a, b in pairs:
        yield a, b, False, post
    for head, (route, hint), finish in product(heads, routes[:4], finishes[:4]):
        yield g, adjust(d, hint), False, head | route | finish
    rng = Random(737 + m)
    for _ in range(660):
        a, b = rng.choice(pairs)
        route, hint = rng.choice(routes)
        f = rng.choice(heads) | route | rng.choice(finishes)
        yield a, adjust(b, hint), False, f


def options(table, model, m, *studies):
    key = model, m
    if key not in anchors():
        return
    seed = anchors()[key]
    yield seed
    first, second, *extra = studies
    # Screens run at different times. Interleave their rankings and
    # reserve the direct comparison for the common graph rotation.
    interleaved = [
        p
        for pair in zip_longest(first[key], second[key])
        for p in pair
        if p is not None
    ]
    trials = (
        combine(model, m, extra[0]) if extra else ranked(model, m, {key: interleaved})
    )
    shape = SHAPES[model]
    for p in trials:
        if not 1 <= (p[3] >> 8) & 31 <= 16 and (p[1][6] | seed[1][6]) & HINTS:
            continue
        # The schedule-only control has to work on the incumbent too.
        if supported(shape, p) and supported(shape, (*seed[:3], p[3])):
            yield p
