"""Test complementary changes together at the two prefill transitions."""

from itertools import product
from random import Random

from common import SHAPES
from rank import canonical, unique
from threshold import CASES, previous
from tune import incompatible

LOW = (1 << 13) - 1
TRAFFIC = 127 << 117


def shortlist(first, alternate, plans):
    for g, d, direct, post in (first, alternate):
        assert not direct
        gates = unique(
            (a for a, b, _, tag in plans if b == d and tag == post and a != g), 8
        )
        downs = unique(
            (b for a, b, _, tag in plans if a == g and tag == post and b != d), 8
        )
        yield g, d, post
        for a, b in product([g, *gates], [d, *downs]):
            yield a, b, post


def options(table, model, m, trials):
    key = model, m
    if key not in CASES:
        return
    now = canonical(table[key][1])
    alternate = canonical(previous(model, m))
    plans = trials[key]
    anchors = [now, alternate]
    gates = [p[0] for p in anchors]
    downs = [p[1] for p in anchors]
    for a, b, tag in shortlist(now, alternate, plans):
        if a not in gates:
            gates.append(a)
        if b not in downs:
            downs.append(b)
        yield a, b, False, tag
    # Retain the original conversion and reduction while swapping the panel.
    ordered = sorted(
        gates,
        key=lambda g: next(
            (j for j, p in enumerate(plans) if p[0] == g and p[1] in downs[:2]),
            len(plans),
        ),
    )
    ranked = sorted(
        downs,
        key=lambda d: next(
            (j for j, p in enumerate(plans) if p[1] == d and p[0] in gates[:2]),
            len(plans),
        ),
    )
    for a, b, ref in product(ordered[:7], ranked[:7], anchors):
        plan = a, b, False, ref[3]
        if not incompatible(SHAPES[model], plan):
            yield plan
    rng = Random(1349 + m)
    for _ in range(320):
        a = rng.choice(gates)
        b = rng.choice(downs)
        layout = rng.choice(anchors)
        tag = rng.choice(anchors)[3] & ~LOW
        tag |= rng.choice(anchors)[3] & 255
        tag |= layout[3] & (31 << 8)
        b = *b[:6], (b[6] & ~TRAFFIC) | (layout[1][6] & TRAFFIC)
        plan = a, b, False, tag
        if not incompatible(SHAPES[model], plan):
            yield plan
