"""Combine successful projection, conversion and worklist choices from full calls."""

from itertools import zip_longest

from ablate import unique
from extensions import BANDS

# Keep the second conversion and final reduction with the down projection.
DOWN_FIELDS = (1 << 13) - 1


def parts(plan):
    gate, down, _, post = plan
    return ((gate, post & ~DOWN_FIELDS), (down, post & DOWN_FIELDS))


def compatible(anchor, trial):
    g, d, direct, _ = trial
    # The two projections need to agree on the order of the intermediate.
    if (direct, g[0] == 1, d[0] <= 1) != (
        anchor[2],
        anchor[0][0] == 1,
        anchor[1][0] <= 1,
    ):
        return False
    if len(g) == 7 and (g[5] & (BANDS | 32) or g[6] & (1 << 31)):
        return False
    if len(d) == 7 and d[5] & BANDS:
        return False
    return g[2] is not True and d[2] is not True


def combine(anchor, ranked, depth):
    gate, down, direct, post = anchor
    yield anchor
    # Keep the fastest observed occurrence of each distinct kernel.
    # Lower ranks in a single sweep do not displace those in another sweep.
    eligible = [p for p in (anchor, *ranked) if compatible(anchor, p)]
    left, right = {}, {}
    for p in eligible:
        (g, pre), (d, end) = parts(p)
        left.setdefault(g, pre)
        right.setdefault(d, end)
    for j, (g, pre) in enumerate(list(left.items())[:depth]):
        for k, (d, end) in enumerate(list(right.items())[:depth]):
            if j + k > depth:
                continue
            yield g, d, direct, pre | end
            yield g, d, direct, post
            if j + k <= 2:
                yield g, d, direct, pre | (post & DOWN_FIELDS)
                yield g, d, direct, (post & ~DOWN_FIELDS) | end
    # Also try each finish on the incumbent without changing either tile.
    for p in eligible[:10]:
        yield gate, down, direct, p[3]


def options(table, model, m, *studies):
    key = model, m
    slots = [r.get(key, []) for r in studies]
    ranked = [p for row in zip_longest(*slots) for p in row if p]
    if not ranked:
        return
    count = 7 if 128 <= m <= 1024 else 5
    for anchor in dict.fromkeys(table[key]):
        yield from unique(model, m, combine(anchor, ranked, count))
