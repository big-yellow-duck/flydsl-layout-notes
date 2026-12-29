"""Visit corresponding pieces of different experts close together in time."""

import random

from common import SHAPES
from late_rows import anchors

BANDS = (1, 2, 3, 4, 6, 8, 12, 16)
SHIFT = 18 + 5 + 4
CHECK_WORKLISTS = True


def endpoint(n, j, bands, rule):
    if rule == 1:
        return min(n, j)
    if rule == 2:
        return n * j // bands
    if rule == 3:
        return (n * j + bands // 2) // bands
    return (n * j + bands - 1) // bands


def validate():
    """Validate descriptor addresses for empty experts and uneven populations."""
    rng = random.Random(89)
    for sizes in (
        [0] * 33,
        [1, 7, 0, 2, 97, 11, 3],
        [rng.randrange(19) for _ in range(512)],
    ):
        for bands in BANDS:
            for rule in range(4):
                storage = [None] * sum(sizes)
                portions = [0] * len(sizes)
                for j in range(1, bands + 1):
                    before = sum(portions)
                    previous = through = 0
                    for i, n in enumerate(sizes):
                        end = n if j == bands else endpoint(n, j, bands, rule)
                        amount = end - portions[i]
                        through += end
                        previous += portions[i]
                        first = before + through - previous - amount
                        for k in range(amount):
                            assert storage[first + k] is None
                            storage[first + k] = i, portions[i] + k
                        portions[i] = end
                assert sorted(storage) == [
                    (i, k) for i, n in enumerate(sizes) for k in range(n)
                ]


def options(table, model, m):
    base = anchors().get((model, m))
    if not base:
        return
    g, d, direct, post = base
    _, _, experts, top = SHAPES[model]
    if not (d[6] >> 144) & 15 or m * top <= d[0] * experts:
        return
    assert not direct and post >> SHIFT == 0
    yield base
    # Lanes visit consecutive route IDs. Optional barriers restrict
    # variation in token order across waves in a long worklist.
    original = ((post - (1 << 18)) & ~(8 << 23)) + (1 << 18)
    for j, bands in enumerate(BANDS):
        if bands > 8 and m * top < experts * d[0] * 6:
            continue
        for strategy in range(4) if j else (0,):
            for cadence in (0, 1, 2, 3):
                if not j and not cadence or (strategy > 1 and cadence not in (0, 2)):
                    continue
                style = j + strategy * 8 + cadence * 32
                yield g, d, False, original | (style << SHIFT)
