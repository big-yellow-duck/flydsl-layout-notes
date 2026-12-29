"""Change workgroup order but preserve both projections' accumulation order."""

from finish_order import options as candidates
from phase import encode

ROTATION = encode(1023)


def options(table, model, m):
    # The first candidate is the previously measured complete layer.
    # Keep its K starting rules on both sides of every comparison.
    trial = iter(candidates(table, model, m))
    base = next(trial, None)
    if base is None:
        return
    yield base
    for plan in trial:
        if all(not (plan[j][6] ^ base[j][6]) & ROTATION for j in (0, 1)):
            yield plan
