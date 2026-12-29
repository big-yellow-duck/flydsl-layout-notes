"""Retest follow-up experiments against the first winners on GPU 1."""

from functools import cache

import carry
from records import materialize

STUDIES = (
    "refill",
    "retiled",
    "medium",
    "adjacent",
    "projection",
    "butterfly",
    "recycled",
    "transplant",
    "fourwide",
    "tempo2",
    "unequal",
    "temporal",
    "partial",
    "stride",
    "twinfinish",
    "gap",
)


@cache
def candidates():
    assert not set(STUDIES).intersection(carry.STUDIES)
    previous = carry.candidates()
    with materialize(carry.ROOT / "results") as (paths, _):
        latest = carry.proposals(paths, STUDIES)
    return {
        key: {p: tag for p, tag in group.items() if p not in previous.get(key, ())}
        for key, group in latest.items()
    }


def options(table, model, m):
    yield from carry.controls(candidates().get((model, m), ()))
