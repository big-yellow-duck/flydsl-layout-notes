"""Pair independent K-loop winners with the best fused output path."""

from functools import cache

from bias import encode
from carry import proposals
from common import SHAPES
from drain_sweep import WIDTHS, collect
from finish_codes import setup
from fuse import OFFSET, commit, supported
from late_rows import ROOT, anchors, threads
from records import materialize
from tune import incompatible

STUDIES = (
    "values",
    "lds",
    "rebal",
    "lead",
    "mixed",
    "stable",
    "joint",
    "planes",
    "neighbor",
    "groups",
    "fastpath",
    "pulse",
    "reads",
    "streamed",
)


@cache
def choices():
    with materialize(ROOT / "results") as (paths, _):
        return proposals(paths, STUDIES)


def compatible(tile):
    return supported(tile) and not (
        tile[6] & ((15 << OFFSET) | (3 << 9) | (7 << 84) | (3 << 91))
        or (tile[5] >> 55) & 3 == 3
    )


def retarget(tile, old, gate, h):
    """Keep the new tile's input mapping but change its output protocol."""
    mode = (old[6] >> OFFSET) & 15
    codes = dict.fromkeys((tile[6] >> 70 & 7, old[6] >> 70 & 7, 6))
    for index, code in enumerate(codes):
        v = encode(tile, code)
        nt = threads(v)
        if gate:
            for target in dict.fromkeys((mode or 5, 5, 6 if index == 0 else 5)):
                if nt % (32, 16, 64)[(target - 1) % 3] == 0:
                    yield commit(v, target, True)
        else:
            stripe = WIDTHS[(old[5] >> 18) & 7] if mode else 2 * v[1]
            if stripe and (stripe % v[1] or h % stripe):
                stripe = v[1]
            for target in dict.fromkeys((mode or 11, 12, 7 if index == 0 else 12)):
                width = 1 << ((target - 1) % 4)
                if v[1] % width or nt % (v[1] // width):
                    continue
                yield collect(v, target, stripe if target > 8 or target == mode else 0)


def options(table, model, m):
    key = model, m
    if key not in anchors():
        return
    g, d, direct, post = anchors()[key]
    assert not direct
    h, _, e, _ = SHAPES[model]
    finish = setup(post, h, e)
    yield g, d, False, post
    emitted = set()
    for a, b, _, _ in choices().get(key, {}):
        for is_gate, v in ((True, a), (False, b)):
            if not compatible(v):
                continue
            for new in retarget(v, g if is_gate else d, is_gate, h):
                plan = (new, d, False, finish) if is_gate else (g, new, False, finish)
                if plan not in emitted and not incompatible(SHAPES[model], plan):
                    emitted.add(plan)
                    yield plan
