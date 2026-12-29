"""Try the paired K16 instruction orders again after changing tile geometry."""

from functools import cache

from bias import encode
from common import SHAPES
from k_pairs import SHIFT, choices
from late_rows import ROOT
from late_rows import anchors as original
from matched_pairs import compatible, complete
from paired_planes import LANES
from producer_slabs import MASK
from rank import unique
from records import materialize
from second_round import anchors as resized
from tune import best, incompatible, rows

CHECK_WORKLISTS = True


@cache
def ranking():
    """Use GPU 0 only to shortlist issue orders, separately for each projection."""
    with materialize(ROOT / "results") as (paths, _):
        path = paths["kpair-layer"]
        header = next(rows(path))
        assert header["device"]["rocr"] == "0" and header["mib"] == 256
        return best([path])


def policies(key, side):
    # Basic, interleaved and single-bank schedules serve as controls even
    # where the old tile used an entirely different register layout.
    data = ranking().get(key, ())
    first = unique(
        (
            code
            for t in data
            if len(t[side]) == 7 and (code := t[side][6] >> SHIFT & 255)
        ),
        6,
    )
    return list(dict.fromkeys([*first, 1, 2, 5, 9, 25, 29, 49, 73]))


def alternate(tile, side, width, order):
    """Preserve the new shape and epilogue. Rebuild the paired operand reads."""
    candidate = next(choices(tile, side == 0, width), None)
    if candidate is None:
        return
    tag = candidate[6] & ~(255 << SHIFT)
    for j, policy in enumerate(order):
        for plane in (0, 17, 34, 85) if j < 4 else (0, 17):
            flags = tag | (policy << SHIFT) | (plane << LANES)
            t = *candidate[:6], flags
            yield t
            if not plane and j < 3:
                for code in (2, 5, 6, 7):
                    yield encode(t, code)


def options(table, model, m):
    key = model, m
    if key not in resized():
        return
    shape = SHAPES[model]
    anchor = resized()[key]
    start = original()[key]
    active = table[key][1]
    yield anchor
    for side in (0, 1):
        order = policies(key, side)
        # Keep the other projection and the schedule fixed for comparison.
        # Also try a K-slice layout already selected for the same activation.
        for source in dict.fromkeys((anchor, active)):
            if source[2] or any(len(t) != 7 for t in source[:2]):
                continue
            if source == anchor and anchor[side] == start[side]:
                continue
            layout = active[side][6] & MASK if len(active[side]) == 7 else 0
            if side and not complete(source[0]):
                layout = 0
            for t in alternate(source[side], side, shape[side], order):
                row = t[6] & ~MASK
                for tag in dict.fromkeys((t[6], row, row | layout)):
                    parts = list(source)
                    parts[side] = *t[:6], tag
                    plan = tuple(parts)
                    if incompatible(shape, plan):
                        continue
                    if compatible(model, *plan) == plan:
                        yield plan
