"""Batch the final FP8 row reads and compact completed tokens by wave."""

from functools import cache
from pathlib import Path

from common import SHAPES
from drain_sweep import WIDTHS, collect
from finish_codes import setup
from fuse import OFFSET, commit, supported
from outcomes import passed
from rank import canonical
from records import materialize
from tune import incompatible, restore, rows

ROOT = Path(__file__).resolve().parent
RECORD = "folded-check"
METHOD = 172
WRAP = 232


@cache
def anchors(record=RECORD):
    result = {}
    with materialize(ROOT / "results") as (paths, _):
        data = rows(paths[record])
        header = next(data)
        assert header["device"]["rocr"] == "0"
        for case in data:
            winners = [
                r
                for r in case["runs"]
                if r["kind"] not in ("current", "schedule")
                and "paired" in r
                and passed(r)
            ]
            if not winners:
                continue
            trial = min(winners, key=lambda r: r["paired"]["new_us"])
            key = case["model"], case["m"]
            result[key] = canonical(restore(trial["plan"]))
    return result


def threads(tile):
    bm, bn, _, gm, gn = tile[:5]
    return 32 * (bm // gm) * (bn // gn)


def reset(tile):
    code = tile[6] & ~((15 << OFFSET) | (7 << METHOD) | (15 << WRAP))
    return *tile[:6], code


def gates(tile):
    for mode in range(1, 7):
        span = (32, 16, 64)[(mode - 1) % 3]
        if threads(tile) % span:
            continue
        bare = commit(reset(tile), mode, True)
        for span_code in range(1, 9):
            yield *bare[:6], bare[6] | span_code << WRAP


def downs(tile, h):
    bn = tile[1]
    # Test the ballot on the current stripe, then vary the number of
    # neighboring column blocks read together by the final reduction.
    stripe = WIDTHS[(tile[5] >> 18) & 7] if (tile[6] >> OFFSET) & 15 else 0
    for mode in (7, 8, 11, 12):
        width = 1 << ((mode - 1) % 4)
        if bn % width or threads(tile) % (bn // width):
            continue
        for size in dict.fromkeys((stripe, 0, bn, 2 * bn, 4 * bn)):
            if size not in WIDTHS or size and h % size:
                continue
            bare = collect(reset(tile), mode, size)
            for method in (0, 3, 4, 5):
                if method and size != stripe:
                    continue
                for ballot in (0, 1) if method else (1,):
                    yield *bare[:6], bare[6] | method << METHOD | ballot << WRAP


def options(table, model, m):
    if (model, m) not in anchors():
        return
    base = anchors()[model, m]
    g, d, direct, post = base
    assert not direct and supported(g) and supported(d)
    h, _, e, _ = SHAPES[model]
    finish = setup(post, h, e)
    yield base
    for a in gates(g):
        if not incompatible(SHAPES[model], (a, d, False, finish)):
            yield a, d, False, finish
    for b in downs(d, h):
        if not incompatible(SHAPES[model], (g, b, False, finish)):
            yield g, b, False, finish
