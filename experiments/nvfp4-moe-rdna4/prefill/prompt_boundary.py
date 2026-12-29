"""Tune the two memory-limited prefill cases around the cross-study winners."""

from functools import cache
from itertools import product
from pathlib import Path

from bias import encode
from common import SHAPES
from outcomes import passed
from panels import valid
from phase import encode as rotate
from rank import canonical
from records import materialize
from retention import choices, request
from tune import incompatible, restore, rows

ROOT = Path(__file__).resolve().parent
RECORD = "joint-check"
PHASE = rotate(1023)
PREFETCH = (3 << 29) | (7 << 168)
ROTATE = 31 << 152
SPAN = 63 << 21


@cache
def anchors():
    with materialize(ROOT / "results") as (paths, _):
        data = rows(paths[RECORD])
        header = next(data)
        assert header["device"]["rocr"] == "0"
        result = {}
        for sample in data:
            winners = [
                r
                for r in sample["runs"]
                if r["kind"] == "both" and "paired" in r and passed(r)
            ]
            best = min(winners, key=lambda r: r["paired"]["new_us"])
            key = sample["model"], sample["m"]
            result[key] = canonical(restore(best["plan"]))
        return result


def lead(tile, bits, depth):
    assert (not depth) == (not bits)
    code = (tile[6] & ~PREFETCH) | (depth << 29) | (bits << 168)
    return *tile[:6], code


def start(tile, order, index):
    tag = (tile[6] & ~(PHASE | ROTATE)) | rotate(order) | index << 152
    return *tile[:6], tag


def delays(tile, bits, gate):
    yield tile
    for distance in (1, 2, 3):
        if distance == 2 and not gate:
            continue
        for mask in bits:
            yield lead(tile, mask, distance)


def gates(g):
    assert g[:5] == (48, 64, 128, 16, 16)
    assert g[6] & (1 << 62)  # LDS scale bank
    base = g[6] >> 152 & 31
    orders = (0, 4, 12, 16, 21, 32 + 256 + 17, 32 + 256 + 68, 32 + 256 + 136)
    for order, layout in product(orders, dict.fromkeys((base, 0, 1, 4, 11, 15))):
        tile = start(g, order, layout)
        for step in (tile, lead(tile, 1, 1)):
            yield step
            if layout == base:
                yield 64, *step[1:]
                yield encode(step, 5)
                yield encode(step, 6)
                yield request(step, 7)
    for step in delays(g, (1, 2, 3), True):
        yield from choices(step)
        for variant in (2, 5, 6, 7):
            tile = encode(step, variant)
            yield tile
            yield 64, *tile[1:]


def downs(d, hidden):
    assert d[:5] == (48, 128, 128, 16, 32)
    # Evaluate each output stripe size with the same coefficient order.
    for step in delays(d, (1, 2, 3, 4, 5, 6, 7), False):
        yield step
        if step[6] >> 168 & 7 in (0, 4):
            yield from choices(step)
        for segments in (1, 2, 4, 5, 8, 10, 16, 20):
            if hidden % (segments * d[1]):
                continue
            suffix = segments if segments > 1 else 0
            flags = (step[5] & ~SPAN) | (suffix << 21)
            tile = *step[:5], flags, step[6]
            yield tile
            yield *tile[:6], tile[6] ^ (1 << 27)
            if step[6] >> 168 & 7 in (0, 4, 5):
                for store in (3, 7):
                    yield request(tile, store)
                    yield request(tile, store, inputs=5)
                    yield request(tile, store, inputs=0)
        for code in (2, 5, 6, 7):
            step = encode(step, code)
            yield step
            yield 64, *step[1:]


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    h, i = SHAPES[model][:2]
    yield g, d, False, post
    for a in dict.fromkeys(gates(g)):
        if valid(True, i, h, a) and not incompatible(
            SHAPES[model], (a, d, False, post)
        ):
            yield a, d, False, post
    for b in dict.fromkeys(downs(d, h)):
        if valid(False, h, i, b) and not incompatible(
            SHAPES[model], (g, b, False, post)
        ):
            yield g, b, False, post
