"""Cross vector output stores with operand prefetch and final workgroup fusion."""

from functools import cache
from pathlib import Path
from statistics import median

import lead
from bias import encode
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit, supported
from positions import control
from records import materialize
from tune import incompatible, restore, rows

ROOT = Path(__file__).resolve().parent
ADJ = 15 << 184


@cache
def nearest():
    result = {}
    with materialize(ROOT / "results") as (paths, _):
        data = rows(paths["neighbor-check"])
        header = next(data)
        assert header["device"]["rocr"] == "0" and header["captures"] >= 2
        for sample in data:
            key = sample["model"], sample["m"]
            proposals = sorted(
                (median(v["us"]), restore(v["plan"]))
                for v in sample["runs"]
                if "us" in v and v["kind"] in ("gate", "down", "cross")
            )
            # Take one channel mapping for each projection, including the
            # fastest rejected one if none won on its own. Recheck together.
            result[key] = tuple(
                next(
                    (p[j] for _, p in proposals if len(p[j]) == 7 and p[j][6] & ADJ),
                    None,
                )
                for j in (0, 1)
            )
    return result


def probes(tile, gate, h, i):
    if not tile:
        return
    assert tile[6] & ADJ and tile[6] & (1 << 27) == 0
    for method in (0, 1, 2, 4, 5, 6, 7):
        yield encode(tile, method)
    for probe in lead.choices(tile, gate, h, i):
        shift = (probe[6] >> lead.SHIFT) & 7
        distance = (probe[6] >> 29) & 3
        tag = (probe[6] & ~(7 << lead.SHIFT)) | (shift << 168)
        step = *probe[:6], tag
        if distance == 1 and shift in (1, 4, 5):
            yield step
        if probe[:6] != tile[:6] or distance != 1:
            continue
        for method in (2, 5):
            yield encode(step, method)


def finish(tile, gate, h):
    if not tile or not supported(tile):
        return
    threads = 32 * (tile[0] // tile[3]) * (tile[1] // tile[4])
    for method in (0, 2, 5):
        tile = encode(tile, method)
        if gate:
            for mode in (1, 2, 4, 5):
                if threads % (16 if mode % 3 == 2 else 32) == 0:
                    yield commit(tile, mode, True)
        else:
            for mode in (7, 8, 11, 12):
                width = 1 << ((mode - 1) % 4)
                if tile[1] % width or threads % (tile[1] // width):
                    continue
                for stripe in (0, tile[1] * 2):
                    if not stripe or h % stripe == 0:
                        yield collect(tile, mode, stripe)


def proposals(table, model, m):
    key = model, m
    if key not in nearest():
        return
    a, b = nearest()[key]
    base = table[key][1]
    g, d, direct, post = control(base) or base
    if direct or not supported(g) or not supported(d):
        return
    h, i, e, _ = SHAPES[model]
    post = setup(post, h, e)
    yield g, d, False, post
    for gate in probes(a, True, h, i):
        yield gate, d, False, post
    for down in probes(b, False, h, i):
        yield g, down, False, post
    for gate in finish(a, True, h):
        yield gate, d, False, post
    for down in finish(b, False, h):
        yield g, down, False, post


def options(table, model, m):
    for plan in dict.fromkeys(proposals(table, model, m)):
        if not incompatible(SHAPES[model], plan):
            yield plan
