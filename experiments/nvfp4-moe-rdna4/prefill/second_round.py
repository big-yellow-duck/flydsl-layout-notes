"""Retune the scale bank, K traversal and issue order after changing tile sizes."""

from functools import cache

from bias import encode
from commit_shapes import BANK, DOUBLE, EARLY, GRID, MASKED, REUSE, TRIM, WHOLE
from common import SHAPES
from dual import choices as dual
from late_rows import ROOT
from late_rows import anchors as fused
from outcomes import passed
from panels import valid
from phase import encode as rotate
from rank import canonical
from records import materialize
from tune import incompatible, restore, rows

RECORD = "retiled-check"


@cache
def anchors():
    result = fused().copy()
    with materialize(ROOT / "results") as (paths, _):
        data = rows(paths[RECORD])
        header = next(data)
        assert header["device"]["rocr"] == "0" and header["refine_folded"]
        done = set()
        for case in data:
            key = case["model"], case["m"]
            assert key not in done
            done.add(key)
            controls = [r for r in case["runs"] if r["kind"] == "current"]
            assert len(controls) == 1 and restore(controls[0]["plan"]) == result[key]
            winners = [
                r
                for r in case["runs"]
                if r["kind"] not in ("current", "schedule")
                and "paired" in r
                and passed(r)
            ]
            if winners:
                trial = min(winners, key=lambda r: r["paired"]["new_us"])
                result[key] = canonical(restore(trial["plan"]))
        assert done == result.keys()
    return result


def changes(tile, gate, k):
    bm, bn, bk, gm, gn, f, u = tile
    if not u >> 144 & 15 or u >> 148 or k % bk:
        return
    assert not f & (1 | 2 | 32 | 128 | (2047 << 36) | (7 << 59))
    assert not u & ((3 << 9) | (511 << 17) | (1 << 28))
    if u & ((3 << 7) | (3 << 3)):
        return
    # An independent tuning of the output stage can change the number
    # of live registers left for the next panel.
    for code in (0, 2, 5, 6, 7):
        yield encode(tile, code)
    for flag in (MASKED, EARLY, GRID, REUSE, 5 << 27, 1 << 53):
        yield bm, bn, bk, gm, gn, f ^ flag, u
    for flags, tag in ((f, u ^ WHOLE), (f, u ^ (1 << 63)), (f ^ EARLY, u ^ WHOLE)):
        yield bm, bn, bk, gm, gn, flags, tag
    if gm >= 32:
        # Split the full and the partial expert tiles at workgroup scope.
        for trim in (0, TRIM, 1 << 57):
            flags = (f & ~(3 << 57)) | trim
            yield bm, bn, bk, gm, gn, flags, u
    yield from dual(tile, gate)
    # Whole-K scale storage needs one byte per output and K16 group.
    # Use a 16-byte load whenever possible without reading past K.
    channels = bn * (2 if gate else 1)
    lds = (bm + channels) * bk * (2 if f & DOUBLE else 1)
    budget = lds + channels * (k // 16)
    base = u & ~(BANK | (7 << 11) | rotate(1023))
    for step in (0, 4, 21, 424, 552, 676):
        tag = base | rotate(step)
        yield bm, bn, bk, gm, gn, f, tag
        if budget > 62 * 1024:
            continue
        span = min(256 // bk, (k // bk) & -(k // bk))
        for how in dict.fromkeys((0, span.bit_length() - 1)):
            bank = tag | BANK | (how << 11)
            for skew in (0, 1, 4, 12) if step in (0, 424) else (0, 4):
                yield bm, bn, bk, gm, gn, f, bank | (skew << 152)
                if not skew:
                    yield encode((bm, bn, bk, gm, gn, f, bank), 6)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    h, i, _, _ = SHAPES[model]
    assert not direct
    yield g, d, False, post
    for a in dict.fromkeys(changes(g, True, h)):
        if valid(True, i, h, a) and not incompatible(
            SHAPES[model], (a, d, False, post)
        ):
            yield a, d, False, post
    for b in dict.fromkeys(changes(d, False, i)):
        if valid(False, h, i, b) and not incompatible(
            SHAPES[model], (g, b, False, post)
        ):
            yield g, b, False, post
