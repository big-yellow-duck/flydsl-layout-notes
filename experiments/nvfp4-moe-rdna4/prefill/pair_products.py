"""Combine paired LDS operands with shortlisted explicit FP32 accumulations."""

from functools import cache
from pathlib import Path
from statistics import median

import paired_rows
from common import SHAPES
from positions import control
from pulses import SHIFT
from records import materialize
from tune import restore, rows

HERE = Path(__file__).resolve().parent


@cache
def schedules():
    proposals = {}
    with materialize(HERE / "results") as (paths, _):
        data = rows(paths["pulse-layer"])
        header = next(data)
        assert header["device"]["rocr"] == "0"
        for r in data:
            order = sorted(
                (median(v["us"]), restore(v["plan"])) for v in r["runs"] if "us" in v
            )
            for j in (0, 1):
                candidates = [
                    p[j] for _, p in order if len(p[j]) == 7 and p[j][6] >> SHIFT
                ]
                proposals[r["model"], r["m"], j] = candidates[:2]
    return proposals


def choices(tile, model, m, j):
    for candidate in schedules().get((model, m, j), ()):
        for pair in paired_rows.choices(tile, not j, SHAPES[model][j]):
            tag = pair[6] >> paired_rows.SHIFT
            left, right = tag & 15, tag >> 4
            if left not in (0, 2, 3, 4, 5) or right not in (0, 2, 3, 4, 5):
                continue
            assert candidate[:5] == tile[:5]
            yield *candidate[:6], candidate[6] | tag << paired_rows.SHIFT


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    if not direct:
        for a in choices(g, model, m, 0):
            yield a, d, False, post
        for b in choices(d, model, m, 1):
            yield g, b, False, post
