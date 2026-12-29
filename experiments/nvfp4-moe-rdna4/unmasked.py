"""Retest the down tiles with unconditional LDS publication on live workgroups."""

from ablate import unique
from common import RESULTS, SHAPES
from extensions import OUTPUT, carry_store
from tune import rows


def controls(model):
    for study in ("refit", "hybrid"):
        data = rows(RESULTS / f"{study}-barriers.jsonl")
        next(data)
        for r in data:
            if r["model"] != model:
                continue
            assert r["masked"]["snippets"] and not r["control"]["snippets"]
            tile = r["tile"]
            assert tile[5] >> 55 & 3 == 3
            yield *tile[:5], tile[5] & ~(1 << 55), tile[6]


def candidates(model, anchor):
    g, d, direct, post = anchor
    assert not direct
    h = SHAPES[model][0]
    for ctrl in controls(model):
        yield g, ctrl, False, post
        yield g, carry_store(ctrl, d), False, post
        if len(d) == 7 and d[5] & OUTPUT and not d[5] & (1 << 54):
            windows = d[5] >> 21 & 63 or 1
            if h % (windows * ctrl[1]) == 0:
                tile = (*ctrl[:5], ctrl[5] | (d[5] & OUTPUT), ctrl[6])
                yield g, tile, False, post
                yield g, carry_store(tile, d), False, post


def options(table, model, m):
    yield from unique(model, m, candidates(model, table[model, m][1]))
