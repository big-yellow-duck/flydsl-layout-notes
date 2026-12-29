"""Pair shortlisted split-K wave tiles with the current full-layer choices."""

from functools import cache

from common import RESULTS
from extensions import BANDS
from rank import projections


@cache
def stages(kind):
    return projections([RESULTS / f"{kind}.jsonl"])


def compose(table, model, m, kind):
    g, d, direct, post = table[model, m][1]
    if direct:
        return
    if len(g) == 7 and (g[5] & BANDS or g[6] >> 31 & 1):
        return
    if len(d) == 7 and d[5] & (BANDS | 1 << 54):
        return
    ranks = stages(kind)
    gates = ranks[model, m, "gate"][:6]
    downs = ranks[model, m, "down"][:6]
    for gate in gates:
        yield gate, d, False, post
    for down in downs:
        yield g, down, False, post
    for gate in gates[:3]:
        for down in downs[:3]:
            yield gate, down, False, post
    if m <= 512:
        # Include the neighboring panel's reductions. Activation ordering
        # follows each selected wave tile when the full layer is launched.
        for neighbor in (m // 2, m * 2):
            a, b, other_direct, end = table[model, neighbor][1]
            if other_direct or (len(a) == 7 and a[5] & BANDS):
                continue
            if len(a) == 7 and a[6] >> 31 & 1:
                continue
            if len(b) == 7 and b[5] & (BANDS | 1 << 54):
                continue
            for gate in gates[:2]:
                yield gate, b, False, end
            for down in downs[:2]:
                yield a, down, False, post


def options(table, model, m):
    yield from compose(table, model, m, "warp")
