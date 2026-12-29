"""Extend the single-workgroup schedule for large, coarse projection tiles."""

from common import SHAPES
from front import options as scheduling


def options(table, model, m):
    g, d, direct, post = table[model, m][1]
    _, _, _, top = SHAPES[model]
    routes = m * top
    if direct or routes <= 16384 or routes > 81920 or min(g[0], d[0]) < 16:
        return
    # Leave the earlier front settings intact when transferring a preset.
    start = g, d, False, post % (1 << 18)
    proposals = scheduling([start], model, m)
    for gate, down, _, key in proposals:
        if key >> 18:
            yield gate, down, False, key + (16 << 18)
    # Test both wave reductions when the conversion is a separate call.
    for width in (2, 3):
        group = (17 + width) << 18
        for token in range(1, 17):
            yield g, d, False, group | (token << 13) | (post & 8191)
