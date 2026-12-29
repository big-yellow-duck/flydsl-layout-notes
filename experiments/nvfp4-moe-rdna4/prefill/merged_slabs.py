"""Combine sliced token writes with routing even if both GEMMs finish separately."""

from common import SHAPES
from matched_pairs import complete
from producer_slabs import options as fused
from producer_slabs import unsliced
from producer_slabs import validate as addresses
from slab import layouts
from tune import incompatible

CHECK_WORKLISTS = True


def validate():
    return addresses()


def merged(post, experts, slots):
    """Keep the worklist policy. Also check a second legal workgroup size."""
    start, tail = divmod(post, 1 << 18)
    if start and (start - 1) >> 16:
        return
    code = (start - 1 if start else 1) | 8
    if slots > 16384:
        code |= 16
    # A pinned preset can also run outside its original merged range.
    # Keep an available single-row conversion for that fallback.
    token = ((tail >> 13) - 1) % 16 + 1
    assert 1 <= token <= 16
    low = (tail & 8191) | token << 13
    for width in dict.fromkeys((code % 4, 1 if experts <= 256 else 2)):
        if (128 << width) < experts:
            continue
        yield (((code & ~3) | width) + 1) << 18 | low


def options(table, model, m):
    yield from fused(table, model, m)
    if m < 128:
        return
    shape = SHAPES[model]
    h, _, e, top = shape
    for gate, down, direct, post in dict.fromkeys(table[model, m]):
        if direct or len(gate) != 7 or len(down) != 7:
            continue
        if complete(gate) or complete(down) or min(gate[0], down[0]) < 16:
            continue
        if gate[6] >> 105 & 1 or gate[5] & 32:
            continue
        base = unsliced(gate)
        for finish in merged(post, e, m * top):
            for candidate in (base, *layouts(base, h)):
                plan = candidate, down, False, finish
                if not incompatible(shape, plan):
                    yield plan
