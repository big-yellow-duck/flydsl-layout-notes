"""Recombine time-ranked projections after screening them on the reference card."""

from itertools import product

from ablate import supported
from check_stages import unsplit
from common import SHAPES
from finish_codes import setup
from fuse import supported as can_complete
from positions import control
from rank import canonical, unique

CHECK_WORKLISTS = True


def complete(tile):
    return len(tile) == 7 and (tile[6] >> 144) & 15


def producer_compatible(tile):
    # The fused producers now write K slices directly. The checks on the
    # consumer width, relative addressing and scratch layout stay in tune.
    if len(tile) != 7:
        return False
    return can_complete((*tile[:6], tile[6] & ~(15 << 87)))


def compatible(model, gate, down, direct, post):
    """Preserve consumer layout, completion counters and worklist requirements."""
    shape = SHAPES[model]
    h, _, experts, _ = shape
    if complete(gate) or complete(down):
        if direct or not (producer_compatible(gate) and producer_compatible(down)):
            return
        if down[6] >> 87 & 15 and not complete(gate):
            return
        if complete(down) and (down[5] >> 21) & 63:
            return
        # Completion initializes counters in the merged token conversion.
        post = setup(post, h, experts)
    if len(down) == 7 and (down[6] >> 117) & 127 and not 1 <= (post >> 8) & 31 <= 16:
        return
    plan = canonical((gate, down, direct, post))
    if supported(shape, plan):
        return plan


def group(plan):
    gate, down, direct, _ = plan
    if direct:
        return "direct", gate[3] < 0, down[0] == 0 and down[3] > 0
    if len(gate) == len(down) == 7:
        # Bands, shared row buffers and direct reductions have their
        # own producer-consumer constraints. Keep those pairs intact.
        if gate[5] & (32 | (2047 << 36)) or down[5] & (1 << 54):
            return None
        if gate[6] & (1 << 31) or down[6] & ((63 << 64) | (3 << 91)):
            return None
        return ("staged",)
    if len(gate) == len(down) == 4 and min(gate[0], down[0]) >= 16:
        return ("striped",)
    return None


def options(table, model, m, trials):
    key = model, m
    candidates = trials.get(key, ())
    if not candidates:
        return
    bases = [control(p) or p for p in table[key]]
    plans = list(dict.fromkeys([*bases, *candidates]))
    for category in dict.fromkeys(map(group, plans)):
        if not category:
            continue
        pieces = [p for p in plans if group(p) == category]
        if len(pieces) < 2:
            continue
        direct = pieces[0][2]
        gates = unique((p[0] for p in pieces), 8)
        downs = unique((p[1] for p in pieces), 8)
        endings = unique((p[3] for p in pieces), 4)
        for a, b, post in product(gates, downs, endings):
            plan = compatible(model, a, b, direct, post)
            if plan is not None:
                yield plan
                if (plain := unsplit(plan)) != plan:
                    yield plain
