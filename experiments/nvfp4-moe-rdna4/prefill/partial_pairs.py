"""Fetch K32 pairs only for active rows in a partially occupied wave."""

from common import SHAPES
from finish_codes import setup
from k_pairs import SHIFT
from late_rows import anchors
from ordered_reads import SHIFT as ORDER
from paired_planes import LANES
from panels import valid
from partial_reads import validate as check_rows
from partial_reads import variants
from tune import incompatible


def validate():
    assert check_rows() > 0


def choices(gate, n, k, mean):
    # Use exactly the same row ownership and merging rules as the
    # single-step read experiment. Only the two-step layout changes.
    seen = set()
    for tile in variants(gate, k, mean):
        tag = tile[6] & ~(255 << ORDER)
        flags = tile[5] | 2048 | (3 << 59)
        base = (*tile[:5], flags, tag)
        if base in seen:
            continue
        seen.add(base)
        # Issue a full group, move the next read among the products, or
        # reuse one bank of four operand registers. Keep the scale order.
        for policy, layout in ((1, 0), (1, 17), (29, 0), (58, 0), (73, 17)):
            if policy == 58 and (tag >> 157) & 31 == 7:
                continue
            code = tag | (policy << SHIFT) | (layout << LANES)
            t = (*tile[:5], flags, code)
            assert valid(gate, n, k, t)
            yield t


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if (model, m) not in anchors() or m * top < 56 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for t in choices(gate, i if gate else h, h if gate else i, m * top / e):
            plan = (t, d, False, finish) if gate else (g, t, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
