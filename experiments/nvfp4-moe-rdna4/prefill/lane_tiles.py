"""Choose which lanes visit adjacent output rows in the same weight panel."""

from itertools import product

from common import SHAPES
from locked_layout import RULES
from repack import mark


def direct(gate, vec, sub, coop, inner, scan, flags):
    assert vec in (1, 2) and sub in (2, 4, 8, 16, 32)
    assert coop in (1, 2, 4, 8) and sub * coop <= 32
    assert inner in (1, 2, 4) and inner <= sub
    key = (coop.bit_length() - 1) | ((inner.bit_length() - 1) << 2) | (scan << 4)
    mode = 1 + flags + (key << 48)
    return (1 if gate else 0), vec, sub, (-mode if gate else mode)


def settings(gate, top):
    for policy in (1, 1 + (3 << 10)):
        flags = policy | (32 if not gate and top == 10 else 0)
        yield flags
        yield flags | 256


def search(model, gate):
    h, i, _, top = SHAPES[model]
    panel = RULES[model][0 if gate else 1]
    k = h if gate else i
    n = i if gate else h
    if gate:
        assignments = ((4, 8), (8, 4), (16, 2), (32, 1))
    else:
        assignments = ((4, 4), (4, 8), (8, 2), (8, 4), (16, 2))
    for (sub, coop), vec in product(assignments, (1, 2)):
        if k % (16 * vec) or n % coop:
            continue
        inner = min(sub, panel[1] // (16 * vec))
        for scan in (0, 1, 2):
            # The transient BF16 values per lane grow as SUB shrinks.
            if not scan and (k + sub - 1) // sub > 256:
                continue
            if scan == 2 and k // (sub * 16 * vec) <= 2:
                continue
            for flags in settings(gate, top):
                yield direct(gate, vec, sub, coop, inner, scan, flags)
                if gate:
                    yield direct(gate, vec, sub, coop, inner, scan, flags | 2)
                elif inner > 1:
                    yield direct(gate, vec, sub, coop, 1, scan, flags)


def native_pair(model):
    _, _, _, top = SHAPES[model]
    cfgs = RULES[model]
    first = direct(True, 2, 16, 2, cfgs[0][1] // 32, 1, 1 | 256)
    last = direct(False, 2, 8, 4, cfgs[1][1] // 32, 0, 1 | (32 if top == 10 else 0))
    return first, last, True, 0


def packed(plan, model):
    a, b, direct, finish = plan
    l, r = RULES[model]

    def label(tile, panel):
        # The lane assignment sits above the panel tag.
        m, vec, sub, c = tile
        key = abs(c) - 1
        slot = key >> 48
        low = (1 + (key & ((1 << 40) - 1))) * (-1 if c < 0 else 1)
        base = mark((m, vec, sub, low), panel)
        return *base[:3], base[3] + ((-slot if c < 0 else slot) << 48)

    return label(a, l), label(b, r), direct, finish


def cases(model):
    left, right, _, _ = native_pair(model)
    for gate in (True, False):
        for tile in dict.fromkeys(search(model, gate)):
            candidate = (tile, right, True, 0) if gate else (left, tile, True, 0)
            yield gate, tile, packed(candidate, model)
