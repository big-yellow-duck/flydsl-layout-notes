"""Transfer compiled wave and panel layouts at comparable mean routes per expert."""

from itertools import islice

from ablate import unique
from common import SHAPES
from extensions import BANDS, OUTPUT
from panels import valid
from visit import complete_columns, encode


def candidates(table, model, m):
    """Prioritize matches in mean routes per expert, then matches in K and N."""
    h, i, e, t = SHAPES[model]
    mean = m * t / e
    for name, (other_h, other_i, experts, top) in SHAPES.items():
        if model == name:
            continue
        for j in range(5, 14):
            size = 1 << j
            ratio = size * top / experts / mean
            if not 0.4 <= ratio <= 2.5:
                continue
            distance = max(ratio, 1 / ratio)
            mismatch = abs(other_h - h) + abs(other_i - i)
            yield (distance, mismatch, name, size), table[name, size][1]


def transfer(layout, n, k, gate):
    if len(layout) == 4 and layout[1] >= 100 and layout[0] >= 16:
        _, key, _, _ = layout
        policy = (key - 100) // 4
        if policy & (1 << 13):
            return
        width = policy >> 35 & 15
        cols = (4 if width <= 4 else 8) if width else (2 if gate or policy & 16 else 1)
        span = cols * (8 if gate else 16)
        if n % span:
            return
        if not complete_columns(policy >> 30 & 31, n // span):
            return encode(layout, 0)
        return layout
    if len(layout) != 7:
        return
    bm, bn, bk, gm, gn, f, u = layout
    # Preserve the order used by the recipient's conversion and reducer.
    # Leave workgroup-wide fusion, cached activations and short-tile
    # dispatch alone. Those involve more than one launcher.
    if (
        f & (32 | BANDS | (1 << 54))
        or u & ((511 << 17) | (1 << 31) | (3 << 47) | (1 << 62) | (63 << 64))
        or u >> 87
    ):
        return
    if n % bn or k % bk or (u >> 28 & 1 and (k // bk) % (u & 7)):
        return
    if (u >> 29) & 3 and k // bk <= 2:
        return
    f &= ~(OUTPUT & ~(1 << 17))
    # A visit order can require groups of columns the new model lacks.
    # Keep the tile but restore linear traversal in that case.
    if not complete_columns(u >> 79 & 31, n // bn):
        u &= ~(31 << 79)
    option = bm, bn, bk, gm, gn, f, u
    if valid(gate, n, k, option):
        return option


def plans(table, model, m, current):
    h, i = SHAPES[model][:2]
    gate, down, direct, post = current
    if direct or gate[0] < 16 or down[0] < 16:
        return
    if len(gate) == 7 and (gate[5] & BANDS or gate[6] & (1 << 31)):
        return
    if len(down) == 7 and (down[5] & (BANDS | 1 << 54) or (down[6] >> 64) & 63):
        return
    nominations = [(gate, down)]
    for _, (g, d, direct, _) in sorted(candidates(table, model, m)):
        if direct:
            continue
        left = transfer(g, i, h, True)
        right = transfer(d, h, i, False)
        nominations.append((left, right))
        if left and right:
            yield left, right, False, post

    def first(side):
        return list(
            islice(dict.fromkeys(pair[side] for pair in nominations if pair[side]), 10)
        )

    for a, g in enumerate(first(0)):
        for b, d in enumerate(first(1)):
            if min(a, b) == 0 or a + b <= 5:
                yield g, d, False, post


def options(table, model, m):
    if m >= 32:
        yield from unique(model, m, plans(table, model, m, table[model, m][1]))
