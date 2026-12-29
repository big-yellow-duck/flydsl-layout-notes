"""Move scale expansion into a double-buffered loop over paired LDS packets."""

from itertools import product

from common import SHAPES
from paired_rows import SHIFT as ROWS
from paired_rows import choices as layouts
from paired_rows import validate
from positions import control

__all__ = ["options", "validate"]
SHIFT = 224


def candidates(tile, gate, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, _ = tile
    rows = gm // 16
    cols = gn // 16 * (2 if gate else 1)
    total = rows * cols
    if (
        rows not in (1, 2, 4)
        or cols not in (2, 4)
        or total not in (2, 4, 8)
        or not f & 4096
        or (rows == 1 and f & (3 << 13))
    ):
        return
    for v in layouts(tile, gate, k):
        a = (v[6] >> ROWS) & 15
        b = (v[6] >> (ROWS + 4)) & 15
        if b not in (2, 3, 4, 5) or a != (b if rows > 1 else 0):
            continue
        flags = v[5] & ~((3 << 57) | (3 << 9))
        tag = v[6] & ~((3 << 124) | (3 << 3) | (3 << 7) | (7 << 11) | (511 << 49))
        for issue, packed, offset, late in product(range(2), repeat=4):
            code = 1 + issue + 2 * packed + 4 * offset + 32 * late
            if b in (2, 5) and (late or offset):
                continue
            variants = [code]
            if total == 8 and b in (3, 4):
                variants.append(code + 8)
            if rows > 1 and b == 3 and not late:
                variants.append(code + 16)
            if b == 4 and not offset and not late:
                variants.append(code + 64)
            for variant in variants:
                yield bm, bn, bk, gm, gn, flags, tag | (variant << SHIFT)


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in candidates(g, True, h):
            yield a, d, False, post
        for b in candidates(d, False, i):
            yield g, b, False, post
