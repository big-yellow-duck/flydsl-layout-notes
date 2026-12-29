"""Place LDS reads according to per-wave operand reuse in the K16 loop."""

from common import SHAPES
from positions import control

SHIFT = 188
WIDTHS = (1, 2, 3, 4, 6, 8)


def choices(tile, gate, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    if (
        bk not in (64, 128)
        or k % bk
        or f & (32 | (2047 << 36) | (1 << 54) | (7 << 59))
        or u
        & (
            (3 << 9)
            | (511 << 17)
            | (1 << 31)
            | (31 << 49)
            | (63 << 64)
            | (7 << 84)
            | (31 << 93)
            | (15 << 98)
            | (7 << 102)
            | (127 << 117)
        )
        or (f >> 55 & 3 == 3 and f >> 57 & 3 and u % 8 == 1)
    ):
        return
    # Lagged panels bypass the default issue sequence.
    tag = u & ~((3 << 3) | (3 << 7) | (7 << 11))
    rows, cols = gm // 16, (gn // 16) * (2 if gate else 1)
    calls = rows * cols * (bk // 16)
    used = set()
    for i, width in enumerate(WIDTHS):
        if calls % width or calls // width not in range(2, 33):
            continue
        for style in range(6):
            for policy in range(3):
                # The final VALU count also allows for scale decoding.
                alu = (8 * width, 4 * width, 8 * width + (width + rows - 1) // rows)[
                    policy
                ]
                step = (width, style, alu)
                if step in used:
                    continue
                used.add(step)
                code = i + 1 + 6 * (style + 6 * policy)
                yield bm, bn, bk, gm, gn, f, tag | (code << SHIFT)


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in choices(g, True, h):
            yield a, d, False, post
        for b in choices(d, False, i):
            yield g, b, False, post


def validate():
    for total_a in (1, 2, 3, 4, 6, 8):
        for total_b in (1, 2, 3, 4):
            for groups in (4, 8):
                calls = total_a * total_b * groups
                reads = (total_a + total_b) * groups
                for width in WIDTHS:
                    if calls % width:
                        continue
                    sets = calls // width
                    for lead in (0, 1, 2):
                        counts = [(min(lead, sets) * reads) // sets]
                        counts.extend(
                            ((s + 1) * reads) // sets - (s * reads) // sets
                            for s in range(lead, sets)
                        )
                        assert sum(counts) == reads and min(counts) >= 0


if __name__ == "__main__":
    validate()
