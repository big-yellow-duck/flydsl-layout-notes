"""Hoist decisions about row coverage out of the K loop."""

from common import SHAPES
from panels import valid
from positions import control

SHIFT = 196


def validate():
    # In the uniform cases, height changes from GM to 16 or 32. Each
    # produced row still has a unique owner and all LDS reads are in range.
    for gm in (16, 32, 48, 64, 96):
        for waves in (1, 2, 3, 4):
            bm = gm * waves
            for rows in range(1, bm + 1):
                size = 16 if rows <= waves * 16 else 32 if rows <= waves * 32 else gm
                assert waves * size <= bm and waves * size >= rows
                seen = []
                for w in range(waves):
                    first = w * size
                    seen.extend(range(first, min(first + size, rows)))
                    assert first + size <= bm
                assert seen == list(range(rows))


def choices(tile, gate, n, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    if (
        bk not in (64, 128)
        or k % bk
        or f & (8 | 32 | (2047 << 36) | (1 << 54) | (3 << 55) | (7 << 59))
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
    ):
        return
    flags = f & ~(3 << 57)
    tag = u & ~((3 << 29) | (3 << 124))
    if tag & (3 << 3):
        tag &= ~((3 << 3) | (3 << 7) | (7 << 11))
    dims = [(bm, gm)]
    if gm == 16 and bm % 32 == 0:
        dims.append((bm, 32))
    if gm >= 32:
        dims.extend([(96, 48), (128, 64), (192, 64)])
    for rows, wave in dict.fromkeys(dims):
        if rows == wave:
            continue
        mask = flags
        for flex in range(4):
            if flex and wave == 16 or flex == 2 and wave == 32:
                continue
            kinds = [1]
            if wave > 16:
                if flex:
                    kinds.append(3)
                    if wave >= 48:
                        kinds.append(2)
                if flex == 3:
                    # The short paths use exactly the same start row
                    # that the output epilogue computes for this wave.
                    kinds.append(5 if wave == 32 else 6)
            for mode in kinds:
                for data in dict.fromkeys((tag, tag & ~((3 << 7) | (7 << 11)))):
                    out = (
                        rows,
                        bn,
                        bk,
                        wave,
                        gn,
                        mask | flex << 57,
                        data | mode << SHIFT,
                    )
                    if valid(gate, n, k, out):
                        yield out


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in choices(g, True, i, h):
            yield a, d, False, post
        for b in choices(d, False, h, i):
            yield g, b, False, post


if __name__ == "__main__":
    validate()
