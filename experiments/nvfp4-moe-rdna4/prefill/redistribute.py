"""Balance 16-row WMMA fragments across the waves of an incomplete tile."""

from common import SHAPES
from panels import valid
from positions import control

SHIFT = 157


def mapping(rows, bm, gm, kind):
    waves = bm // gm
    bands = (rows + 15) // 16
    for wave in range(waves):
        if kind == 0:
            first = wave * gm
            size = gm
        elif kind == 2:
            size = ((bands + waves - 1) // waves) * 16
            first = wave * size
        else:
            group = waves - 1 - wave if kind == 3 else wave
            each, extra = divmod(bands, waves)
            first = (each * group + min(group, extra)) * 16
            size = 16 * (each + (group < extra))
        yield first, min(rows, first + size)


def validate():
    for gm in (32, 48, 64):
        for waves in range(1, 6):
            bm = gm * waves
            for rows in range(1, bm + 1):
                for kind in range(4):
                    completed = []
                    issued = 0
                    for a, b in mapping(rows, bm, gm, kind):
                        if a >= b:
                            continue
                        groups = (b - a + 15) // 16
                        assert 1 <= groups <= gm // 16
                        assert a % 16 == 0 and a + groups * 16 <= bm
                        completed.extend(range(a, b))
                        issued += groups
                    assert sorted(completed) == list(range(rows))
                    assert issued == (rows + 15) // 16


def choices(tile, gate, h, i):
    if len(tile) != 7:
        return
    n, k = (i, h) if gate else (h, i)
    bm, bn, bk, gm, gn, f, u = tile
    if (
        f & (1 | 8 | 32 | 64 | (2047 << 36) | (3 << 55) | (7 << 59) | (1 << 54))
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
            | (15 << 105)
            | (127 << 117)
        )
        or k % bk
    ):
        return
    # Multiple partials in one call need the standard K16 fragment layout.
    if gm not in (32, 48, 64, 96) or bm % gm or bk < 64:
        return
    f &= ~(3 << 57)
    u &= ~((3 << 124) | (15 << 3))
    dims = [(bm, gm)]
    if gm == 96:
        dims = [(bm, 48), (bm, 32)]
    elif bm == 64:
        dims.append((96, 48))
        dims.append((96, 32))
    elif bm == 128:
        dims.append((144, 48))
    elif bm in (144, 192) and gm == 48:
        dims.append((192, 64))
    for height, chunk in dict.fromkeys(dims):
        if chunk != gm and (u & (1 << 62) or u & (7 << 54)):
            continue
        for kind in range(4):
            if height == chunk and kind or (height, chunk) != (bm, gm) and kind >= 2:
                continue
            for method in range(4 if chunk > 32 else 3):
                if chunk == 32 and kind == 0 and method == 1:
                    continue
                special = 1 + 4 * kind + method
                p = height, bn, bk, chunk, gn, f, u | special << SHIFT
                if valid(gate, n, k, p):
                    yield p


def options(table, model, m):
    base = table[model, m][1]
    g, d, _, finish = control(base) or base
    h, i = SHAPES[model][:2]
    for a in choices(g, True, h, i):
        yield a, d, False, finish
    for b in choices(d, False, h, i):
        yield g, b, False, finish


if __name__ == "__main__":
    validate()
