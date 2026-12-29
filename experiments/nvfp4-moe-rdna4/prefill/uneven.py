"""Issue a 12-wave workgroup for up to four or five 16-row fragments."""

from common import SHAPES
from positions import control

SHIFT = 165
BANDS = 157


def mapping(rows, bm, groups, policy):
    for wave in range(groups):
        if policy in (0, 2):
            double = bm // 16 - groups
            if not policy:
                first = wave + max(wave - (groups - double), 0)
                size = 1 + (wave >= groups - double)
            else:
                first = wave + min(wave, double)
                size = 1 + (wave < double)
        else:
            group = wave if policy == 1 else groups - wave - 1
            each, extra = divmod((rows + 15) // 16, groups)
            first = each * group + min(group, extra)
            size = each + (group < extra)
        yield first * 16, min(rows, (first + size) * 16)


def validate():
    for n in (2, 3, 4):
        for bm in range((n + 1) * 16, n * 32, 16):
            for rows in range(1, bm + 1):
                for policy in range(4):
                    written = []
                    issued = 0
                    for start, end in mapping(rows, bm, n, policy):
                        if start >= end:
                            continue
                        slots = (end - start + 15) // 16
                        assert slots in (1, 2)
                        assert start + 16 * slots <= bm
                        issued += slots
                        written.extend(range(start, end))
                    assert sorted(written) == list(range(rows))
                    assert issued == (rows + 15) // 16


def shapes(mean):
    if mean <= 40:
        yield 48, 2
    if 16 <= mean <= 64:
        yield 64, 3
    if 30 <= mean <= 64:
        yield 80, 3
        yield 80, 4
    if mean >= 56:
        yield 96, 4
        yield 112, 4


def choices(tile, gate, h, i, mean):
    if len(tile) != 7 or not 10 <= mean <= 80:
        return
    _, bn, bk, _, gn, f, u = tile
    n, k = (i, h) if gate else (h, i)
    if (
        k % bk
        or bk not in (64, 128)
        or n % bn
        or gn > (16 if gate else 32)
        or f & (1 | 8 | 16 | 32 | 64 | (2047 << 36) | (1 << 54) | (1 << 61))
        or u
        & (
            (3 << 3)
            | (3 << 9)
            | (511 << 17)
            | (1 << 31)
            | (31 << 49)
            | (15 << 54)
            | (63 << 64)
            | (7 << 73)
            | (7 << 84)
            | (31 << 93)
            | (15 << 98)
            | (15 << 105)
            | (127 << 117)
        )
    ):
        return
    f &= ~((3 << 55) | (3 << 57))
    u &= ~((3 << 124) | (15 << 58))
    columns = bn * (2 if gate else 1)
    for height, waves in shapes(mean):
        if waves * (bn // gn) > 16:
            continue
        bank = (columns + 1) * (k // 16) if u & (1 << 62) else 0
        if (height + columns + 24) * (bk + 8) + bank > 65536:
            continue
        for kind in range(4):
            for method in (0, 1, 3) if kind < 2 else (0, 3):
                special = 1 + 4 * kind + method
                code = u | (special << BANDS) | (waves << SHIFT)
                yield height, bn, bk, 32, gn, f, code
                if not kind and method == 0:
                    for variant in (1, 4, 5):
                        yield height, bn, bk, 32, gn, f, code | (variant << 58)


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, finish = control(base) or base
    h, i, experts, slots = SHAPES[model]
    if direct:
        return
    mean = m * slots / experts
    for a in choices(g, True, h, i, mean):
        yield a, d, False, finish
    for b in choices(d, False, h, i, mean):
        yield g, b, False, finish


if __name__ == "__main__":
    validate()
