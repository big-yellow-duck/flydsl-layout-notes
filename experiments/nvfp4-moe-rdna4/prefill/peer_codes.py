"""Reuse exact FP8 words in lanes consuming different output columns."""

from common import SHAPES
from lane_tiles import direct
from locked_layout import RULES
from repack import mark


def assign(gate, vec, sub, coop, inner, scan, flags, xor, packed):
    assert scan != 3 or not ((flags >> 18) & 1)
    assert inner <= sub
    raw = direct(gate, vec, sub, coop, min(4, inner), scan, flags)
    if packed:
        a, b, c, d = raw
        token = abs(d) - 1
        tile = mark(
            (a, b, c, (-1 if gate else 1) * (1 + (token & ((1 << 40) - 1)))), packed
        )
        raw = *tile[:3], tile[3] + (-1 if gate else 1) * (token >> 48 << 48)
    x = abs(raw[3]) + (int(inner > 4) << 55) + (int(xor) << 54)
    return *raw[:3], -x if gate else x


def tiles(model, gate, packed):
    h, i, _, top = SHAPES[model]
    n, k = (i, h) if gate else (h, i)
    panel = RULES[model][0 if gate else 1] if packed else None
    for sub, coop in (
        ((16, 2), (8, 4), (8, 2), (4, 8), (32, 1))
        if gate
        else ((16, 2), (8, 4), (8, 2), (4, 8), (4, 4), (4, 2))
    ):
        for vec in (1, 2):
            if k % (16 * vec) or n % coop:
                continue
            groups = k // (16 * vec)
            steps = (groups + sub - 1) // sub
            inner = min(sub, panel[1] // (vec * 16)) if packed else sub
            for mode in (1, 2) if coop == 1 else (1, 2, 3, 4):
                if mode == 2 and steps <= 2 or mode == 4 and steps % coop:
                    continue
                if mode >= 3 and steps < 2:
                    continue
                for policy in (1, 3073):
                    flags = policy | (32 if not gate and top == 10 else 0)
                    for extra in (0, 256, 64, 2 if gate else 64 | 512):
                        yield assign(
                            gate,
                            vec,
                            sub,
                            coop,
                            inner,
                            min(mode, 3),
                            flags | extra,
                            mode == 4,
                            panel,
                        )


def validate():
    for model, (h, i, e, top) in SHAPES.items():
        for gate, k in ((True, h), (False, i)):
            for packed in (True, False):
                for _, vec, sub, d in tiles(model, gate, packed):
                    policy = abs(d) - 1
                    mode = (policy >> 52) & 3
                    coop = 1 << ((policy >> 48) & 3)
                    inner = sub if policy >> 55 & 1 else 1 << ((policy >> 50) & 3)
                    xor = policy >> 54 & 1
                    assert 0 < inner <= sub and 0 < sub * coop <= 32
                    if mode != 3:
                        continue
                    groups = k // (16 * vec)
                    steps = (groups + sub - 1) // sub
                    for peer in range(coop):
                        sequence = [
                            j // coop * coop + (peer ^ (j % coop) if xor else j % coop)
                            for j in range(steps)
                        ]
                        assert sorted(sequence) == list(range(steps))
                        lane = peer * inner
                        for j, src in enumerate(sequence):
                            remote = (
                                lane ^ (j % coop * inner)
                                if xor
                                else lane + (j % coop - peer) * inner
                            )
                            assert remote // inner == src % coop


def anchor(table, model, m):
    base = table[model, m][1]
    if not base[2] or base[0][3] >= 0 or base[1][0] != 0:
        return table[model, 4][1]
    return base


def single(table, model, m, packed):
    g, d, _, _ = anchor(table, model, m)
    if packed:
        from repack import prepare

        g, d, _, _ = prepare((g, d, True, 0), *RULES[model])
    for a in tiles(model, True, packed):
        yield a, d, True, 0
    for b in tiles(model, False, packed):
        yield g, b, True, 0


def options(table, model, m):
    yield from single(table, model, m, False)
    yield from single(table, model, m, True)
