"""Use a fixed expert ID for K addressing even when worklist order changes."""

from common import SHAPES
from phase import encode
from positions import control

MASK = encode(1023)


def draw(steps):
    # Most step counts have small prime factors. Include odd strides so
    # adjacent grid columns can reach every panel even in that case.
    seen = {(0, 0)}
    for stride in (8, 4, 2, 1, 3, 5, 7, 13):
        for other in (stride, 0, 8) if stride <= 8 else (stride, 0):
            a, b = stride % steps, other % steps
            if (a, b) not in seen:
                seen.add((a, b))
                yield 32 + 256 + a + 16 * b
    for a, b in ((0, 8), (0, 3), (8, 3), (8, 7), (4, 3), (4, 7)):
        pair = a % steps, b % steps
        if pair not in seen:
            seen.add(pair)
            yield 32 + 256 + pair[0] + 16 * pair[1]


def validate():
    for k in {v for shape in SHAPES.values() for v in shape[:2]}:
        for bk in (64, 128, 256):
            steps = k // bk
            for code in draw(steps):
                value = encode(code)
                actual = (value >> 39 & 31) + 32 * (value >> 112 & 31)
                assert code == actual
                dx, dy = (code - 32) % 16, ((code - 32) // 16) % 16
                for q, expert in ((0, 0), (1, 9), (37, 511)):
                    start = (q * dx + expert * dy) % steps
                    positions = []
                    for j in range(steps):
                        stage = start + j
                        positions.append(stage - steps if stage >= steps else stage)
                    assert sorted(positions) == list(range(steps))


def choices(tile, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, flags, u = tile
    steps = k // bk
    if (
        steps < 3
        or bk < 64
        or u & ((511 << 17) | (1 << 28) | (63 << 64) | (15 << 98))
        or flags >> 55 & 3 == 3
        and flags >> 57 & 3
        and u % 8 == 1
    ):
        return
    original = u & MASK
    if original:
        yield *tile[:6], u & ~MASK
    for code in draw(steps):
        mode = (u & ~MASK) | encode(code)
        if mode != u:
            yield *tile[:6], mode
        stride = (code - 32) % 16
        if original and stride in (4, 8) and (code - 32) // 16 % 16 == stride:
            for bit in (30, 33):
                if flags >> bit & 7 in (0, 5):
                    yield bm, bn, bk, gm, gn, flags ^ (5 << bit), mode


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, finish = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in choices(g, h):
            yield a, d, False, finish
        for b in choices(d, i):
            yield g, b, False, finish


if __name__ == "__main__":
    validate()
