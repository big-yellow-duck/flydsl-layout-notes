"""Shorten the native decode reduction and split the BF16 maximum into chains."""

from itertools import product

import numpy as np
from common import SHAPES
from tune import incompatible

SHIFT = 34


def validate():
    # XOR communication must leave every lane with exactly its own
    # subgroup's reduction, including non-leading lanes used by down.
    lane = np.arange(32)
    for width in (2, 4, 8, 16, 32):
        x = 1 << lane
        step = 1
        while step < width:
            peer = (lane & ~15) + ((lane % 16) ^ step) if step < 16 else lane ^ 16
            assert not np.any(x & x[peer])
            x |= x[peer]
            step *= 2
        assert np.all(x == ((1 << width) - 1) << (lane // width * width))
    rng = np.random.default_rng(115)
    for n, count in product((1, 2, 4, 8, 16), (1, 2, 4, 8)):
        bits = rng.integers(0, 65536, (n, 8, 2), dtype=np.uint16) & 32767
        peaks = bits.reshape(n, 8 // count, count, 2).max(axis=(0, 1))
        while len(peaks) > 1:
            pairs = len(peaks) // 2
            peaks = np.maximum(peaks[:pairs], peaks[pairs:])
        assert np.array_equal(peaks[0], bits.max(axis=(0, 1)))


def variants(tile, gate):
    rows, vector, lanes, mode = tile
    assert abs(mode) - 1 < 1 << SHIFT and (mode < 0) == gate
    original = abs(mode) - 1
    for groups in range(4):
        for exchange in (0, 1, 2, 3, 5, 6, 7):
            if gate and lanes < 32 and exchange >= 4:
                continue
            bits = original | (groups * 8 + exchange) << SHIFT
            for mask in (0, 256):
                candidate = 1 + (bits ^ mask)
                yield rows, vector, lanes, -candidate if gate else candidate


def options(table, model, m):
    g, d, direct, post = table[model, m][1]
    if not direct or m > 32 or g[3] >= 0 or d[0] or not d[3]:
        return
    yield g, d, True, post
    for a in variants(g, True):
        if not incompatible(SHAPES[model], (a, d, True, post)):
            yield a, d, True, post
    for b in variants(d, False):
        if not incompatible(SHAPES[model], (g, b, True, post)):
            yield g, b, True, post


if __name__ == "__main__":
    validate()
