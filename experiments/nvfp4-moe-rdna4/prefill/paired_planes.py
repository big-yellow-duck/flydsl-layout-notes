"""Keep the sixteen lanes of each K32 half-wave in adjacent LDS vectors."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from common import SHAPES, load
from k_pairs import SHIFT, choices
from late_rows import anchors
from tune import incompatible

LANES = 252


def check(source):
    """Compare all writer addresses with the pointers passed to ds_load_b128."""
    kernel = load(source)
    size = 0
    for rows, width, weight, layout in product(
        (16, 32, 48, 64, 96, 128, 144, 192, 256), (64, 128), (False, True), range(1, 7)
    ):
        r, s = np.indices((rows, width // 16))
        # A packets 0,1 and 2,3 belong to opposite halves. W packets
        # 0,2 and 1,3 belong to opposite halves.
        if weight:
            addr = 256 * (s % 2) + 512 * (s // 2)
        else:
            addr = 512 * (s % 2) + 256 * (s // 2 % 2) + 1024 * (s // 4)
        addr += 16 * (r % 16) + 16 * width * (r // 16)
        bits, target, start = kernel._vector_swizzle(width, weight, layout)
        addr ^= ((addr >> start) & ((1 << bits) - 1)) << target
        assert np.array_equal(np.sort(addr.ravel()), np.arange(0, rows * width, 16))
        chunk, half = (s // 2, s % 2) if weight else (s // 4 * 2 + s % 2, s // 2 % 2)
        issue = kernel._lane_address(r % 16, half, chunk, width, layout, weight)
        assert np.array_equal(addr, issue + (r // 16) * width * 16)
        assert np.ptp(addr.reshape(-1, 16, width // 16) // 256, axis=1).max() == 0
        size += addr.size
    return size


def variants(tile, gate, k):
    first = next(choices(tile, gate, k), None)
    if first is None:
        return
    bm, bn, bk, gm, gn, flags, tag = first
    tag &= ~(255 << SHIFT)
    assert (flags >> 59) & 3 == 3 and flags & 2048 and flags & 4
    assert not tag >> 148
    for x, w in (
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (6, 6),
        (0, 2),
        (2, 0),
        (5, 2),
        (2, 5),
    ):
        code = tag | (x + 16 * w) << LANES
        # The first path uses FlyDSL copies for its reads too. The other
        # paths use fixed offsets inside the paired matrix schedules.
        policies = [0, 128, 138, 174]
        if x == w and x in (1, 2, 5):
            policies.extend((5, 54, 194, 234))
        for policy in policies:
            yield bm, bn, bk, gm, gn, flags, code | (policy << SHIFT)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    h, i = SHAPES[model][:2]
    assert not direct
    yield g, d, False, post
    for a in variants(g, True, h):
        if not incompatible(SHAPES[model], (a, d, False, post)):
            yield a, d, False, post
    for b in variants(d, False, i):
        if not incompatible(SHAPES[model], (g, b, False, post)):
            yield g, b, False, post


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(check(parser.parse_args().source), "16-byte vectors checked")
