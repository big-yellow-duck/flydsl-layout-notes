"""Choose workgroup order after the last producer takes on the row reduction."""

import argparse
from pathlib import Path

import numpy as np
from common import SHAPES, load
from late_rows import anchors
from phase import encode as phase
from tune import incompatible
from visit import columns, encode, patterns

SHIFT = 144


class Index(np.ndarray):
    """Run the kernel's integer expression on a whole grid at once."""

    def select(self, yes, no):
        return np.where(self, yes, no).view(Index)


def verify(source):
    order = load(source)._sweep_order
    total = 0
    for n in (1, 3, 15, 16, 17, 40, 69, 127, 128, 160, 611, 1024, 1045):
        for width in (1, 2, 4, 5, 8, 9, 11, 16, 18, 20, 22):
            y, x = np.indices((width, n), dtype=np.int32).view(Index)
            for policy in range(32):
                a, b = order(x, y, n, width, policy)
                assert a.min() >= 0 and a.max() < n and b.min() >= 0 and b.max() < width
                assert np.all(
                    np.bincount((b * n + a).ravel(), minlength=n * width) == 1
                )
                total += 1
    return total


def plain(tile, k, width):
    assert not (tile[6] >> 28) & 1
    for code in patterns(width):
        yield encode(tile, code)
    # Rotate complete panels only. No cached vector spans the wrap.
    if k % tile[2] == 0:
        for step in (1, 2, 3, 4, 8, 10, 11, 12, 16, 21, 22, 424, 552, 676):
            yield *tile[:6], (tile[6] & ~phase(1023)) | phase(step)


def sweep(tile, k):
    bm, bn, bk, gm, gn, f, u = tile
    mode = (u >> SHIFT) & 15
    assert 5 <= mode <= 12 and f >> 21 & 63 == 0
    code = (u & ~(15 << SHIFT)) | ((mode + 4 if mode <= 8 else mode) << SHIFT)
    base = bm, bn, bk, gm, gn, f, code
    for index in range(32):
        yield encode(base, index)
    if k % bk == 0 and not u & (1 << 28):
        # Grouping makes nearby columns issue together. Try a different
        # starting K panel to avoid keeping the same addresses in phase.
        for index in (0, 1, 3, 16, 29):
            for step in (4, 21, 424):
                v = encode(base, index)
                yield *v[:6], (v[6] & ~phase(1023)) | phase(step)


def options(table, model, m):
    base = anchors().get((model, m))
    if base is None:
        return
    g, d, direct, post = base
    assert not direct
    shape = SHAPES[model]
    h, i, _, _ = shape
    yield base
    for a in plain(g, h, columns(g, shape, True)):
        if not incompatible(shape, (a, d, False, post)):
            yield a, d, False, post
    mode = d[6] >> SHIFT & 15
    if mode <= 8:
        for b in plain(d, i, columns(d, shape, False)):
            if not incompatible(shape, (g, b, False, post)):
                yield g, b, False, post
    if mode:
        for b in sweep(d, i):
            if not incompatible(shape, (g, b, False, post)):
                yield g, b, False, post


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(verify(parser.parse_args().source), "descriptor grids checked")
