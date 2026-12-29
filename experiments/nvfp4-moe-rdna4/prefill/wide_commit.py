"""Raise channel reuse after fusion, including 96-register accumulator tiles."""

from commit_shapes import (
    BANK,
    EARLY,
    GRID,
    MASKED,
    PACK_OUT,
    REUSE,
    SCALE_LANES,
    SHIFT,
    STATIC,
    STORE,
    TIE,
    TRIM,
    VECTORS,
    WHOLE,
    XOR,
)
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import anchors, threads
from panels import valid
from tune import incompatible


def shapes(gate, n, avg):
    # Widths count channels across both projections. A gate/up tile
    # covers half as many activation columns as a down tile.
    pair = 2 if gate else 1
    for width in (128, 192, 256):
        if n % (width // pair):
            continue
        for rows, lanes in ((32, 64), (48, 64), (64, 32), (48, 32), (32, 32), (16, 64)):
            if (
                width == 128
                and lanes == 32
                or width > 128
                and lanes == 32
                and rows < 48
            ):
                continue
            if avg >= 224 and rows == 16 or avg <= 80 and rows > 32:
                continue
            for groups in (2, 3, 4):
                bm = groups * rows
                if groups == 3 and (avg > 224 or rows == 16):
                    continue
                if bm > 192 or bm < 64 and avg >= 128:
                    continue
                if groups * (width // lanes) > 16:
                    continue
                for bk in (64, 128):
                    if bk == 128 and (bm + width > 384 or rows * lanes > 2048):
                        continue
                    yield bm, width // pair, bk, rows, lanes // pair


def choices(gate, n, k, avg):
    for shape in shapes(gate, n, avg):
        bm, bn, bk, _, _ = shape
        if k % bk:
            continue
        flags = XOR | TIE | EARLY | PACK_OUT | STATIC
        if gate:
            flags |= 3 << 47
            layouts = [
                (
                    flags | SCALE_LANES | GRID | SHIFT | TRIM,
                    VECTORS | WHOLE | 1 | 6 << 70,
                    5,
                ),
                (flags | MASKED | SCALE_LANES | REUSE, VECTORS | 1 | 2 << 70, 6),
                (flags | MASKED, VECTORS | 1 | 5 << 70, 4),
            ]
        else:
            flags |= MASKED
            layouts = [
                (flags | SCALE_LANES | REUSE, VECTORS | 1 | 6 << 70, 12),
                (flags | SCALE_LANES, VECTORS | 1 | BANK | STORE | 5 << 70, 11),
                (flags, VECTORS | 1 | 7 << 70, 8),
            ]
        for f, u, mode in layouts:
            tile = (*shape, f, u)
            if not valid(gate, n, k, tile):
                continue
            columns = bn * (2 if gate else 1)
            if (
                bk * (bm + columns) + int(bool(u & BANK)) * columns * (k // 16)
                > 62 * 1024
            ):
                continue
            nt = threads(tile)
            if gate:
                grain = (32, 16, 64)[(mode - 1) % 3]
                if nt % grain == 0:
                    yield commit(tile, mode, True)
            else:
                width = 1 << ((mode - 1) % 4)
                if nt % (bn // width):
                    continue
                span = bn if mode > 8 and bn in (128, 256) else 0
                yield collect(tile, mode, span)


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    h, i, e, t = SHAPES[model]
    avg = m * t / e
    if avg < 48:
        return
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for a in choices(True, i, h, avg):
        if not incompatible(SHAPES[model], (a, d, False, finish)):
            yield a, d, False, finish
    for b in choices(False, h, i, avg):
        if not incompatible(SHAPES[model], (g, b, False, finish)):
            yield g, b, False, finish
