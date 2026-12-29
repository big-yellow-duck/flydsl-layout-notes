"""Encode K16 positions as constant LDS offsets and share the base addresses."""

from itertools import product

import numpy as np
from commit_shapes import (
    EARLY,
    GRID,
    MASKED,
    PACK_OUT,
    REUSE,
    SCALE_LANES,
    SHIFT,
    STATIC,
    VECTORS,
    XOR,
)
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import anchors
from lds_planes import LEFT, RIGHT
from ordered_reads import SHIFT as ORDER
from tune import incompatible


def layouts(bk):
    full = (bk // 16).bit_length()
    return (0, 1, 2, full, 6, 4 + full, 8 + full)


def validate():
    # Independently write a logical array and read it using just the
    # lane address and the immediate part of each instruction.
    checked = 0
    for rows, bk in product((48, 64, 80, 96, 128, 144, 192, 256), (64, 128)):
        row, col = np.indices((rows, bk // 8))
        for rule in layouts(bk)[1:]:
            small = min(bk // 16, 1 << ((rule - 1) % 4))
            bits = (rule - 1) // 4
            group = (col // 2) % small
            raw = 8 * (row % 16) + 128 * (col % 2) + 256 * group
            raw += 256 * small * (row // 16) + 16 * rows * small * (col // (2 * small))
            mask = (1 << bits) - 1
            store = raw ^ (((raw >> 8) & mask) << (7 - bits))
            assert np.array_equal(np.sort(store.ravel()), np.arange(0, rows * bk, 8))
            for dual in (False, True):
                ptrs = max(1 + int(dual), 1 << bits)
                if small % ptrs:
                    continue
                slot = col // 2 % ptrs
                lane = row % 16 + 16 * (col % 2)
                base = slot * 256 + (lane * 8 ^ (slot & mask) << (7 - bits))
                offset = (group - slot) * 256 + 16 * small * (
                    row // 16 * 16 + rows * (col // (2 * small))
                )
                if dual:
                    assert np.all(offset % 512 == 0)
                assert offset.min() >= 0 and offset.max() < 65536
                assert np.array_equal(base + offset, store)
                checked += store.size
    return checked


def shapes(mean):
    if mean < 100:
        yield 64, 16, 128
        yield 80, 16, 128
        yield 64, 32, 64
        yield 96, 32, 64
        yield 96, 48, 128
    else:
        yield 128, 64, 128
        yield 144, 48, 128
        yield 192, 48, 128
        yield 192, 64, 128
        yield 128, 32, 64
        yield 192, 64, 64
    yield 128, 64, 64


def variants(gate, k, mean):
    bn, gn = (64, 16) if gate else (128, 32)
    flags = XOR | EARLY | MASKED | STATIC | PACK_OUT | SCALE_LANES | REUSE
    if gate:
        flags |= (3 << 47) | GRID | SHIFT
    for bm, gm, bk in shapes(mean):
        if k % bk:
            continue
        for policy in (65, 66, 73, 74) if gm <= 32 else (65, 66, 69, 70, 77, 78):
            for rule in layouts(bk):
                # Paired reads encode their offsets in 512-byte units.
                if rule == 1 and policy % 2 == 0:
                    continue
                u = (
                    1
                    | VECTORS
                    | (6 << 70)
                    | (policy << ORDER)
                    | (rule << LEFT)
                    | (rule << RIGHT)
                )
                tile = bm, bn, bk, gm, gn, flags, u
                if gate:
                    yield commit(tile, 5, True)
                else:
                    yield collect(
                        tile, 12 if mean > 100 else 8, 128 if mean > 100 else 0
                    )


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if (model, m) not in anchors() or m * top < 56 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for tile in variants(gate, h if gate else i, m * top / e):
            plan = (tile, d, False, finish) if gate else (g, tile, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
