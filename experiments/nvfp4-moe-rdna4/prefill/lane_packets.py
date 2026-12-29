"""Arrange four K8 packets for a single wave lane in a 16-byte read."""

from functools import cache

import torch
from commit_shapes import (
    EARLY,
    GRID,
    MASKED,
    PACK_OUT,
    SCALE_LANES,
    SHIFT,
    STATIC,
    VECTORS,
    XOR,
)
from common import SHAPES
from late_rows import anchors
from panels import valid
from positions import control
from tune import incompatible

PRIVATE_PAIR = 2 << 9
LOCAL = 1 << 61
SHORT = 128
CODE = 6 << 70


def transform(w, rows, *, scales=False, inverse=False, out=None):
    """Keep the original nibbles, signs, scale bytes and expert strides."""
    assert w.dtype == torch.uint8 and w.is_contiguous()
    e, n, k = w.shape
    if scales:
        logical = (e, n // rows, rows, k // 4, 4)
        axes = (0, 1, 3, 2, 4)
    else:
        logical = (e, n // rows, rows, k // 32, 4, 2, 4)
        axes = (0, 1, 3, 5, 2, 4, 6)
    if out is None:
        out = torch.empty_like(w)
    assert out.shape == w.shape and out.is_contiguous() and out.dtype == w.dtype
    physical = tuple(logical[j] for j in axes)
    if inverse:
        logical, physical = physical, logical
        axes = tuple(axes.index(j) for j in range(len(axes)))
    out.view(physical).copy_(w.view(logical).permute(*axes))
    return out


def validate():
    # Every lane gets one 4-byte word from each of four consecutive K16s.
    for p in (16, 64):
        w = (torch.arange(3 * 128 * 96) * 7).byte().reshape(3, 128, 96)
        packed = transform(w, p)
        assert torch.equal(transform(packed, p, inverse=True), w)
        raw = w.view(3, 128, 3, 4, 2, 4)
        data = packed.view(3, 128 // p, 3, 2, p, 4, 4)
        for n in range(128):
            for half in range(2):
                assert torch.equal(
                    data[:, n // p, :, half, n % p], raw[:, n, :, :, half]
                )
        s = w[:, :, :12].contiguous()
        assert torch.equal(
            transform(transform(s, p, scales=True), p, scales=True, inverse=True), s
        )


def description(tile):
    return tile[6] >> 128 & 255 if len(tile) == 7 else 0


def plan_for(table, model, m):
    plan = table[model, m][1]
    return anchors().get((model, m), control(plan) or plan)


@cache
def designs(gate, k, n, tile):
    bm0, bn, _, gm0, gn, f, u = tile
    if bn != (64 if gate else 128) or gn != (16 if gate else 32):
        return ()
    layouts = (
        (32, 16),
        (48, 16),
        (32, 32),
        (64, 32),
        (64, 64),
        (128, 64),
        (96, 48),
        (bm0, gm0),
    )
    flags = XOR | STATIC | MASKED | SCALE_LANES | PACK_OUT | EARLY
    if gate:
        flags |= (3 << 47) | GRID | SHIFT
    else:
        flags |= f & (1023 << 17)
    panels = (130, 194, 132, 196)
    keep = u & ((15 << 144) | (1 << 27))
    options = {}
    for bm, gm in dict.fromkeys(layouts):
        for bk in (64, 128):
            if k % bk or gm > 64 or gm == 64 and bk == 128:
                continue
            for direct in (0, 1, 2):
                if direct and (bm != gm or gm > 32):
                    continue
                extra = 0 if not direct else LOCAL | (SHORT if direct == 1 else 0)
                stage = flags | extra
                for transfers in (0, 6):
                    if transfers and (bk == 128 or direct):
                        continue
                    code = 1 | VECTORS | CODE | PRIVATE_PAIR | keep | transfers << 11
                    trial = (bm, bn, bk, gm, gn, stage, code)
                    if not valid(gate, n, k, trial):
                        continue
                    options[trial] = None
                    for panel in panels:
                        if (
                            n % (4 << (panel & 15))
                            or panel in (132, 196)
                            and (direct or transfers)
                        ):
                            continue
                        new = (*trial[:6], code | panel << 128)
                        options[new] = None
    return tuple(options)


def options(table, model, m):
    base = plan_for(table, model, m)
    g, d, direct, post = base
    if direct or len(g) != 7 or len(d) != 7:
        return
    if any(
        u & ((511 << 17) | (1 << 31) | (63 << 64) | (3 << 47)) for u in (g[6], d[6])
    ):
        return
    h, i, e, top = SHAPES[model]
    yield base
    for gate, tile, n, k in ((True, g, i, h), (False, d, h, i)):
        for candidate in designs(gate, k, n, tile):
            avg = m * top / e
            if avg > 192 and candidate[0] < 64 or avg < 48 and candidate[0] > 64:
                continue
            plan = (candidate, d, False, post) if gate else (g, candidate, False, post)
            if not incompatible(SHAPES[model], plan):
                yield plan
