"""Shape-selected expert weight panels for the complete NVFP4 MoE."""

from math import gcd

import torch


def tag(rows, k):
    """K counts logical weights. Two E2M1 nibbles share a byte."""
    if (rows, k) == (1, 0):
        return 0
    assert rows in (8, 16, 32, 64, 128, 256)
    assert k in (32, 64, 128, 256, 512)
    return rows.bit_length() - 3 + ((k.bit_length() - 6) << 4)


def transform(w, panel, *, inverse=False, out=None):
    """Reorder without changing size. No arithmetic or activation dependence."""
    rows, k = panel
    if not tag(rows, k):
        assert out is None
        return w
    assert w.dtype == torch.uint8 and w.is_contiguous()
    e, n, width = w.shape
    q = k // 2
    assert n % rows == 0 and width % q == 0
    if out is None:
        out = torch.empty_like(w)
    assert out.is_contiguous() and w.shape == out.shape and w.dtype == out.dtype
    logical = e, n // rows, rows, width // q, q
    physical = e, n // rows, width // q, rows, q
    a, b = (physical, logical) if inverse else (logical, physical)
    out.view(b).copy_(w.view(a).transpose(2, 3))
    return out


def panel_limit(table, model, h, down):
    """One height must divide every window chosen for every M."""
    if not down:
        return h
    return gcd(
        *(
            h // ((d[5] >> 21 & 63 or 1) if len(d) == 7 else 1)
            for (name, _), (_, (_, d, _, _)) in table.items()
            if name == model
        )
    )


def mark(tile, panel):
    """Specialize an experimental kernel while preserving the rest of the plan."""
    key = tag(*panel)
    if not key:
        return tile
    if len(tile) == 7:
        u = tile[6]
        # Preserve the fused completion fields beginning at bit 144.
        # A split descriptor needs a separate layout for its short kernel.
        assert not (u >> 260 or u >> 126 & ((1 << 18) - 1))
        assert not (u >> 64 & 63 or u >> 17 & 511 or u >> 106 & 1)
        return *tile[:6], u | (key << 128)
    assert len(tile) == 4
    m, a, b, c = tile
    if m >= 16:
        assert 100 <= a < (1 << 44)
        return m, a + (key << 44), b, c
    assert abs(c) < 1 << 40
    return m, a, b, c + (1 if c >= 0 else -1) * (key << 40)


def prepare(plan, left=(1, 0), right=(1, 0)):
    gate, down, direct, finish = plan
    return mark(gate, left), mark(down, right), direct, finish
