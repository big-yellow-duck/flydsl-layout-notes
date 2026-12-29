"""Lay out E4M3 scales independently from compressed E2M1 weights."""

from itertools import product

from common import SHAPES
from pack_grid import PLAIN
from repack import panel_limit, prepare


def code(panel):
    p, q = panel
    if panel == PLAIN:
        return 0
    assert p in (8, 16, 32, 64, 128, 256) and q in (4, 8, 16)
    return (p.bit_length() - 3) + ((q.bit_length() - 3) << 4)


def transform(tensor, panel, *, inverse=False, out=None):
    if panel == PLAIN:
        assert out is None
        return tensor
    p, q = panel
    code(panel)
    e, n, k = tensor.size()
    assert n % p == k % q == 0 and tensor.element_size() == 1 and tensor.is_contiguous()
    if out is None:
        out = tensor.new_empty(tensor.shape)
    logical = e, n // p, p, k // q, q
    physical = e, n // p, k // q, p, q
    a, b = (physical, logical) if inverse else (logical, physical)
    out.view(b).copy_(tensor.view(a).transpose(2, 3))
    return out


def mark(tile, panel, k):
    key = code(panel)
    if not key:
        return tile
    if len(tile) == 7:
        bm, bn, bk, gm, gn, f, u = tile
        assert not (
            u >> 136 or u >> 64 & 63 or u >> 84 & 7 or u >> 107 & 1 or u >> 62 & 1
        )
        assert not f & (2 | 32 | 64)
        if u >> 28 & 1 and ((u & 7) * bk // 16 > panel[1] or (k // bk) % (u & 7)):
            # A vector of cached scales may not cross a physical panel.
            u &= ~(1 << 28)
        return bm, bn, bk, gm, gn, f, u | (key << 136)
    m, a, b, c = tile
    if m >= 16:
        assert 100 <= a < 1 << 52
        return m, a + (key << 52), b, c
    assert abs(c) < 1 << 48 and (m <= 1 or a <= panel[1])
    return m, a, b, c + (1 if c >= 0 else -1) * (key << 48)


def change(plan, model, weights, scales):
    gate, down, direct, post = prepare(plan, *weights)
    h, i, _, _ = SHAPES[model]
    return mark(gate, scales[0], h), mark(down, scales[1], i), direct, post


def proposals(
    table, model, panels, weights=(PLAIN, PLAIN), sides=("gate", "down", "both")
):
    h, i, _, _ = SHAPES[model]
    window = panel_limit(table, model, h, True)
    yield "row", (PLAIN, PLAIN), (PLAIN, PLAIN)
    if weights != (PLAIN, PLAIN):
        yield "w", weights, (PLAIN, PLAIN)
    for panel, side in product(panels, sides):
        p, q = panel
        code(panel)
        if (side != "gate" and (i % (q * 16) or window % p)) or (
            side != "down" and (h % (q * 16) or i % p)
        ):
            continue
        left = panel if side != "down" else PLAIN
        right = panel if side != "gate" else PLAIN
        yield f"{side}-{p}x{q}", weights, (left, right)
