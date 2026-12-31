"""Private CTA ordering experiment for exact 256+16 local-K projections."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from lab1151.rdna_linear.execute import execute, projection_shape
from lab1201.rdna_linear.local_k import _local_k_at

from .strip_package.strip_down import StripDownConfig, _parameters


@dataclass(frozen=True)
class VisitConfig(StripDownConfig):
    group_rows: int = 1
    order: int = 0


@flyc.kernel
def _hc_down_visit(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WK: fx.Constexpr,
    SHIFT: fx.Constexpr,
    FIRST: fx.Constexpr,
    B: fx.Constexpr,
    G: fx.Constexpr,
    ORDER: fx.Constexpr,
):
    @fx.struct
    class Main:
        partial: fx.Array[fx.Float32, BM * BN * WK, 16]

    @fx.struct
    class Last:
        partial: fx.Array[fx.Float32, BM * 16 * WK, 16]

    @fx.union
    class Work:
        main: Main
        last: Last

    scratch = fx.SharedAllocator().allocate(Work)
    offset = fx.block_idx.x
    rows = M // BM
    nt = 256 // BN
    # Only the visitation order changes. Pass the canonical column-major
    # tile ID expected by local_k_at so its cyclic K phase is unchanged.
    if fx.const_expr(ORDER == 0):
        # Reorder body tiles in groups of G adjacent rows. Keep a
        # contiguous separate tail, either at the front or at the end.
        if fx.const_expr(FIRST):
            at_tail = offset < rows
            strip = offset + 16 * rows
            index = offset - rows
        else:
            at_tail = offset >= nt * rows
            strip = offset + (16 - nt) * rows
            index = offset
        row = index // (G * nt) * G + index % G
        col = (index // G) % nt
        body = row + col * rows
    else:
        if fx.const_expr(ORDER == 1):
            # Interleave one group of tail work with the body.
            row = offset // (G * (nt + 1)) * G + offset % G
            col = (offset // G) % (nt + 1)
        else:
            # Adjacent rows start at successive N tiles.
            row = offset % rows
            col = (offset // rows + row) % (nt + 1)
        if fx.const_expr(FIRST):
            at_tail = col == 0
            body = row + (col - 1) * rows
        else:
            at_tail = col == nt
            body = row + col * rows
        strip = row + 16 * rows
    if at_tail:
        _local_k_at(
            a, b, c, BM, 16, BK, B, 1, WK, 1, 3, SHIFT, 8192 // BK, strip, scratch.last
        )
    else:
        _local_k_at(
            a, b, c, BM, BN, BK, B, 1, WK, 1, 3, SHIFT, 8192 // BK, body, scratch.main
        )


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WK: fx.Constexpr,
    SHIFT: fx.Constexpr,
    FIRST: fx.Constexpr,
    B: fx.Constexpr,
    G: fx.Constexpr,
    ORDER: fx.Constexpr,
    stream: fx.Stream,
):
    _hc_down_visit(a, b, c, M, BM, BN, BK, WK, SHIFT, FIRST, B, G, ORDER).launch(
        grid=(M // BM * (256 // BN + 1), 1, 1), block=(32 * WK, 1, 1), stream=stream
    )


def parameters(m, c: VisitConfig):
    base = _parameters(m, c)
    rows = m // c.group_tile_m
    if (
        c.group_rows not in (1, 2, 4, 8)
        or rows % c.group_rows
        or c.order not in (0, 1, 2)
        or (c.order == 2 and c.group_rows != 1)
    ):
        raise ValueError("Invalid strip ordering")
    return *base, c.group_rows, c.order


def matmul_visit(a, b, config: VisitConfig):
    m, n, k = projection_shape(a, b)
    if (n, k, b.stride(0)) != (272, 8192, 8256):
        raise ValueError("Expected a padded BF16 HC-down weight")
    constants = parameters(m, config)
    out = a.new_empty((m, n))
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        execute(
            _launch,
            (a, b, out),
            constants,
            stream,
            16,
            config.stage_k,
            config=config,
            specialize=2,
        )
    return out
