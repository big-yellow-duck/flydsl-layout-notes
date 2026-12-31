"""APU control derived from lab1201/hc_down/local_tail.py.

Call the same per-CTA local-K routine over the 8256-pitch weight. One
region of the grid is assigned only columns 256–271. Restrict the
private comparison to exact row tiles, with each workgroup writing
all of its columns, including the 12 physical padding columns.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from lab1201.rdna_linear.local_k import _local_k_at
from rdna_linear.execute import projection_shape


@dataclass(frozen=True)
class Config:
    group_tile_m: int = 32
    group_tile_n: int = 64
    stage_k: int = 512
    waves_k: int = 8
    shift: int = 1
    first: int = 1
    cache: int = 0


@flyc.kernel
def _hc_down_strip(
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
    if fx.const_expr(FIRST):
        at_tail = offset < rows
        strip = offset + 16 * rows
        body = offset - rows
    else:
        at_tail = offset >= nt * rows
        strip = offset + (16 - nt) * rows
        body = offset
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
    stream: fx.Stream,
):
    _hc_down_strip(a, b, c, M, BM, BN, BK, WK, SHIFT, FIRST, B).launch(
        grid=(M // BM * (256 // BN + 1), 1, 1), block=(32 * WK, 1, 1), stream=stream
    )


def parameters(m, c):
    bm, bn, bk, w = c.group_tile_m, c.group_tile_n, c.stage_k, c.waves_k
    if not (
        m in (256, 512, 1024)
        and bm in (16, 32, 64)
        and bn in (32, 64, 128)
        and bk in (128, 256, 512, 1024)
        and w in (2, 4, 8, 16)
        and bk % (16 * w) == 0
        and bm * bn * w <= 16384
        and (bm + bn) * bk <= 8192 * w
        and c.shift in range(8)
        and c.first in (0, 1)
        and c.cache in range(7)
    ):
        raise ValueError("Invalid private HC strip geometry")
    return m, bm, bn, bk, w, c.shift, c.first, c.cache


def compile_kernel(tensors, params, stream):
    args = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    return flyc.compile(_launch, *args, *params, stream, compile_only=True)


_PLANS = {}


def matmul(a, b, cfg):
    m, n, k = projection_shape(a, b)
    if (n, k, b.stride(0)) != (272, 8192, 8256) or any(
        t.requires_grad and torch.is_grad_enabled() for t in (a, b)
    ):
        raise ValueError("Expected a padded BF16 HC-down weight")
    key = a.device, m, cfg
    with torch.cuda.device(a.device):
        y = a.new_empty((m, 272))
        stream = fx.Stream(torch.cuda.current_stream())
        if key not in _PLANS:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm HC-down kernels before graph capture")
            params = parameters(m, cfg)
            _PLANS[key] = compile_kernel((a, b, y), params, stream), params
        op, params = _PLANS[key]
        op(a, b, y, *params, stream)
    return y
