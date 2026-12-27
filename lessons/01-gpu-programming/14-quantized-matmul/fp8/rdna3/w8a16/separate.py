"""Timing control. Decode and scale B into BF16, then run a library GEMM."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import Vector


def _perm(hi, lo, indices):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(indices))
    )


def _expand(word):
    # Per-byte addition cannot carry across bytes (127 + 8 < 256).
    # Select table entries 0..7 for the short exponent-zero cases.
    mag = word & 0x7F7F7F7F
    idx = mag + (word & 0x08080808)
    # Indices >= 13 yield FF, the identity after complementing the correction.
    # The least-significant byte in the second source is entry zero.
    hi_fix = _perm(0xFFFFFFFF, 0xF8F8F8C3, idx)
    lo_fix = _perm(0xEFDF8FBF, 0x0F5FEFFF, idx)
    # Rebase by 127 - 7. Four fraction/exponent bits live in the low byte.
    normal_hi = ((word >> 4) & 0x07070707) + 0x3C3C3C3C
    hi = normal_hi ^ (word & fx.Uint32(0x80808080)) ^ hi_fix ^ fx.Uint32(0xFFFFFFFF)
    lo = ((word << 4) & fx.Uint32(0xF0F0F0F0)) ^ lo_fix ^ fx.Uint32(0xFFFFFFFF)
    # 0x7f and 0xff carry a NaN. Force exponent 255 and retain the nonzero mantissa.
    invalid = (mag + 0x01010101) & fx.Uint32(0x80808080)
    hi = hi | (invalid - (invalid >> 5))
    return _perm(hi, lo, 0x05010400), _perm(hi, lo, 0x07030602)


@flyc.kernel
def _decode(
    b: fx.Tensor,
    scales: fx.Tensor,
    w: fx.Tensor,
    k: fx.Constexpr,
):
    b_buffer = fx.rocdl.make_buffer_tensor(b, max_size=False)
    w_buffer = fx.rocdl.make_buffer_tensor(w, max_size=False)
    b_rows = fx.flat_divide(b_buffer, (1, 16))
    s_buffer = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    w_rows = fx.flat_divide(w_buffer, (1, 8))
    tile = fx.block_idx.x * 128 + fx.thread_idx.x
    row = tile // (k // 16)
    chunk = tile % (k // 16)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    load_s = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    scale = fx.make_rmem_tensor(1, fx.Float32)
    fx.copy(load_s, s_buffer, scale)
    codes = fx.make_rmem_tensor(16, fx.Uint8)
    values = fx.make_rmem_tensor(8, fx.BFloat16)
    source = fx.slice(b_rows, (0, None, row, chunk))
    fx.copy(load, source, codes)
    words = codes.load().bitcast(fx.Uint32)
    for half in fx.range_constexpr(2):
        x0, x1 = _expand(words[2 * half])
        y0, y1 = _expand(words[2 * half + 1])
        values.store(
            Vector.from_elements([x0, x1, y0, y1], fx.Uint32).bitcast(fx.BFloat16)
        )
        for t in fx.range_constexpr(8):
            values[t] = (values[t].to(fx.Float32) * scale[0]).to(fx.BFloat16)
        target = fx.slice(w_rows, (0, None, row, chunk * 2 + half))
        fx.copy(store, values, target)


@flyc.jit
def _launch_decode(
    b: fx.Tensor,
    scales: fx.Tensor,
    w: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _decode(b, scales, w, k).launch(
        grid=(fx.ceildiv(n * k, 128 * 16), 1, 1), block=(128, 1, 1), stream=stream
    )


_compiled = {}


def matmul_fp8(a, b, scales, *, out):
    """Benchmark fixture only. The captured graph includes decode and BF16 GEMM."""
    n, k = b.shape
    if (
        b.dtype != torch.float8_e4m3fn
        or b.numel() >= 2**30
        or k % 16
        or scales.numel() != 1
        or scales.dtype != torch.float32
        or not b.is_contiguous()
    ):
        raise ValueError(
            "require contiguous E4M3FN checkpoint weights with full K16 tiles"
        )
    raw = b.view(torch.uint8)
    scales = scales.view(1)
    w = torch.empty((n, k), device=b.device, dtype=torch.bfloat16)
    key = (b.device, n, k)
    stream = fx.Stream(torch.cuda.current_stream(b.device))
    if key in _compiled:
        _compiled[key](raw, scales, w, n, k, stream)
    else:
        args = [
            flyc.from_torch_tensor(x, use_32bit_stride=True) for x in (raw, scales, w)
        ]
        _compiled[key] = flyc.compile(_launch_decode, *args, n, k, stream)
    return torch.mm(a, w.T, out=out)
