"""One-time weight preparation for the fused FP8 experiments."""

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
    return hi, lo


@flyc.kernel
def _repack(b: fx.Tensor, high: fx.Tensor, low: fx.Tensor, k: fx.Constexpr):
    # One block reads 128 contiguous K16 vectors in checkpoint order.
    src = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 16))
    dest = fx.flat_divide(fx.rocdl.make_buffer_tensor(high, max_size=False), (1, 16))
    tile = fx.block_idx.x * 128 + fx.thread_idx.x
    row = tile // (k // 16)
    chunk = tile % (k // 16)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
    codes = fx.make_rmem_tensor(16, fx.Uint8)
    fx.copy(load, fx.slice(src, (0, None, row, chunk)), codes)
    if fx.const_expr(fx.size(low.shape).to_py_value() > 1):
        words = codes.load().bitcast(fx.Uint32)
        highs = []
        lows = []
        for i in fx.range_constexpr(2):
            h0, l0 = _expand(words[2 * i])
            h1, l1 = _expand(words[2 * i + 1])
            highs.extend([h0, h1])
            lows.append(l0 | (l1 >> 4))
        codes.store(Vector.from_elements(highs, fx.Uint32).bitcast(fx.Uint8))
        nibbles = fx.make_rmem_tensor(8, fx.Uint8)
        nibbles.store(Vector.from_elements(lows, fx.Uint32).bitcast(fx.Uint8))
        low_tiles = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(low, max_size=False), (1, 8)
        )
        store = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Uint8)
        fx.copy(store, nibbles, fx.slice(low_tiles, (0, None, row, chunk)))
        fx.copy(load, codes, fx.slice(dest, (0, None, row, chunk)))
    else:
        idx = (row // 4) * (k // 4) + (chunk // 4) * 16 + (row % 4) * 4 + chunk % 4
        fx.copy(
            load, codes, fx.slice(dest, (0, None, idx // (k // 16), idx % (k // 16)))
        )


@flyc.jit
def _launch_repack(
    b: fx.Tensor,
    high: fx.Tensor,
    low: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _repack(b, high, low, k).launch(
        grid=(n * k // 2048, 1, 1), block=(128, 1, 1), stream=stream
    )


_compiled = {}


def repack(b, kind, *, out=None):
    if kind not in ("panels", "planes") or b.dtype not in (
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        raise ValueError("expected panels or planes and E4M3FN input")
    n, k = b.shape
    if min(n, k) <= 0 or n % 16 or k % 512 or b.numel() >= 2**31:
        raise ValueError("expected positive N16/K512 tiles below 2 GiB")
    raw = b.view(torch.uint8)
    shape = (n, k // 2) if kind == "planes" else (1,)
    if out is None:
        out = (
            torch.empty_like(raw),
            torch.empty(shape, dtype=torch.uint8, device=b.device),
        )
    high, low = out
    if high.shape != b.shape or low.shape != shape:
        raise ValueError("incompatible packing buffers")
    tensors = (raw, high, low)
    if not b.is_cuda or any(
        x.dtype != torch.uint8
        or x.device != b.device
        or not x.is_contiguous()
        or x.data_ptr() % 16
        for x in tensors
    ):
        raise ValueError("expected aligned contiguous byte tensors on one GPU")
    for i, x in enumerate(tensors):
        for y in tensors[:i]:
            if (
                x.data_ptr() < y.data_ptr() + y.nbytes
                and y.data_ptr() < x.data_ptr() + x.nbytes
            ):
                raise ValueError("packing buffers must be disjoint")
    key = (b.device, n, k, kind)
    with torch.cuda.device(b.device):
        stream = fx.Stream(torch.cuda.current_stream(b.device))
        if key in _compiled:
            _compiled[key](*tensors, n, k, stream)
        else:
            args = [flyc.from_torch_tensor(x, use_32bit_stride=True) for x in tensors]
            _compiled[key] = flyc.compile(_launch_repack, *args, n, k, stream)
    return out
