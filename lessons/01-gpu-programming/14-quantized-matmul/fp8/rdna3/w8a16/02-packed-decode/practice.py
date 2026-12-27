"""Expand four E4M3FN bytes into BF16 pairs for WMMA."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


def _perm(hi, lo, indices):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(indices))
    )


def _expand(word):
    # Per-byte addition cannot carry across bytes (127 + 8 < 256).
    # Select table entries 0..7 for the short exponent-zero cases.
    mag = word & 0x7F7F7F7F
    # TODO 1. Route normal numbers past the special selectors.
    idx = None
    if idx is None:
        raise NotImplementedError("Fill in idx.")
    # Indices >= 13 yield FF, the identity after complementing the correction.
    # The least-significant byte in the second source is entry zero.
    hi_fix = _perm(0xFFFFFFFF, 0xF8F8F8C3, idx)
    lo_fix = _perm(0xEFDF8FBF, 0x0F5FEFFF, idx)
    # Rebase by 127 - 7. Four fraction/exponent bits live in the low byte.
    # TODO 2. Rebase the exponent in each high byte.
    normal_hi = None
    if normal_hi is None:
        raise NotImplementedError("Fill in normal_hi.")
    hi = normal_hi ^ (word & fx.Uint32(0x80808080)) ^ hi_fix ^ fx.Uint32(0xFFFFFFFF)
    lo = ((word << 4) & fx.Uint32(0xF0F0F0F0)) ^ lo_fix ^ fx.Uint32(0xFFFFFFFF)
    # 0x7f and 0xff carry a NaN. Force exponent 255 and retain the nonzero mantissa.
    invalid = (mag + 0x01010101) & fx.Uint32(0x80808080)
    hi = hi | (invalid - (invalid >> 5))
    return _perm(hi, lo, 0x05010400), _perm(hi, lo, 0x07030602)


@flyc.kernel
def _matmul_fp8(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    CHANNEL: fx.Constexpr,
    UNROLL: fx.Constexpr,
):
    # Preserve checkpoint order. Only the interpretation of B's bytes changes.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_buffer = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    s_buffer = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    a_rows = fx.flat_divide(a_buffer, (1, 8))
    b_rows = fx.flat_divide(b_buffer, (1, 16))
    c_tiles = fx.flat_divide(c_buffer, (16, 16))
    s_tiles = fx.flat_divide(s_buffer, (1,))

    lane = fx.thread_idx.x
    tile_m = fx.block_idx.y
    tile_n = fx.block_idx.x
    row = tile_m * 16 + lane % 16
    col = tile_n * 16 + lane % 16
    c_tile = fx.slice(c_tiles, (None, None, tile_m, tile_n))

    mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    # Both decoded operand fragments have a 16 x 16 BF16 shape.
    a_tiles = fx.flat_divide(a_buffer, (16, 16))
    model = fx.slice(a_tiles, (None, None, 0, 0))
    a_frag = thread_mma.make_fragment_A(model)
    b_frag = thread_mma.make_fragment_B(model)
    c_accum = thread_mma.make_fragment_C(c_tile)
    c_accum.fill(0)
    a_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    b_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
    scale_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    c_copy = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
    a_values = fx.make_rmem_tensor(8, fx.BFloat16)
    b_bytes = fx.make_rmem_tensor(16, fx.Uint8)

    for base in range(k // (16 * UNROLL)):
        for step in fx.range_constexpr(UNROLL):
            chunk = base * UNROLL + step
            for p in fx.range_constexpr(2):
                a_source = fx.slice(a_rows, (0, None, row, chunk * 2 + p))
                fx.copy(a_copy, a_source, a_values)
                for t in fx.range_constexpr(8):
                    a_frag[8 * p + t, 0, 0] = a_values[t]
            b_source = fx.slice(b_rows, (0, None, col, chunk))
            fx.copy(b_copy, b_source, b_bytes)
            words = b_bytes.load().bitcast(fx.Uint32)
            for idx in fx.range_constexpr(4):
                first, second = _expand(words[idx])
                b_frag[4 * idx, 0, 0] = first.to(fx.Uint16).bitcast(fx.BFloat16)
                b_frag[4 * idx + 1, 0, 0] = (
                    (first >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
                )
                b_frag[4 * idx + 2, 0, 0] = second.to(fx.Uint16).bitcast(fx.BFloat16)
                b_frag[4 * idx + 3, 0, 0] = (
                    (second >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
                )
            fx.gemm(mma_atom, c_accum, a_frag, b_frag, c_accum)

    # Each lane owns eight outputs in the same column. Scale once after K.
    scale_index = col if CHANNEL else 0
    s = fx.make_rmem_tensor(1, fx.Float32)
    fx.copy(scale_copy, fx.slice(s_tiles, (None, scale_index)), s)
    c_values = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
    for t in fx.range_constexpr(8):
        scaled = c_accum[t, 0, 0] * s[0]
        c_values[t, 0, 0] = scaled.to(fx.BFloat16)
    thread_store = fx.make_tiled_copy_C(c_copy, mma).get_slice(lane)
    fx.copy(c_copy, thread_store.retile(c_values), thread_store.partition_D(c_tile))


@flyc.jit
def _launch_matmul_fp8(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    CHANNEL: fx.Constexpr,
    UNROLL: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    _matmul_fp8(a, b, scales, c, n, k, CHANNEL=CHANNEL, UNROLL=UNROLL).launch(
        grid=(n // 16, fx.ceildiv(m, 16), 1), block=(32, 1, 1), stream=stream
    )


_compiled = {}


def _check(name, tensor, dtype, device):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if tensor.device != device or not tensor.is_cuda:
        raise ValueError(f"{name} must be on the same ROCm device as a")
    if tensor.layout != torch.strided or not tensor.is_contiguous() or tensor.is_neg():
        raise ValueError(f"{name} must be contiguous with no pending negation")
    if tensor.requires_grad and torch.is_grad_enabled():
        raise RuntimeError("matmul_fp8 is inference only")
    if tensor.numel() * tensor.element_size() >= 2**31:
        raise ValueError(f"{name} must fit in a signed 32-bit byte offset")


def matmul_fp8(a, b, scales, *, out=None):
    """Return BF16 (a @ decode(b).T) * scales with an FP32 epilogue."""
    if not isinstance(a, torch.Tensor):
        raise TypeError("a must be a BF16 tensor")
    _check("a", a, torch.bfloat16, a.device)
    if not isinstance(b, torch.Tensor) or b.dtype not in (
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        raise TypeError("b must be E4M3FN weights or their uint8 bit pattern")
    _check("b", b, b.dtype, a.device)
    _check("scales", scales, torch.float32, a.device)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("expected a[M,K] and b[N,K] with equal K")
    m, k = a.shape
    n = b.shape[0]
    if min(m, n, k) <= 0 or n % 16 or k % 16:
        raise ValueError("use positive M, N, K and full N16 and K16 tiles")
    if scales.shape not in ((), (1,), (n,), (n, 1)):
        raise ValueError("scales must be scalar, [1], [N] or [N,1]")
    if m * n * 2 >= 2**31 or m > 65535 * 16:
        raise ValueError("output exceeds the buffer or grid limit")
    arch = getattr(torch.cuda.get_device_properties(a.device), "gcnArchName", "").split(
        ":"
    )[0]
    if not arch.startswith("gfx11"):
        raise ValueError("requires gfx11 wave32 BF16 WMMA")
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    else:
        _check("out", out, a.dtype, a.device)
        if out.shape != (m, n):
            raise ValueError("out must have shape [M,N]")
        for operand in (a, b, scales):
            lo = operand.data_ptr()
            if (
                lo < out.data_ptr() + out.nbytes
                and out.data_ptr() < lo + operand.nbytes
            ):
                raise ValueError("out must not overlap an input")
    if a.data_ptr() % 16 or b.data_ptr() % 16:
        raise ValueError("A and B require 16-byte aligned vector loads")

    # Singleton rows can have arbitrary strides. Canonicalize with metadata only.
    a = a.as_strided((m, k), (k, 1))
    b = b.view(torch.uint8).as_strided((n, k), (k, 1))
    scales = scales.view(-1).as_strided((scales.numel(),), (1,))
    c = out.as_strided((m, n), (n, 1))
    channel = scales.numel() != 1
    unroll = 4 if k % 64 == 0 else 1
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    key = (a.device, n, k, channel, unroll)
    with torch.cuda.device(a.device):
        fn = _compiled.get(key)
        if fn is None:
            # compile() launches once. Only M is dynamic.
            args = [
                flyc.from_torch_tensor(t, use_32bit_stride=True)
                for t in (a, b, scales, c)
            ]
            args[0].mark_shape_dynamic(0)
            args[3].mark_shape_dynamic(0)
            _compiled[key] = flyc.compile(
                _launch_matmul_fp8, *args, n, k, stream, CHANNEL=channel, UNROLL=unroll
            )
        else:
            fn(a, b, scales, c, n, k, stream)
    return out


def solve():
    # Output (0, 1) = (2 * 1.5 + (-1) * (-2)) * 0.5 = 2.5.
    m, n, k = 17, 64, 64
    a = torch.zeros(m, k, dtype=torch.bfloat16)
    a[0, :2] = torch.tensor([2, -1])
    a[1:, :16] = torch.eye(16)
    b = torch.arange(n * k).remainder(256).to(torch.uint8).view(n, k)
    b[(b & 127) == 127] = 0
    b[1, :2] = torch.tensor([0x3C, 0xC0], dtype=torch.uint8)
    scales = torch.tensor(0.5)
    reference = (a.float() @ b.view(torch.float8_e4m3fn).float().T * scales).bfloat16()
    a_gpu, b_gpu = a.cuda(), b.cuda()
    storage = torch.full((m + 2, n), -99, dtype=a.dtype, device="cuda")
    out = storage[1:-1]
    assert matmul_fp8(a_gpu, b_gpu, scales.cuda(), out=out) is out
    torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
    assert (storage[[0, -1]] == -99).all().item()
    assert out[0, 1].item() == 2.5

    # One-hot A checks every finite encoding and each K position independently.
    codes = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    codes[(codes & 127) == 127] = 0
    codes = codes.view(torch.float8_e4m3fn)
    per_channel = torch.arange(1, 17, dtype=torch.float32) / 16
    decoded = matmul_fp8(
        torch.eye(16, dtype=a.dtype, device="cuda"), codes.cuda(), per_channel.cuda()
    )
    torch.testing.assert_close(
        decoded.cpu(), (codes.float().T * per_channel).bfloat16(), rtol=0, atol=0
    )
    return "C[0, 1] = 2.5, all finite E4M3FN codes and output guards checked"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
