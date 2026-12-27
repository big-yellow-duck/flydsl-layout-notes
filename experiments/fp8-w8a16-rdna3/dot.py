"""Wave32 reductions for small M."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from direct import _expand
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from lut import _expand as _packed


def _dot2(x, y, acc):
    pair = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair, fx.Uint32(x).ir_value())
    right = llvm.bitcast(pair, fx.Uint32(y).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


@flyc.kernel
def _matmul_fp8_dot_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    BM: fx.Constexpr,
    LANES: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COLS: fx.Constexpr,
    WAVES: fx.Constexpr,
    CHANNEL: fx.Constexpr,
    LUT: fx.Constexpr,
):
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_buffer = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    scale_buffer = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    a_rows = fx.flat_divide(a_buffer, (1, 8))
    b_rows = fx.flat_divide(b_buffer, (1, 16))
    c_tiles = fx.flat_divide(c_buffer, (1, 1))
    scale_tiles = fx.flat_divide(scale_buffer, (1,))

    first_row = fx.block_idx.y * BM
    width = 32 * WAVES // LANES
    first_col = fx.block_idx.x * (width * COLS) + fx.thread_idx.x // LANES
    lane = fx.thread_idx.x % LANES
    a_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    b_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
    scale_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    c_copy = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
    b_bytes = fx.make_rmem_tensor(16, fx.Uint8)
    a_values = fx.make_rmem_tensor(8, fx.BFloat16)
    a_words = fx.make_rmem_tensor(8 * BM, fx.Uint32)
    c_accum = fx.make_rmem_tensor(2 * BM * COLS, fx.Float32)
    c_accum.fill(0)

    for base in range(k // (16 * LANES * UNROLL)):
        for u in fx.range_constexpr(UNROLL):
            chunk = (base * UNROLL + u) * LANES + lane
            for i in fx.range_constexpr(BM):
                for p in fx.range_constexpr(2):
                    a_source = fx.slice(a_rows, (0, None, first_row + i, chunk * 2 + p))
                    fx.copy(a_copy, a_source, a_values)
                    pairs = a_values.load().bitcast(fx.Uint32)
                    for t in fx.range_constexpr(4):
                        a_words[i * 8 + 4 * p + t] = pairs[t]
            for j in fx.range_constexpr(COLS):
                b_source = fx.slice(b_rows, (0, None, first_col + width * j, chunk))
                fx.copy(b_copy, b_source, b_bytes)
                words = b_bytes.load().bitcast(fx.Uint32)
                for idx in fx.range_constexpr(4):
                    if fx.const_expr(LUT):
                        left, right = _packed(words[idx])
                    else:
                        left, right = _expand(words[idx])
                    for i in fx.range_constexpr(BM):
                        pos = (i * COLS + j) * 2
                        c_accum[pos] = _dot2(
                            a_words[8 * i + idx * 2], left, c_accum[pos]
                        )
                        c_accum[pos + 1] = _dot2(
                            a_words[8 * i + idx * 2 + 1], right, c_accum[pos + 1]
                        )

    s = fx.make_rmem_tensor(1, fx.Float32)
    c_value = fx.make_rmem_tensor(1, fx.BFloat16)
    for j in fx.range_constexpr(COLS):
        col = first_col + width * j
        channel = col if CHANNEL else 0
        fx.copy(scale_copy, fx.slice(scale_tiles, (None, channel)), s)
        scale = s[0] if LUT else s[0] * 256.0
        for i in fx.range_constexpr(BM):
            pos = (i * COLS + j) * 2
            total = c_accum[pos] + c_accum[pos + 1]
            for step in fx.range_constexpr(LANES.bit_length() - 1):
                total = total + fx.Float32(fx.gpu.shuffle_xor(total, 1 << step, 32))
            if lane == 0:
                c_value[0] = (total * scale).to(fx.BFloat16)
                destination = fx.slice(c_tiles, (None, 0, first_row + i, col))
                fx.copy(c_copy, c_value, destination)


@flyc.jit
def _launch_matmul_fp8_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    BM: fx.Constexpr,
    LANES: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COLS: fx.Constexpr,
    WAVES: fx.Constexpr,
    CHANNEL: fx.Constexpr,
    LUT: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    _matmul_fp8_dot_impl(
        a,
        b,
        scales,
        c,
        n,
        k,
        BM=BM,
        LANES=LANES,
        UNROLL=UNROLL,
        COLS=COLS,
        WAVES=WAVES,
        CHANNEL=CHANNEL,
        LUT=LUT,
    ).launch(
        grid=(n // (32 * WAVES // LANES * COLS), fx.ceildiv(m, BM), 1),
        block=(32 * WAVES, 1, 1),
        stream=stream,
    )


_compiled = {}


def matmul_fp8(a, b, scales, *, out=None, config=(1, 16, 2, 1, 4), lut=False):
    bm, lanes, unroll, cols, waves = config
    m, k = a.shape
    n = b.shape[0]
    assert k % (16 * lanes * unroll) == 0 and n % (32 * waves // lanes * cols) == 0
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    b = b.view(torch.uint8)
    scales = scales.view(-1)
    key = (a.device, n, k, config, scales.numel(), lut)
    fn = _compiled.get(key)
    if fn is not None:
        fn(a, b, scales, out, n, k, stream)
    else:
        args = [
            flyc.from_torch_tensor(t, use_32bit_stride=True)
            for t in (a, b, scales, out)
        ]
        args[0].mark_shape_dynamic(0)
        args[3].mark_shape_dynamic(0)
        _compiled[key] = flyc.compile(
            _launch_matmul_fp8_dot,
            *args,
            n,
            k,
            stream,
            BM=bm,
            LANES=lanes,
            UNROLL=unroll,
            COLS=cols,
            WAVES=waves,
            CHANNEL=scales.numel() > 1,
            LUT=lut,
        )
    return out
