"""Prototype wave32 register WMMA for finite E4M3FN weights."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


def _perm(hi, lo, indices):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(indices))
    )


def _to_pair(bits):
    a = (bits & 65535).to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32)
    b = (bits >> 16).to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32)
    return _perm(b.bitcast(fx.Uint32), a.bitcast(fx.Uint32), 0x07060302)


def _expand(word):
    top = fx.Uint32(0x80808080)
    hi = (word & top) | ((word >> 1) & 0x3F3F3F3F)
    lo = (word << 7) & top
    left = _perm(hi, lo, 0x05010400)
    right = _perm(hi, lo, 0x07030602)
    return _to_pair(left), _to_pair(right)


def _one(code):
    x = code.to(fx.Uint32)
    half_bits = ((x & 127) << 7) | ((x & 128) << 8)
    return half_bits.to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32).to(fx.BFloat16)


@flyc.kernel
def _matmul_fp8(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    UNROLL: fx.Constexpr,
    PACKED: fx.Constexpr,
    WAVES: fx.Constexpr,
    CHANNEL: fx.Constexpr,
):
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_buffer = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    scale_buffer = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    a_rows = fx.flat_divide(a_buffer, (1, 8))
    b_rows = fx.flat_divide(b_buffer, (1, 16))
    c_tiles = fx.flat_divide(c_buffer, (BM, BN))
    scale_tiles = fx.flat_divide(scale_buffer, (1,))

    wave = fx.thread_idx.x // 32
    lane = fx.thread_idx.x % 32
    tile_m = fx.block_idx.y
    tile_n = fx.block_idx.x * WAVES + wave
    row = tile_m * BM + lane % 16
    col = tile_n * BN + lane % 16
    c_tile = fx.slice(c_tiles, (None, None, tile_m, tile_n))

    mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    a_model = fx.slice(fx.flat_divide(a_buffer, (BM, 16)), (None, None, 0, 0))
    b_model = fx.slice(fx.flat_divide(a_buffer, (BN, 16)), (None, None, 0, 0))
    a_frag = thread_mma.make_fragment_A(a_model)
    b_frag = thread_mma.make_fragment_B(b_model)
    c_accum = thread_mma.make_fragment_C(c_tile)
    c_accum.fill(0)

    a_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    b_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
    scale_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    c_copy = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
    b_bytes = fx.make_rmem_tensor(16, fx.Uint8)
    a_values = fx.make_rmem_tensor(8, fx.BFloat16)

    for base in range(k // (16 * UNROLL)):
        for u in fx.range_constexpr(UNROLL):
            chunk = base * UNROLL + u
            for i in fx.range_constexpr(BM // 16):
                for p in fx.range_constexpr(2):
                    a_source = fx.slice(a_rows, (0, None, row + 16 * i, chunk * 2 + p))
                    fx.copy(a_copy, a_source, a_values)
                    for t in fx.range_constexpr(8):
                        a_frag[8 * p + t, i, 0] = a_values[t]
            for j in fx.range_constexpr(BN // 16):
                b_source = fx.slice(b_rows, (0, None, col + 16 * j, chunk))
                fx.copy(b_copy, b_source, b_bytes)
                if fx.const_expr(PACKED):
                    words = b_bytes.load().bitcast(fx.Uint32)
                    for idx in fx.range_constexpr(4):
                        x, y = _expand(words[idx])
                        b_frag[4 * idx, j, 0] = x.to(fx.Uint16).bitcast(fx.BFloat16)
                        b_frag[4 * idx + 1, j, 0] = (
                            (x >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
                        )
                        b_frag[4 * idx + 2, j, 0] = y.to(fx.Uint16).bitcast(fx.BFloat16)
                        b_frag[4 * idx + 3, j, 0] = (
                            (y >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
                        )
                else:
                    for t in fx.range_constexpr(16):
                        b_frag[t, j, 0] = _one(b_bytes[t])
            fx.gemm(mma_atom, c_accum, a_frag, b_frag, c_accum)

    c_values = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
    s = fx.make_rmem_tensor(1, fx.Float32)
    for j in fx.range_constexpr(BN // 16):
        channel = col + 16 * j if CHANNEL else 0
        fx.copy(scale_copy, fx.slice(scale_tiles, (None, channel)), s)
        scale = s[0] * 256.0
        for i in fx.range_constexpr(BM // 16):
            for t in fx.range_constexpr(8):
                c_values[t, i, j] = (c_accum[t, i, j] * scale).to(fx.BFloat16)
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
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    UNROLL: fx.Constexpr,
    PACKED: fx.Constexpr,
    WAVES: fx.Constexpr,
    CHANNEL: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    _matmul_fp8(
        a,
        b,
        scales,
        c,
        n,
        k,
        BM=BM,
        BN=BN,
        UNROLL=UNROLL,
        PACKED=PACKED,
        WAVES=WAVES,
        CHANNEL=CHANNEL,
    ).launch(
        grid=(n // (BN * WAVES), fx.ceildiv(m, BM), 1),
        block=(32 * WAVES, 1, 1),
        stream=stream,
    )


_compiled = {}


def matmul_fp8(a, b, scales, *, out=None, config=(16, 16, 1, True, 1)):
    bm, bn, unroll, packed, waves = config
    m, k = a.shape
    n = b.shape[0]
    assert k % (16 * unroll) == 0 and n % (bn * waves) == 0
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    b = b.view(torch.uint8)
    scales = scales.view(-1)
    key = (a.device, n, k, config, scales.numel())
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
            _launch_matmul_fp8,
            *args,
            n,
            k,
            stream,
            BM=bm,
            BN=bn,
            UNROLL=unroll,
            PACKED=packed,
            WAVES=waves,
            CHANNEL=scales.numel() > 1,
        )
    return out
