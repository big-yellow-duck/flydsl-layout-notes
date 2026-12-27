"""Cooperative load and decode of checkpoint-native FP8 rows."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr.typing import Vector
from lut import _expand


@flyc.kernel
def _matmul_fp8_pipeline_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    SLOTS: fx.Constexpr,
    GROUP: fx.Constexpr,
    SWIZZLE: fx.Constexpr,
    UNROLL: fx.Constexpr,
    EARLY: fx.Constexpr,
    CHANNEL: fx.Constexpr,
    SPLIT: fx.Constexpr,
):
    threads = 32 * WM * WN
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_buffer = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    scale_buffer = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    a_rows = fx.flat_divide(a_buffer, (1, 8))
    b_rows = fx.flat_divide(b_buffer, (1, 16))
    c_tiles = fx.flat_divide(c_buffer, (BM, BN))
    scale_tiles = fx.flat_divide(scale_buffer, (1,))

    split_id = fx.thread_idx.x // threads
    tid = fx.thread_idx.x % threads
    wave = tid // 32
    lane = tid % 32
    tile_m = fx.block_idx.y * GROUP + fx.block_idx.x % GROUP
    tile_n = fx.block_idx.x // GROUP
    row = (wave % WM) * 16 + lane % 16
    col = (wave // WM) * 16 + lane % 16
    c_tile = fx.slice(c_tiles, (None, None, tile_m, tile_n))

    mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(mma_atom, fx.make_layout((WM, WN, 1), (1, WM, 0)))
    thread_mma = mma.thr_slice(tid)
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
    copy_lds = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    pitch = BK if SWIZZLE else BK + 8

    def vector_col(r, p):
        if fx.const_expr(SWIZZLE):
            if fx.const_expr(BK == 32):
                return p ^ ((r >> 1) & 3)
            return p ^ (r & 7)
        return p

    shared = fx.SharedAllocator()
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    a_storage = shared.allocate(
        fx.Array[fx.BFloat16, SPLIT * SLOTS * BM * pitch, 16]
    ).peek()
    a_lds = a_storage.view(
        fx.make_layout(
            (SPLIT, SLOTS, BM, BK // 8, 8),
            (SLOTS * BM * pitch, BM * pitch, pitch, 8, 1),
        )
    )
    a_slices = BM * BK // (8 * threads)
    a_stage = fx.make_rmem_tensor(fx.make_layout((a_slices, 8), (8, 1)), fx.BFloat16)
    b_storage = shared.allocate(
        fx.Array[fx.BFloat16, SPLIT * SLOTS * BN * pitch, 16]
    ).peek()
    b_lds = b_storage.view(
        fx.make_layout(
            (SPLIT, SLOTS, BN, BK // 8, 8),
            (SLOTS * BN * pitch, BN * pitch, pitch, 8, 1),
        )
    )
    b_slices = BN * BK // (16 * threads)
    b_stage = fx.make_rmem_tensor(fx.make_layout((b_slices, 16), (16, 1)), fx.Uint8)
    values = fx.make_rmem_tensor(8, fx.BFloat16)

    def load(stage):
        for i in fx.range_constexpr(a_slices):
            piece = tid + i * threads
            r = tile_m * BM + piece // (BK // 8)
            chunk = (stage * SPLIT + split_id) * (BK // 8) + piece % (BK // 8)
            a_source = fx.slice(a_rows, (0, None, r, chunk))
            fx.copy(a_copy, a_source, fx.slice(a_stage, (i, None)))
        for j in fx.range_constexpr(b_slices):
            piece = tid + j * threads
            r = tile_n * BN + piece // (BK // 16)
            chunk = (stage * SPLIT + split_id) * (BK // 16) + piece % (BK // 16)
            b_source = fx.slice(b_rows, (0, None, r, chunk))
            fx.copy(b_copy, b_source, fx.slice(b_stage, (j, None)))

    decoded = fx.make_rmem_tensor(
        fx.make_layout((b_slices, 2, 8), (16, 8, 1)), fx.BFloat16
    )

    def decode():
        for j in fx.range_constexpr(b_slices):
            words = fx.slice(b_stage, (j, None)).load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(2):
                x0, x1 = _expand(words[2 * p])
                y0, y1 = _expand(words[2 * p + 1])
                result = Vector.from_elements([x0, x1, y0, y1], fx.Uint32).bitcast(
                    fx.BFloat16
                )
                fx.slice(decoded, (j, p, None)).store(result)

    def publish(slot):
        for i in fx.range_constexpr(a_slices):
            piece = tid + i * threads
            dest = fx.slice(
                a_lds,
                (
                    split_id,
                    slot,
                    piece // (BK // 8),
                    vector_col(piece // (BK // 8), piece % (BK // 8)),
                    None,
                ),
            )
            fx.copy(copy_lds, fx.slice(a_stage, (i, None)), dest)
        for j in fx.range_constexpr(b_slices):
            piece = tid + j * threads
            r = piece // (BK // 16)
            for p in fx.range_constexpr(2):
                dest = fx.slice(
                    b_lds,
                    (
                        split_id,
                        slot,
                        r,
                        vector_col(r, (piece % (BK // 16)) * 2 + p),
                        None,
                    ),
                )
                fx.copy(copy_lds, fx.slice(decoded, (j, p, None)), dest)
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    def compute(slot):
        for u in fx.range_constexpr(BK // 16):
            for i in fx.range_constexpr(BM // (16 * WM)):
                for p in fx.range_constexpr(2):
                    r = row + 16 * WM * i
                    source = fx.slice(
                        a_lds, (split_id, slot, r, vector_col(r, u * 2 + p), None)
                    )
                    fx.copy(copy_lds, source, values)
                    for t in fx.range_constexpr(8):
                        a_frag[8 * p + t, i, 0] = values[t]
            for j in fx.range_constexpr(BN // (16 * WN)):
                for p in fx.range_constexpr(2):
                    r = col + 16 * WN * j
                    source = fx.slice(
                        b_lds, (split_id, slot, r, vector_col(r, u * 2 + p), None)
                    )
                    fx.copy(copy_lds, source, values)
                    for t in fx.range_constexpr(8):
                        b_frag[8 * p + t, j, 0] = values[t]
            fx.gemm(mma_atom, c_accum, a_frag, b_frag, c_accum)

    def advance(stage, slot):
        load(stage + 1)
        if fx.const_expr(EARLY):
            decode()
        compute(slot % SLOTS)
        if fx.const_expr(not EARLY):
            decode()
        if fx.const_expr(SLOTS == 1):
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        publish((slot + 1) % SLOTS)

    load(0)
    decode()
    publish(0)
    last = k // (BK * SPLIT) - 1
    groups, tail = divmod(last, UNROLL)
    for base in range(groups):
        for step in fx.range_constexpr(UNROLL):
            if fx.const_expr(UNROLL % SLOTS == 0):
                advance(base * UNROLL + step, step)
            else:
                advance(base * UNROLL + step, base * UNROLL + step)
    for step in fx.range_constexpr(tail):
        advance(groups * UNROLL + step, groups * UNROLL + step)
    compute(last % SLOTS)

    def finish():
        c_values = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        s = fx.make_rmem_tensor(1, fx.Float32)
        for j in fx.range_constexpr(BN // (16 * WN)):
            channel = tile_n * BN + col + 16 * WN * j if CHANNEL else 0
            fx.copy(scale_copy, fx.slice(scale_tiles, (None, channel)), s)
            scale = s[0]
            for i in fx.range_constexpr(BM // (16 * WM)):
                for t in fx.range_constexpr(8):
                    c_values[t, i, j] = (c_accum[t, i, j] * scale).to(fx.BFloat16)
        thread_store = fx.make_tiled_copy_C(c_copy, mma).get_slice(tid)
        fx.copy(c_copy, thread_store.retile(c_values), thread_store.partition_D(c_tile))

    if fx.const_expr(SPLIT == 1):
        finish()
    else:
        count = BM * BN // threads
        scratch = shared.allocate(fx.Array[fx.Float32, SPLIT * BM * BN, 16]).peek()
        partials = scratch.view(fx.make_layout(SPLIT * BM * BN, 1))
        exchange = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        offset = split_id * BM * BN + tid * count
        target = fx.make_view(fx.get_iter(partials) + offset, c_accum.layout)
        fx.copy(exchange, c_accum, target)
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        if split_id == 0:
            local = fx.make_fragment_like(c_accum)
            for part in fx.range_constexpr(1, SPLIT):
                source = fx.make_view(
                    fx.get_iter(partials) + part * BM * BN + tid * count, c_accum.layout
                )
                fx.copy(exchange, source, local)
                for idx in fx.range_constexpr(count):
                    c_accum[idx] = c_accum[idx] + local[idx]
            finish()


@flyc.jit
def _launch_matmul_fp8_pipeline(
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
    BK: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    SLOTS: fx.Constexpr,
    GROUP: fx.Constexpr,
    SWIZZLE: fx.Constexpr,
    UNROLL: fx.Constexpr,
    EARLY: fx.Constexpr,
    CHANNEL: fx.Constexpr,
    SPLIT: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    _matmul_fp8_pipeline_impl(
        a,
        b,
        scales,
        c,
        n,
        k,
        BM=BM,
        BN=BN,
        BK=BK,
        WM=WM,
        WN=WN,
        SLOTS=SLOTS,
        GROUP=GROUP,
        SWIZZLE=SWIZZLE,
        UNROLL=UNROLL,
        EARLY=EARLY,
        CHANNEL=CHANNEL,
        SPLIT=SPLIT,
    ).launch(
        grid=(n // BN * GROUP, fx.ceildiv(m, BM * GROUP), 1),
        block=(32 * WM * WN * SPLIT, 1, 1),
        stream=stream,
    )


_compiled = {}


def matmul_fp8(
    a, b, scales, *, out=None, config=(64, 64, 32, 2, 2, 2, 1, True, 1, False)
):
    bm, bn, bk, wm, wn, slots, group, swizzle, unroll, early = config[:10]
    split = config[10] if len(config) == 11 else 1
    m, k = a.shape
    n = b.shape[0]
    threads = 32 * wm * wn
    assert k % (bk * split) == 0 and n % bn == 0
    assert (bm * bk) % (8 * threads) == 0
    assert (bn * bk) % (16 * threads) == 0
    assert (
        split
        * (
            slots * (bn + bm) * (bk if swizzle else bk + 8) * 2
            + (bm * bn * 4 if split > 1 else 0)
        )
        <= 65536
    )
    assert bm % (16 * wm) == bn % (16 * wn) == 0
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
            _launch_matmul_fp8_pipeline,
            *args,
            n,
            k,
            stream,
            BM=bm,
            BN=bn,
            BK=bk,
            WM=wm,
            WN=wn,
            SLOTS=slots,
            GROUP=group,
            SWIZZLE=swizzle,
            UNROLL=unroll,
            EARLY=early,
            CHANNEL=scales.numel() > 1,
            SPLIT=split,
        )
    return out
