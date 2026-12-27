"""Cooperative load and decode of checkpoint-native FP8 rows."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr.typing import Vector
from lut import _expand


@flyc.kernel
def _matmul_fp8_overlap_impl(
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
    FENCE: fx.Constexpr,
    AHEAD: fx.Constexpr,
    ROTATE: fx.Constexpr,
    CHANNEL: fx.Constexpr,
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

    tid = fx.thread_idx.x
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

    a_storage = shared.allocate(fx.Array[fx.BFloat16, SLOTS * BM * pitch, 16]).peek()
    a_lds = a_storage.view(
        fx.make_layout((SLOTS, BM, BK // 8, 8), (BM * pitch, pitch, 8, 1))
    )
    a_slices = BM * BK // (8 * threads)
    a_stage = fx.make_rmem_tensor(fx.make_layout((a_slices, 8), (8, 1)), fx.BFloat16)
    b_storage = shared.allocate(fx.Array[fx.BFloat16, SLOTS * BN * pitch, 16]).peek()
    b_lds = b_storage.view(
        fx.make_layout((SLOTS, BN, BK // 8, 8), (BN * pitch, pitch, 8, 1))
    )
    b_slices = BN * BK // (16 * threads)
    b_stage = fx.make_rmem_tensor(fx.make_layout((b_slices, 16), (16, 1)), fx.Uint8)
    values = fx.make_rmem_tensor(8, fx.BFloat16)

    def physical_panel(stage):
        if fx.const_expr(ROTATE == 0):
            return stage
        offset = (tile_n % 16) * ROTATE
        linear = stage + offset
        count = k // BK
        return (linear < count).select(linear, linear - count)

    def load_a(stage):
        for i in fx.range_constexpr(a_slices):
            piece = tid + i * threads
            r = tile_m * BM + piece // (BK // 8)
            chunk = physical_panel(stage) * (BK // 8) + piece % (BK // 8)
            a_source = fx.slice(a_rows, (0, None, r, chunk))
            fx.copy(a_copy, a_source, fx.slice(a_stage, (i, None)))

    def load_b(stage):
        for j in fx.range_constexpr(b_slices):
            piece = tid + j * threads
            r = tile_n * BN + piece // (BK // 16)
            chunk = physical_panel(stage) * (BK // 16) + piece % (BK // 16)
            b_source = fx.slice(b_rows, (0, None, r, chunk))
            fx.copy(b_copy, b_source, fx.slice(b_stage, (j, None)))

    decoded = fx.make_rmem_tensor(
        fx.make_layout((b_slices, 2, 8), (16, 8, 1)), fx.BFloat16
    )

    def decode_chunk(chunk):
        j, p = divmod(chunk, 2)
        words = fx.slice(b_stage, (j, None)).load().bitcast(fx.Uint32)
        x0, x1 = _expand(words[2 * p])
        y0, y1 = _expand(words[2 * p + 1])
        result = Vector.from_elements([x0, x1, y0, y1], fx.Uint32).bitcast(fx.BFloat16)
        fx.slice(decoded, (j, p, None)).store(result)

    def publish(slot):
        for i in fx.range_constexpr(a_slices):
            piece = tid + i * threads
            dest = fx.slice(
                a_lds,
                (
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
                    b_lds, (slot, r, vector_col(r, (piece % (BK // 16)) * 2 + p), None)
                )
                fx.copy(copy_lds, fx.slice(decoded, (j, p, None)), dest)
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    def compute(slot, next_stage):
        for u in fx.range_constexpr(BK // 16):
            for i in fx.range_constexpr(BM // (16 * WM)):
                for p in fx.range_constexpr(2):
                    r = row + 16 * WM * i
                    source = fx.slice(a_lds, (slot, r, vector_col(r, u * 2 + p), None))
                    fx.copy(copy_lds, source, values)
                    for t in fx.range_constexpr(8):
                        a_frag[8 * p + t, i, 0] = values[t]
            for j in fx.range_constexpr(BN // (16 * WN)):
                for p in fx.range_constexpr(2):
                    r = col + 16 * WN * j
                    source = fx.slice(b_lds, (slot, r, vector_col(r, u * 2 + p), None))
                    fx.copy(copy_lds, source, values)
                    for t in fx.range_constexpr(8):
                        b_frag[8 * p + t, j, 0] = values[t]
            if fx.const_expr(next_stage):
                # Move the decode to earlier or later WMMA steps.
                panels = BK // 16
                begin = panels // 2 if FENCE == 9 else 0
                end = panels // 2 if FENCE == 10 else panels
                first = (
                    min(max(0, u - begin), end - begin)
                    * (2 * b_slices)
                    // (end - begin)
                )
                stop = (
                    min(max(0, u + 1 - begin), end - begin)
                    * (2 * b_slices)
                    // (end - begin)
                )
                for chunk in fx.range_constexpr(first, stop):
                    decode_chunk(chunk)
            fx.gemm(mma_atom, c_accum, a_frag, b_frag, c_accum)
            if fx.const_expr(next_stage and FENCE == 2):
                fx.rocdl.sched_barrier(0x80)
            if fx.const_expr(next_stage and FENCE == 3):
                fx.rocdl.sched_barrier(0x0)
            if fx.const_expr(not next_stage and FENCE >= 4):
                fx.rocdl.sched_barrier(0x0)
            if fx.const_expr(next_stage and FENCE in (5, 6, 7) and u == FENCE - 5):
                fx.rocdl.sched_barrier(0)
            if fx.const_expr(next_stage and FENCE in (8, 9, 10) and u % 2 == 1):
                fx.rocdl.sched_barrier(0)
            if fx.const_expr(
                next_stage and FENCE in (11, 12, 13) and u == BK // 16 - 2
            ):
                fx.rocdl.sched_barrier((0x80, 0x8, 0x88)[FENCE - 11])

    def advance(stage, slot, has_next):
        if fx.const_expr(not AHEAD):
            load_b(stage + 1)
        load_a(stage + 1)
        if fx.const_expr(FENCE >= 1):
            fx.rocdl.sched_barrier(0)
        compute(slot % SLOTS, True)
        if fx.const_expr(FENCE >= 14):
            # Test hints for mixing K16 WMMA, VALU decode and LDS reads.
            # Four wave-level group widths and four scheduling patterns.
            width = 2 << ((FENCE - 14) % 4)
            style = (FENCE - 14) // 4
            n_mma = (BM // (16 * WM)) * (BN // (16 * WN)) * (BK // 16)
            for step in fx.range_constexpr(n_mma // width):
                if fx.const_expr(style == 0):
                    fx.rocdl.sched_group_barrier(0x002, width * 3, 0)
                if fx.const_expr(style in (1, 2)):
                    fx.rocdl.sched_group_barrier(0x100, width, 0)
                if fx.const_expr(style in (2, 3)):
                    fx.rocdl.sched_group_barrier(0x002, width * 2, 0)
                fx.rocdl.sched_group_barrier(0x008, width, 0)
        if fx.const_expr(AHEAD and has_next):
            load_b(stage + 2)
        if fx.const_expr(SLOTS == 1):
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        publish((slot + 1) % SLOTS)

    load_b(0)
    load_a(0)
    for first in fx.range_constexpr(2 * b_slices):
        decode_chunk(first)
    last = k // BK - 1
    if fx.const_expr(AHEAD and last > 0):
        load_b(1)
    publish(0)
    if fx.const_expr(last > 0):
        for stage in range(last - 1):
            advance(stage, stage, True)
        advance(last - 1, last - 1, False)
    compute(last % SLOTS, False)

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


@flyc.jit
def _launch_matmul_fp8_overlap(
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
    FENCE: fx.Constexpr,
    AHEAD: fx.Constexpr,
    ROTATE: fx.Constexpr,
    CHANNEL: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    _matmul_fp8_overlap_impl(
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
        FENCE=FENCE,
        AHEAD=AHEAD,
        ROTATE=ROTATE,
        CHANNEL=CHANNEL,
    ).launch(
        grid=(n // BN * GROUP, fx.ceildiv(m, BM * GROUP), 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


_compiled = {}


def matmul_fp8(
    a, b, scales, *, out=None, config=(64, 64, 32, 2, 2, 2, 1, True, 1, False)
):
    bm, bn, bk, wm, wn, slots, group, swizzle, fence, ahead = config[:10]
    rotate = config[10] if len(config) > 10 else 0
    m, k = a.shape
    assert rotate * 15 < k // bk
    n = b.shape[0]
    threads = 32 * wm * wn
    assert k % bk == 0 and n % bn == 0
    assert (bm * bk) % (8 * threads) == 0
    assert (bn * bk) % (16 * threads) == 0
    assert slots * (bn + bm) * (bk if swizzle else bk + 8) * 2 <= 65536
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
            _launch_matmul_fp8_overlap,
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
            FENCE=fence,
            AHEAD=ahead,
            ROTATE=rotate,
            CHANNEL=scales.numel() > 1,
        )
    return out
