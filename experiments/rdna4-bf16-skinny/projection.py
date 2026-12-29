"""Tiled WMMA with explicit 128-bit LDS copies and fragment prefetch."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from execute import execute, projection_shape, slabs
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu


@dataclass(frozen=True)
class PrefetchConfig:
    """A negative group_m traverses N first. A pad of -1 selects an XOR swizzle.

    schedule=0 loads each K16 fragment on demand. 1 alternates register sets
    and 2 issues a pair of reads before both WMMA updates.
    """

    group_tile_m: int = 16
    group_tile_n: int = 32
    stage_k: int = 512
    right_cache_modifier: int = 1
    pad: int = 8
    waves_m: int = 1
    waves_n: int = 2
    group_m: int = 8
    stages: int = 1
    schedule: int = 0


def _shared_layout(rows, BK, PITCH, PAD, STAGES):
    layout = fx.make_layout((STAGES, rows, BK), (rows * PITCH, PITCH, 1))
    if PAD < 0:
        bits = min(BK.bit_length() - 4, 3)
        shift = max(3, BK.bit_length() - 4)
        swizzle = fx.static(fx.SwizzleType.get(bits, 3, shift))
        layout = fx.make_composed_layout(swizzle, 0, layout)
    return layout


@flyc.kernel
def _projection(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    ORDER: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    STAGES: fx.Constexpr,
    GUARD_N: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    k = fx.get_scalar(a.shape[1])
    WAVES = WM * WN
    THREADS = WAVES * 32
    PITCH = BK + max(0, PAD)
    lane = fx.thread_idx.x
    if fx.const_expr(GM > 0):
        group = fx.block_idx.x // (GM * fx.ceildiv(n, BN))
        row = group * GM + fx.block_idx.x % GM
        block = (fx.block_idx.x // GM) % fx.ceildiv(n, BN)
    else:
        group = fx.block_idx.x // (-GM * fx.ceildiv(m, BM))
        block = group * (-GM) + fx.block_idx.x % (-GM)
        row = (fx.block_idx.x // (-GM)) % fx.ceildiv(m, BM)
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)

    # B is already stored as (N, K). Both operands advance along contiguous K.
    a_global_block_tiles = fx.flat_divide(a_global_view, (BM, BK))
    b_global_block_tiles = fx.flat_divide(b_global_view, (BN, BK))
    c_global_block_tiles = fx.flat_divide(c_global_view, (BM, BN))
    c_global_block_view = fx.slice(c_global_block_tiles, (None, None, row, block))

    @fx.struct
    class Shared:
        a: fx.Array[fx.BFloat16, STAGES * BM * PITCH, 16]
        b: fx.Array[fx.BFloat16, STAGES * BN * PITCH, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    a_lds_all = lds.a.view(_shared_layout(BM, BK, PITCH, PAD, STAGES))
    b_lds_all = lds.b.view(_shared_layout(BN, BK, PITCH, PAD, STAGES))
    a_lds_block_view = fx.slice(a_lds_all, (0, None, None))
    b_lds_block_view = fx.slice(b_lds_all, (0, None, None))
    lds_spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

    # Every thread fetches eight adjacent BF16 values per copy.
    thread_layout = fx.make_ordered_layout((THREADS // (BK // 8), BK // 8), (1, 0))
    value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    copy_tile, copy_tv = fx.make_layout_tv(thread_layout, value_layout)

    def copy_plan(atom):
        return fx.make_tiled_copy(atom, copy_tv, copy_tile).get_slice(lane)

    write = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B_CACHE), fx.BFloat16)
    a_lds_destination = copy_plan(write).partition_D(a_lds_block_view)
    b_lds_destination = copy_plan(write).partition_D(b_lds_block_view)
    a_register_fragment = fx.make_fragment_like(a_lds_destination)
    b_register_fragment = fx.make_fragment_like(b_lds_destination)
    a_global_copy = copy_plan(load_a)
    b_global_copy = copy_plan(load_b)
    a_register_destination = a_global_copy.retile(a_register_fragment)
    b_register_destination = b_global_copy.retile(b_register_fragment)

    def prefetch(step):
        a_global_block_view = fx.slice(a_global_block_tiles, (None, None, row, step))
        b_global_block_view = fx.slice(b_global_block_tiles, (None, None, block, step))
        fx.copy(
            load_b,
            b_global_copy.partition_S(b_global_block_view),
            b_register_destination,
        )
        fx.copy(
            load_a,
            a_global_copy.partition_S(a_global_block_view),
            a_register_destination,
        )

    def publish(a_dst, b_dst):
        fx.copy(write, a_register_fragment, a_dst)
        fx.copy(write, b_register_fragment, b_dst)
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((WM, WN, 1), (1, WM, 0)))
    thread_mma = mma.thr_slice(lane)
    a_lds_block_tiles = fx.flat_divide(a_lds_block_view, (BM, 16))
    b_lds_block_tiles = fx.flat_divide(b_lds_block_view, (BN, 16))
    a_register_mma_fragment = thread_mma.make_fragment_A(
        fx.slice(a_lds_block_tiles, (None, None, 0, 0))
    )
    b_register_mma_fragment = thread_mma.make_fragment_B(
        fx.slice(b_lds_block_tiles, (None, None, 0, 0))
    )
    a_lds_copy = fx.make_tiled_copy_A(read, mma).get_slice(lane)
    b_lds_copy = fx.make_tiled_copy_B(read, mma).get_slice(lane)
    a_mma_destination = a_lds_copy.retile(a_register_mma_fragment)
    b_mma_destination = b_lds_copy.retile(b_register_mma_fragment)
    acc = thread_mma.make_fragment_C(c_global_block_view)
    acc.fill(0)

    a_register_next_fragment = thread_mma.make_fragment_A(
        fx.slice(a_lds_block_tiles, (None, None, 0, 0))
    )
    b_register_next_fragment = thread_mma.make_fragment_B(
        fx.slice(b_lds_block_tiles, (None, None, 0, 0))
    )
    a_next_destination = a_lds_copy.retile(a_register_next_fragment)
    b_next_destination = b_lds_copy.retile(b_register_next_fragment)

    def compute(a_tiles, b_tiles):
        def fetch(step, a_dst, b_dst):
            a_lds_mma_view = fx.slice(a_tiles, (None, None, 0, step))
            b_lds_mma_view = fx.slice(b_tiles, (None, None, 0, step))
            fx.copy(read, a_lds_copy.partition_S(a_lds_mma_view), a_dst)
            fx.copy(read, b_lds_copy.partition_S(b_lds_mma_view), b_dst)

        # Scheduling barriers constrain instruction order within each wave.
        # The workgroup barriers around LDS publication are still required.
        if fx.const_expr(ORDER == 0):
            for step in fx.range_constexpr(BK // 16):
                fetch(step, a_mma_destination, b_mma_destination)
                fx.gemm(
                    atom, acc, a_register_mma_fragment, b_register_mma_fragment, acc
                )
        elif fx.const_expr(ORDER == 1):
            fetch(0, a_mma_destination, b_mma_destination)
            fx.rocdl.sched_barrier(0)
            for p in fx.range_constexpr(BK // 32):
                fetch(2 * p + 1, a_next_destination, b_next_destination)
                fx.gemm(
                    atom, acc, a_register_mma_fragment, b_register_mma_fragment, acc
                )
                fx.rocdl.sched_barrier(0)
                if fx.const_expr(p + 1 < BK // 32):
                    fetch(2 * p + 2, a_mma_destination, b_mma_destination)
                fx.gemm(
                    atom, acc, a_register_next_fragment, b_register_next_fragment, acc
                )
                if fx.const_expr(p + 1 < BK // 32):
                    fx.rocdl.sched_barrier(0)
        else:
            for p in fx.range_constexpr(BK // 32):
                fetch(2 * p, a_mma_destination, b_mma_destination)
                fetch(2 * p + 1, a_next_destination, b_next_destination)
                fx.rocdl.sched_barrier(0)
                fx.gemm(
                    atom, acc, a_register_mma_fragment, b_register_mma_fragment, acc
                )
                fx.gemm(
                    atom, acc, a_register_next_fragment, b_register_next_fragment, acc
                )

    prefetch(0)
    publish(a_lds_destination, b_lds_destination)
    if fx.const_expr(STAGES == 1):
        for step in range(k // BK - 1):
            prefetch(step + 1)
            compute(a_lds_block_tiles, b_lds_block_tiles)
            sync()
            publish(a_lds_destination, b_lds_destination)
        compute(a_lds_block_tiles, b_lds_block_tiles)
    else:
        a_lds_next_view = fx.slice(a_lds_all, (1, None, None))
        b_lds_next_view = fx.slice(b_lds_all, (1, None, None))
        a_second = copy_plan(write).partition_D(a_lds_next_view)
        b_second = copy_plan(write).partition_D(b_lds_next_view)
        a_next_tiles = fx.flat_divide(a_lds_next_view, (BM, 16))
        b_next_tiles = fx.flat_divide(b_lds_next_view, (BN, 16))
        for step in range(k // (2 * BK) - 1):
            prefetch(step * 2 + 1)
            compute(a_lds_block_tiles, b_lds_block_tiles)
            publish(a_second, b_second)
            prefetch(step * 2 + 2)
            compute(a_next_tiles, b_next_tiles)
            publish(a_lds_destination, b_lds_destination)
        prefetch(k // BK - 1)
        compute(a_lds_block_tiles, b_lds_block_tiles)
        publish(a_second, b_second)
        compute(a_next_tiles, b_next_tiles)
    c_register_fragment = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        c_register_fragment[slot] = acc[slot].to(fx.BFloat16)
    # N can end halfway through the last tile on a TP2 shard.
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
    c_global_copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    src = c_global_copy.retile(c_register_fragment)
    dst = c_global_copy.partition_D(c_global_block_view)
    if fx.const_expr(GUARD_N):
        indices = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
        )
        tiles = fx.flat_divide(indices, (BM, BN))
        coords = c_global_copy.partition_D(fx.slice(tiles, (None, None, row, block)))
        if block < n // BN:
            fx.copy(store, src, dst)
        else:
            values = fx.size(coords.shape[0]).to_py_value()
            rows = fx.size(coords.shape[1]).to_py_value()
            cols = fx.size(coords.shape[2]).to_py_value()
            pred = fx.make_rmem_tensor(
                fx.make_layout(
                    ((1, values), rows, cols), ((0, 1), values, values * rows)
                ),
                fx.Boolean,
            )
            for z in fx.range_constexpr(cols):
                for y in fx.range_constexpr(rows):
                    for x in fx.range_constexpr(values):
                        pred[(x, y, z)] = fx.get_scalar(coords[(x, y, z)][1]) < n
            fx.copy(store, src, dst, pred=pred)
    else:
        fx.copy(store, src, dst)


@flyc.jit
def _launch_projection(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    ORDER: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    STAGES: fx.Constexpr,
    GUARD_N: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    _projection(
        a,
        b,
        c,
        BM,
        BN,
        BK,
        ORDER,
        B_CACHE,
        PAD,
        WM,
        WN,
        GM,
        STAGES,
        GUARD_N,
    ).launch(
        grid=(fx.ceildiv(m, BM) * (fx.ceildiv(n, BN)), 1, 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


def matmul_prefetch(a, b, config: PrefetchConfig):
    m, n, k = projection_shape(a, b)
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    wm, wn = config.waves_m, config.waves_n
    if (
        min(bm, bn, wm, wn) < 1
        or bm % (16 * wm)
        or bn % (16 * wn)
        or bm > 256
        or bn > 256
        or wm * wn > 16
        or not config.group_m
        or config.pad not in (-1, 0, 8, 16)
        or config.right_cache_modifier not in range(7)
        or config.stages not in (1, 2)
        or config.schedule not in (0, 1, 2)
    ):
        raise ValueError("Invalid prefetch geometry or schedule")
    if bk not in (32, 64, 128, 256, 512) or k % (config.stages * bk) or n % 32:
        raise ValueError("Use full K stages and a multiple of 32 output columns")
    threads = 32 * wm * wn
    rows = threads // (bk // 8)
    if (
        threads % (bk // 8)
        or bm % rows
        or bn % rows
        or 2 * config.stages * (bm + bn) * (bk + max(0, config.pad)) > 65536
    ):
        raise ValueError("Invalid cooperative copy or LDS footprint")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, bm, bn):
            x, w, _ = tensors
            tiles = (
                (len(x) + bm - 1) // bm
                if config.group_m > 0
                else (len(w) + bn - 1) // bn
            )
            group = min(abs(config.group_m), tiles)
            while tiles % group:
                group -= 1
            if config.group_m < 0:
                group = -group
            guard = int(len(w) % bn != 0)
            align_n = 32 if n % bn else bn & -bn
            constants = (
                bm,
                bn,
                bk,
                config.schedule,
                config.right_cache_modifier,
                config.pad,
                wm,
                wn,
                group,
                config.stages,
                guard,
            )
            execute(_launch_projection, tensors, constants, stream, align_n, bk)
    return out
