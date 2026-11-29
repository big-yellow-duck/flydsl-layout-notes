"""Test HipKittens-inspired fine instruction interleaving on gfx1151 WMMA.

All waves load and compute. This is an adaptation of the scheduling principle,
using gfx11 global->register->LDS copies rather than CDNA direct LDS DMA.
Run: pixi run python experiments/hipkittens-four-wave/kernel.py --check-only
"""

import argparse
import json
import runpy
from dataclasses import dataclass
from functools import lru_cache
from operator import floordiv
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, scf

from lesson_arithmetic import ceildiv


def staging_values(rows, columns, threads):
    for values in (8, 4, 2, 1):
        chunks = floordiv(columns, values)
        if columns % values or chunks > threads or threads % chunks:
            continue
        if rows % (floordiv(threads, chunks)) == 0:
            return values
    raise ValueError("Staging threads must own complete vectors")


@dataclass(frozen=True)
class Config:
    block_m: int = 16
    block_n: int = 64
    block_k: int = 64
    waves_m: int = 1
    waves_n: int = 4
    group_m: int = 1
    split_k: int = 4
    wave_groups: int = 1
    k_unroll: int = 1
    right_cache_modifier: int = 2
    schedule: str = "interleave"
    issue_group: int = 1
    compiler_fence: bool = True
    global_issue: str = "spread"

    @property
    def name(self):
        return f"m{self.block_m}n{self.block_n}k{self.block_k}_w{self.waves_m}x{self.waves_n}_{self.schedule}_lds1_gm{self.group_m}_sk{self.split_k}_wg{self.wave_groups}_u{self.k_unroll}_bc{self.right_cache_modifier}_ig{self.issue_group}_f{int(self.compiler_fence)}_{self.global_issue}"

    @property
    def compute_threads(self):
        return 32 * self.waves_m * self.waves_n

    @property
    def threads(self):
        return self.compute_threads * self.wave_groups

    @property
    def accumulator_values(self):
        return (
            8
            * (floordiv(self.block_m, 16 * self.waves_m))
            * (floordiv(self.block_n, 16 * self.waves_n))
        )

    @property
    def lds_bytes(self):
        return (
            2
            * self.wave_groups
            * (self.block_m * (self.block_k + 8) + self.block_k * self.block_n)
        )


def validate_config(config, shape=(16, 1024, 8192)):
    bm, bn, bk = config.block_m, config.block_n, config.block_k
    if any(value <= 0 for value in (bm, bn, bk)):
        raise ValueError("Block dimensions must be positive")
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("Shape must contain positive M,N,K")
    if any(size % tile for size, tile in zip(shape, (bm, bn, bk), strict=True)):
        raise ValueError("Shape must contain complete block tiles")
    if config.split_k not in (1, 2, 4):
        raise ValueError("split_k must be 1, 2, or 4")
    if shape[2] % (bk * config.split_k):
        raise ValueError("K must contain complete, equal split-K partitions")
    if (
        config.waves_m < 1
        or config.waves_n < 1
        or config.threads not in (32, 64, 128, 256)
    ):
        raise ValueError("Use one, two, four, or eight wave32 groups")
    if bm % (16 * config.waves_m) or bn % (16 * config.waves_n) or bk % 16:
        raise ValueError("Block tile must contain whole WMMA groups and K fragments")
    if config.wave_groups not in (1, 2, 4, 8):
        raise ValueError("wave_groups must be 1, 2, 4, or 8")
    if config.wave_groups > 1 and config.compute_threads != 32:
        raise ValueError("Independent groups each contain exactly one wave32")
    if config.k_unroll not in (1, 2, 4, 8, 16):
        raise ValueError("k_unroll must be 1, 2, 4, 8, or 16")
    if config.right_cache_modifier not in (0, 2):
        raise ValueError("Use the measured gfx11 B cache modifiers 0 or 2")
    logical_blocks = (floordiv(shape[0], bm)) * (floordiv(shape[1], bn)) * config.split_k
    if logical_blocks % config.wave_groups:
        raise ValueError("Logical blocks must form complete independent wave groups")
    staging_values(bm, bk, config.compute_threads)
    staging_values(bk, bn, config.compute_threads)
    if config.schedule not in ("bulk", "interleave"):
        raise ValueError("Use bulk or interleave schedule")
    if config.issue_group not in (1, 2, 4):
        raise ValueError("Use one, two, or four WMMA atoms per issue group")
    if config.global_issue not in ("front", "spread"):
        raise ValueError("Use front or spread global issue")
    if config.group_m < 1:
        raise ValueError("group_m must be positive")
    tile_rows = floordiv(shape[0], bm)
    if tile_rows % min(config.group_m, tile_rows):
        raise ValueError("group_m must form complete output tile row groups")
    if config.lds_bytes > 65536:
        raise ValueError("LDS allocation exceeds this lesson's 64 KiB limit")
    return config


@lru_cache(None)
def build(config):
    """Create one native specialization; compilation is lazy on its first launch."""
    validate_config(
        config,
        (
            config.block_m,
            config.block_n * config.wave_groups,
            config.block_k * config.split_k,
        ),
    )
    BLOCK_M, BLOCK_N, BLOCK_K = config.block_m, config.block_n, config.block_k
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    WAVES_M, WAVES_N = config.waves_m, config.waves_n
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * config.wave_groups
    WAVE_GROUPS = config.wave_groups
    K_UNROLL = config.k_unroll
    RIGHT_CACHE_MODIFIER = config.right_cache_modifier
    ACCUMULATOR_VALUES = 8 * (floordiv(BLOCK_M, 16 * WAVES_M)) * (floordiv(BLOCK_N, 16 * WAVES_N))
    LEFT_VALUES = staging_values(BLOCK_M, BLOCK_K, THREADS_PER_GROUP)
    RIGHT_VALUES = staging_values(BLOCK_K, BLOCK_N, THREADS_PER_GROUP)
    LEFT_CHUNKS = floordiv(BLOCK_M * BLOCK_K, THREADS_PER_GROUP * LEFT_VALUES)
    RIGHT_CHUNKS = floordiv(BLOCK_K * BLOCK_N, THREADS_PER_GROUP * RIGHT_VALUES)
    REPEATS_M, REPEATS_N = floordiv(BLOCK_M, 16 * WAVES_M), floordiv(BLOCK_N, 16 * WAVES_N)
    ATOMS = (floordiv(BLOCK_K, MMA_K)) * REPEATS_M * REPEATS_N
    ISSUE_GROUP, FENCE = config.issue_group, config.compiler_fence
    ISSUE_GROUPS = ceildiv(ATOMS, ISSUE_GROUP)
    SCHEDULE = config.schedule
    GLOBAL_ISSUE = config.global_issue
    GROUP_M = config.group_m
    SPLIT_K = config.split_k

    @fx.struct
    class SharedStorage:
        # Retain stage 06's measured padded A layout and packed B layout.
        a: fx.Array[fx.BFloat16, WAVE_GROUPS * BLOCK_M * (BLOCK_K + 8), 16]
        b: fx.Array[fx.BFloat16, WAVE_GROUPS * BLOCK_K * BLOCK_N, 16]

    @flyc.kernel
    def exercise_kernel(
        a: fx.Tensor,
        b: fx.Tensor,
        c: fx.Tensor,
        partials: fx.Tensor,
        counters: fx.Tensor,
        m: fx.Constexpr,
        n: fx.Constexpr,
        k: fx.Constexpr,
    ):
        # Map each physical block's independent wave to one logical block.
        wave_group = floordiv(fx.thread_idx.x, THREADS_PER_GROUP)
        compute_thread_id = fx.thread_idx.x % THREADS_PER_GROUP
        logical_block_id = fx.block_idx.x * WAVE_GROUPS + wave_group
        lds_address_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        barrier_scope = (
            gpu.BarrierScope.Subgroup if WAVE_GROUPS > 1 else gpu.BarrierScope.Workgroup
        )

        def lds_barrier():
            # LDS-only ordering; global split-K publication keeps its agent atomics.
            fx.barrier(address_spaces=lds_address_spaces, scope=barrier_scope)

        # 1. Buffer resources retain the existing row-major matrix layouts.
        a_buffer = fx.rocdl.make_buffer_tensor(a)
        b_buffer = fx.rocdl.make_buffer_tensor(b)
        c_buffer = fx.rocdl.make_buffer_tensor(c)
        a_global_view = fx.make_view(
            fx.get_iter(a_buffer),
            fx.make_layout((m, k), (k, 1)),
        )
        b_global_view = fx.make_view(
            fx.get_iter(b_buffer),
            fx.make_layout((k, n), (n, 1)),
        )
        c_global_view = fx.make_view(
            fx.get_iter(c_buffer),
            fx.make_layout((m, n), (n, 1)),
        )
        # Keep the grouped strategy; express block selection with native layouts.
        tiles_m = floordiv(m, BLOCK_M)
        tiles_n = floordiv(n, BLOCK_N)
        split_block_layout = fx.make_layout((SPLIT_K, tiles_m * tiles_n), (1, SPLIT_K))
        split_block_coords = fx.idx2crd(logical_block_id, split_block_layout)
        split_id = fx.get_scalar(split_block_coords[0])
        flat_block_id = fx.get_scalar(split_block_coords[1])
        group_width = min(GROUP_M, tiles_m)
        block_tile_order = fx.make_layout(
            (group_width, tiles_n, floordiv(tiles_m, group_width)),
            (tiles_n, 1, group_width * tiles_n),
        )
        output_tile_offset = fx.crd2idx(flat_block_id, block_tile_order)
        output_tile_layout = fx.make_layout((tiles_m, tiles_n), (tiles_n, 1))
        output_tile_coords = fx.idx2crd(output_tile_offset, output_tile_layout)
        block_row = fx.get_scalar(output_tile_coords[0])
        block_col = fx.get_scalar(output_tile_coords[1])

        # 2. Group neighboring blocks along M to share B tiles in cache.
        a_tiled_view = fx.flat_divide(a_global_view, (BLOCK_M, BLOCK_K))
        b_tiled_view = fx.flat_divide(b_global_view, (BLOCK_K, BLOCK_N))
        c_tiled_view = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
        c_block_view = fx.slice(c_tiled_view, (None, None, block_row, block_col))

        # 3. Keep one padded A tile and one packed B tile in LDS.
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_lds_view = lds.a.view(
            fx.make_layout((BLOCK_M, BLOCK_K), (BLOCK_K + 8, 1))
        )
        b_lds_view = lds.b.view(
            fx.make_layout((BLOCK_K, BLOCK_N), (BLOCK_N, 1))
        )

        # Each independent group has disjoint LDS storage for its own tile.
        a_lds_view = fx.make_view(
            fx.get_iter(a_lds_view) + wave_group * BLOCK_M * (BLOCK_K + 8),
            a_lds_view.layout,
        )
        b_lds_view = fx.make_view(
            fx.get_iter(b_lds_view) + wave_group * BLOCK_K * BLOCK_N,
            b_lds_view.layout,
        )

        # 4. Derive each operand's staging geometry from its contiguous extent.
        a_store_atom = fx.make_copy_atom(
            fx.UniversalCopy(16 * LEFT_VALUES), fx.BFloat16
        )
        b_store_atom = fx.make_copy_atom(
            fx.UniversalCopy(16 * RIGHT_VALUES), fx.BFloat16
        )
        a_gmem_load = fx.make_copy_atom(
            fx.rocdl.BufferCopy(16 * LEFT_VALUES), fx.BFloat16
        )
        b_gmem_load = fx.make_copy_atom(
            fx.rocdl.BufferCopy(16 * RIGHT_VALUES, RIGHT_CACHE_MODIFIER), fx.BFloat16
        )
        a_copy_threads = fx.make_ordered_layout(
            (
                floordiv(THREADS_PER_GROUP, floordiv(BLOCK_K, LEFT_VALUES)),
                floordiv(BLOCK_K, LEFT_VALUES),
            ),
            (1, 0),
        )
        b_copy_threads = fx.make_ordered_layout(
            (
                floordiv(THREADS_PER_GROUP, floordiv(BLOCK_N, RIGHT_VALUES)),
                floordiv(BLOCK_N, RIGHT_VALUES),
            ),
            (1, 0),
        )
        a_copy_tile, a_copy_tv = fx.make_layout_tv(
            a_copy_threads, fx.make_ordered_layout((1, LEFT_VALUES), (1, 0))
        )
        b_copy_tile, b_copy_tv = fx.make_layout_tv(
            b_copy_threads, fx.make_ordered_layout((1, RIGHT_VALUES), (1, 0))
        )
        a_thread_copy = fx.make_tiled_copy(
            a_store_atom, a_copy_tv, a_copy_tile
        ).get_slice(compute_thread_id)
        b_thread_copy = fx.make_tiled_copy(
            b_store_atom, b_copy_tv, b_copy_tile
        ).get_slice(compute_thread_id)
        a_gmem2lds_destination = a_thread_copy.partition_D(a_lds_view)
        b_gmem2lds_destination = b_thread_copy.partition_D(b_lds_view)
        a_fragment = fx.make_fragment_like(a_gmem2lds_destination)
        b_fragment = fx.make_fragment_like(b_gmem2lds_destination)

        # create tiled view ready for mma to consume
        a_lds_tiled = fx.flat_divide(a_lds_view, (BLOCK_M, MMA_K))
        b_lds_tranposed_view = fx.make_view(
            fx.get_iter(b_lds_view),
            fx.make_layout((BLOCK_N, BLOCK_K), (1, BLOCK_N)),
        )
        b_lds_transposed_tiled = fx.flat_divide(
            b_lds_tranposed_view, (BLOCK_N, MMA_K)
        )

        # setup initial views
        a_lds_initial_view = fx.slice(a_lds_tiled, (None, None, 0, 0))
        b_lds_transposed_initial_view = fx.slice(
            b_lds_transposed_tiled, (None, None, 0, 0)
        )
        # setup mma
        mma_atom = fx.make_mma_atom(
            fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, fx.BFloat16, fx.Float32)
        )
        mma = fx.make_tiled_mma(
            mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
        )

        thread_mma = mma.thr_slice(compute_thread_id)
        c_accum = thread_mma.make_fragment_C(c_block_view)
        c_accum.fill(0)

        # lds to register copies using mma compatible plans
        copy_16b = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
        a_lds2reg_copy_plan = fx.make_tiled_copy_A(copy_16b, mma)
        b_lds2reg_copy_plan = fx.make_tiled_copy_B(copy_16b, mma)

        a_lds2reg_thread_copy = a_lds2reg_copy_plan.get_slice(compute_thread_id)
        b_lds2reg_thread_copy = b_lds2reg_copy_plan.get_slice(compute_thread_id)

        a_r_tile = thread_mma.make_fragment_A(a_lds_initial_view)
        b_r_tile = thread_mma.make_fragment_B(b_lds_transposed_initial_view)

        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)
        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

        def create_gmem2lds_sources(a_block_view, b_block_view):
            return (
                a_thread_copy.partition_S(a_block_view),
                b_thread_copy.partition_S(b_block_view),
            )

        def gmem2reg_load_tile(tile_k):
            a_block_view = fx.slice(a_tiled_view, (None, None, block_row, tile_k))
            b_block_view = fx.slice(
                b_tiled_view, (None, None, tile_k, block_col)
            )
            a_lds_source, b_lds_source = create_gmem2lds_sources(
                a_block_view, b_block_view
            )
            fx.copy(a_gmem_load, a_lds_source, a_fragment)
            fx.copy(b_gmem_load, b_lds_source, b_fragment)

        def reg2lds_copy_tile():
            fx.copy(a_store_atom, a_fragment, a_gmem2lds_destination)
            fx.copy(b_store_atom, b_fragment, b_gmem2lds_destination)
            lds_barrier()

        def compute_lds():
            for inner_k in fx.range_constexpr(floordiv(BLOCK_K, MMA_K)):
                a_mma_view = fx.slice(a_lds_tiled, (None, None, 0, inner_k))
                b_mma_view = fx.slice(
                    b_lds_transposed_tiled, (None, None, 0, inner_k)
                )
                a_r_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
                b_r_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
                fx.copy(copy_16b, a_r_source, a_r_destination)
                fx.copy(copy_16b, b_r_source, b_r_destination)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

        def compute_interleaved(next_tile_k, has_next):
            if has_next and GLOBAL_ISSUE == "front":
                gmem2reg_load_tile(next_tile_k)
            # Group a native partition into complete copy vectors, preserving its layout.
            a_block_view = fx.slice(
                a_tiled_view, (None, None, block_row, next_tile_k)
            )
            b_block_view = fx.slice(
                b_tiled_view, (None, None, next_tile_k, block_col)
            )
            a_source = a_thread_copy.partition_S(a_block_view)
            b_source = b_thread_copy.partition_S(b_block_view)
            a_vectors = fx.flat_divide(
                fx.group(a_source, 0, fx.rank(a_source)), (LEFT_VALUES,)
            )
            b_vectors = fx.flat_divide(
                fx.group(b_source, 0, fx.rank(b_source)), (RIGHT_VALUES,)
            )
            a_targets = fx.flat_divide(
                fx.group(a_fragment, 0, fx.rank(a_fragment)), (LEFT_VALUES,)
            )
            b_targets = fx.flat_divide(
                fx.group(b_fragment, 0, fx.rank(b_fragment)),
                (RIGHT_VALUES,),
            )
            for inner_k in fx.range_constexpr(floordiv(BLOCK_K, MMA_K)):
                a_mma_view = fx.slice(a_lds_tiled, (None, None, 0, inner_k))
                b_mma_view = fx.slice(
                    b_lds_transposed_tiled, (None, None, 0, inner_k)
                )
                a_operand_source = a_lds2reg_thread_copy.partition_S(
                    a_mma_view
                )
                b_operand_source = b_lds2reg_thread_copy.partition_S(
                    b_mma_view
                )
                # N-major traversal loads each A/B fragment once and retains its reuse.
                for nt in fx.range_constexpr(REPEATS_N):
                    for mt in fx.range_constexpr(REPEATS_M):
                        atom_index = (
                            inner_k * REPEATS_M * REPEATS_N + nt * REPEATS_M + mt
                        )
                        if (
                            has_next
                            and GLOBAL_ISSUE == "spread"
                            and atom_index % ISSUE_GROUP == 0
                        ):
                            if FENCE:
                                fx.rocdl.sched_barrier(0)
                            issue_index = floordiv(atom_index, ISSUE_GROUP)
                            first = (
                                floordiv((LEFT_CHUNKS + RIGHT_CHUNKS)
                                * issue_index, ISSUE_GROUPS)
                            )
                            last = (
                                floordiv((LEFT_CHUNKS + RIGHT_CHUNKS)
                                * (issue_index + 1), ISSUE_GROUPS)
                            )
                            for chunk in fx.range_constexpr(first, last):
                                if chunk < LEFT_CHUNKS:
                                    fx.copy(
                                        a_gmem_load,
                                        fx.slice(a_vectors, (None, chunk)),
                                        fx.slice(a_targets, (None, chunk)),
                                    )
                                else:
                                    fx.copy(
                                        b_gmem_load,
                                        fx.slice(
                                            b_vectors, (None, chunk - LEFT_CHUNKS)
                                        ),
                                        fx.slice(
                                            b_targets, (None, chunk - LEFT_CHUNKS)
                                        ),
                                    )
                            if FENCE:
                                fx.rocdl.sched_barrier(0)
                        if nt == 0:
                            fx.copy(
                                copy_16b,
                                fx.slice(a_operand_source, (None, mt, 0)),
                                fx.slice(a_r_destination, (None, mt, 0)),
                            )
                        if mt == 0:
                            fx.copy(
                                copy_16b,
                                fx.slice(b_operand_source, (None, nt, 0)),
                                fx.slice(b_r_destination, (None, nt, 0)),
                            )
                        if FENCE:
                            fx.rocdl.sched_barrier(0)
                        atom_accumulator = fx.slice(c_accum, (None, mt, nt))
                        fx.gemm(
                            mma_atom,
                            atom_accumulator,
                            fx.slice(a_r_tile, (None, mt, 0)),
                            fx.slice(b_r_tile, (None, nt, 0)),
                            atom_accumulator,
                        )
                        if FENCE:
                            fx.rocdl.sched_barrier(0)

        # 6. Interleave next-tile input vectors with single WMMA atoms.

        # Prologue: make tile 0 visible in LDS before any consumer reads it.
        tiles_per_split = floordiv(k, BLOCK_K * SPLIT_K)
        initial_tile_k = split_id * tiles_per_split
        gmem2reg_load_tile(initial_tile_k)
        reg2lds_copy_tile()
        # Steady state: prefetch next globals into private registers, consume LDS,
        # protect current readers, then publish the next tile into the same LDS.
        for group_k in range(floordiv(tiles_per_split - 1, K_UNROLL)):
            for step in fx.range_constexpr(K_UNROLL):
                next_tile_k = initial_tile_k + group_k * K_UNROLL + step + 1
                if SCHEDULE == "interleave":
                    compute_interleaved(next_tile_k, True)
                else:
                    gmem2reg_load_tile(next_tile_k)
                    compute_lds()
                lds_barrier()
                reg2lds_copy_tile()
        for tail in fx.range_constexpr((tiles_per_split - 1) % K_UNROLL):
            next_tile_k = (
                initial_tile_k
                + (floordiv(tiles_per_split - 1, K_UNROLL)) * K_UNROLL
                + tail
                + 1
            )
            if SCHEDULE == "interleave":
                compute_interleaved(next_tile_k, True)
            else:
                gmem2reg_load_tile(next_tile_k)
                compute_lds()
            lds_barrier()
            reg2lds_copy_tile()
        # Drain: the final tile is already in LDS; do not read a nonexistent next tile.
        if SCHEDULE == "interleave":
            compute_interleaved(initial_tile_k, False)
        else:
            compute_lds()
        lds_barrier()

        def store_output():
            c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
            for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                c_registers[slot] = c_accum[slot].to(fx.BFloat16)
            # Replace stage 04's one-thread output plan with the collective C plan.
            gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
            reg2gmem_copy_plan = fx.make_tiled_copy_C(gmem_store_16b, mma)
            reg2gmem_thread_copy = reg2gmem_copy_plan.get_slice(compute_thread_id)
            reg2gmem_source = reg2gmem_thread_copy.retile(c_registers)
            reg2gmem_dest = reg2gmem_thread_copy.partition_D(c_block_view)
            fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)

        if SPLIT_K == 1:
            store_output()
        else:
            # 7. Each thread publishes its FP32 slots to a distinct split plane.
            tile_values = BLOCK_M * BLOCK_N
            thread_offset = compute_thread_id * ACCUMULATOR_VALUES
            partial_offset = (
                flat_block_id * SPLIT_K + split_id
            ) * tile_values + thread_offset
            partial_view = fx.make_view(
                fx.get_iter(partials) + partial_offset, c_accum.layout
            )
            copy_128b_f32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
            fx.copy(copy_128b_f32, c_accum, partial_view)

            # One counter per (output tile, thread), shared by its split-K peers.
            # AcqRel publishes this thread's stores and acquires all earlier arrivals.
            counter_ptr = (
                fx.get_iter(counters)
                + flat_block_id * THREADS_PER_GROUP
                + compute_thread_id
            )
            arrived = fx.atomic_add(
                counter_ptr,
                1,
                ordering=fx.AtomicOrdering.AcqRel,
                syncscope=fx.rocdl.SyncScope.Agent,
            )
            last_arrival = arrived == SPLIT_K - 1
            finalizer = scf.IfOp(last_arrival.ir_value(), [], has_else=False)
            with ir.InsertionPoint(finalizer.then_block):
                # No polling: only the last thread for these output slots reduces.
                c_accum.fill(0)
                partial_registers = fx.make_fragment_like(c_accum)
                for part in fx.range_constexpr(SPLIT_K):
                    source_offset = (
                        flat_block_id * SPLIT_K + part
                    ) * tile_values + thread_offset
                    partial_source = fx.make_view(
                        fx.get_iter(partials) + source_offset, c_accum.layout
                    )
                    fx.copy(copy_128b_f32, partial_source, partial_registers)
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        c_accum[slot] = c_accum[slot] + partial_registers[slot]
                store_output()
                # Same-stream launches can reuse the workspace without a clear kernel.
                fx.generic_store(
                    counter_ptr,
                    fx.Int32(0),
                    memory_order=fx.AtomicOrdering.Release,
                    syncscope=fx.rocdl.SyncScope.Agent,
                )
                scf.yield_([])

    @flyc.jit
    def run(
        a: fx.Tensor,
        b: fx.Tensor,
        out: fx.Tensor,
        partials: fx.Tensor,
        counters: fx.Tensor,
        m: fx.Constexpr,
        n: fx.Constexpr,
        k: fx.Constexpr,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 -- native stream default
    ):
        exercise_kernel(a, b, out, partials, counters, m, n, k).launch(
            grid=(
                floordiv(
                    floordiv(m, BLOCK_M) * floordiv(n, BLOCK_N) * SPLIT_K,
                    WAVE_GROUPS,
                ),
                1,
                1,
            ),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    return run


SHAPES = ((16, 1024, 8192), (32, 1024, 8192), (16, 4096, 8192))
CONFIGS_BY_SHAPE = {
    (16, 1024, 8192): Config(
        block_m=16,
        block_n=128,
        block_k=64,
        waves_m=1,
        waves_n=4,
        group_m=1,
        split_k=4,
        wave_groups=1,
        k_unroll=1,
        right_cache_modifier=2,
        schedule="interleave",
        issue_group=1,
        compiler_fence=True,
        global_issue="front",
    ),
    (32, 1024, 8192): Config(
        block_m=32,
        block_n=128,
        block_k=128,
        waves_m=1,
        waves_n=4,
        group_m=1,
        split_k=4,
        wave_groups=1,
        k_unroll=1,
        right_cache_modifier=2,
        schedule="interleave",
        issue_group=1,
        compiler_fence=False,
        global_issue="front",
    ),
    (16, 4096, 8192): Config(
        block_m=16,
        block_n=64,
        block_k=16,
        waves_m=1,
        waves_n=1,
        group_m=1,
        split_k=1,
        wave_groups=4,
        k_unroll=4,
        right_cache_modifier=2,
        schedule="interleave",
        issue_group=1,
        compiler_fence=False,
        global_issue="front",
    ),
}


def make_workspace(config, shape):
    """Allocate once; only counters need initialization. Reuse on one stream."""
    validate_config(config, shape)
    m, n, _ = shape
    tiles = (floordiv(m, config.block_m)) * (floordiv(n, config.block_n))
    partial_count = tiles * config.split_k * config.block_m * config.block_n
    counter_count = tiles * config.compute_threads
    partial_storage = torch.full(
        (partial_count + 16,), -777, dtype=torch.float32, device="cuda"
    )
    counter_storage = torch.zeros(
        (counter_count + 16,), dtype=torch.int32, device="cuda"
    )
    counter_storage[-16:] = -123
    return partial_storage, counter_storage


def launch_for(config, shape):
    run = build(config)
    partial_storage, counter_storage = make_workspace(config, shape)

    def launch(a, b, c, stream=None):
        stream_arg = fx.Stream(None) if stream is None else fx.Stream(stream)
        run(
            a,
            b,
            c,
            partial_storage[:-16],
            counter_storage[:-16],
            *shape,
            stream_arg,
        )

    launch.workspace = (partial_storage, counter_storage)
    return launch


def check_workspace(launch):
    partial_storage, counter_storage = launch.workspace
    assert torch.all(partial_storage[-16:] == -777).item(), "Partial sentinel changed"
    assert torch.all(counter_storage[:-16] == 0).item(), "Arrival counters not reset"
    assert torch.all(counter_storage[-16:] == -123).item(), "Counter sentinel changed"


def check_boundaries(config):
    """Trace every split's partials through one, two, and three local K tiles."""
    checked = []
    for tiles_per_split in sorted(
        {1, 2, 3, config.k_unroll, config.k_unroll + 1, config.k_unroll + 2}
    ):
        m, n = config.block_m, config.block_n * config.wave_groups
        k = config.block_k * config.split_k * tiles_per_split
        tile_ids = floordiv(torch.arange(k), config.block_k)
        split_ids = floordiv(tile_ids, tiles_per_split)
        tags = (split_ids + 1) * 2 ** (tile_ids % tiles_per_split)
        a = tags.to(torch.bfloat16).expand(m, k).contiguous().cuda()
        b = torch.ones((k, n), dtype=torch.bfloat16, device="cuda")
        storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
        c = storage[:-16].view(m, n)
        c.fill_(float("nan"))
        launch = launch_for(config, (m, n, k))
        launch(a, b, c)
        torch.cuda.synchronize()
        partials = [
            config.block_k * (part + 1) * (2**tiles_per_split - 1)
            for part in range(config.split_k)
        ]
        expected = torch.full((m, n), sum(partials), dtype=torch.bfloat16)
        torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)
        if config.split_k > 1:
            actual_partials = (
                launch.workspace[0][:-16]
                .view(config.wave_groups, config.split_k, -1)
                .cpu()
            )
            for part, expected_partial in enumerate(partials):
                torch.testing.assert_close(
                    actual_partials[:, part],
                    torch.full_like(actual_partials[:, part], expected_partial),
                    rtol=0,
                    atol=0,
                )
        check_workspace(launch)
        assert torch.all(storage[-16:] == -99).item(), (
            "Boundary output sentinel changed"
        )
        checked.append(
            {
                "tiles_per_split": tiles_per_split,
                "partial_values": partials,
                "sum_before_bf16": sum(partials),
            }
        )
    return checked


def solve(config=None, shape=SHAPES[1], seed=13):
    shape = tuple(shape)
    config = CONFIGS_BY_SHAPE[shape] if config is None else config
    validate_config(config, shape)
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1152"):
        raise RuntimeError(f"This lesson supports gfx1151/gfx1152; detected {arch}")
    m, n, k = shape
    launch = launch_for(config, shape)
    generator = torch.Generator().manual_seed(seed)
    boundaries = check_boundaries(config)
    first_four = None
    for pattern in ("trace", "random"):
        if pattern == "trace":
            a_cpu = ((torch.arange(m * k).reshape(m, k) % 5) - 2).to(torch.bfloat16)
            b_cpu = ((torch.arange(k * n).reshape(k, n) % 7) - 3).to(torch.bfloat16)
        else:
            a_cpu = torch.randn(m, k, generator=generator).to(torch.bfloat16)
            b_cpu = torch.randn(k, n, generator=generator).to(torch.bfloat16)
        a, b = a_cpu.cuda(), b_cpu.cuda()
        storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
        c = storage[:-16].view(m, n)
        expected = (a_cpu.float() @ b_cpu.float()).to(torch.bfloat16)
        for sign in (1, -1, 1):
            # Change inputs and poison output between reuses of the SAME workspace.
            a.copy_(a_cpu * sign)
            c.fill_(float("nan"))
            launch(a, b, c)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                c.cpu(),
                expected * sign,
                rtol=0 if pattern == "trace" else 0.016,
                atol=0.001 if pattern == "trace" else 0.03125,
            )
            assert torch.all(storage[-16:] == -99).item(), "Output sentinel changed"
            check_workspace(launch)
        if pattern == "trace":
            first_four = c[0, :4].cpu().tolist()
    return {
        "shape_MNK": shape,
        "config": config.name,
        "first_four": first_four,
        "patterns": 2,
        "workspace_reuses_per_pattern": 3,
        "split_boundaries": boundaries,
    }


def main():
    torch.set_num_threads(1)
    if globals().get("_COURSE_CHECK_ONLY", False):
        from dataclasses import replace

        for shape, config in CONFIGS_BY_SHAPE.items():
            for split_k in (1, 2, 4):
                print(
                    "Exercise passed:",
                    solve(replace(config, split_k=split_k), shape),
                    flush=True,
                )
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, default=SHAPES[1])
    parser.add_argument("--split-k", type=int, choices=(1, 2, 4), default=None)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--timing", choices=("graph-host", "direct-host"), default="graph-host"
    )
    args = parser.parse_args()
    shape = tuple(args.shape)
    if shape not in CONFIGS_BY_SHAPE:
        parser.error("Choose a supported skinny shape")
    config = CONFIGS_BY_SHAPE[shape]
    if args.split_k is not None:
        from dataclasses import replace

        config = replace(config, split_k=args.split_k)
    try:
        print("Exercise passed:", solve(config, shape), flush=True)
        if not args.check_only:
            benchmark = runpy.run_path(str(Path(__file__).with_name("benchmark.py")))
            report = benchmark["compare"](
                config, shape, args.timing, launch_factory=launch_for
            )
            print(
                json.dumps(
                    {
                        "timing": args.timing,
                        "shape_MNK": shape,
                        "graph_metadata": report["graph_metadata"],
                        "scope": "warm inputs, preallocated output/workspace, initialization excluded",
                    }
                )
            )
            for name, key in ((config.name, "kernel_ms"), ("torch.matmul", "torch_ms")):
                elapsed = report[key]
                print(
                    json.dumps(
                        {
                            "name": name,
                            "ms": elapsed,
                            "effective_TFLOP_s": 2
                            * shape[0]
                            * shape[1]
                            * shape[2]
                            / (elapsed * 1e9),
                        }
                    )
                )
            print(json.dumps({"paired_native_torch_ratio": report["paired_ratio"]}))
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None


if __name__ == "__main__":
    main()
