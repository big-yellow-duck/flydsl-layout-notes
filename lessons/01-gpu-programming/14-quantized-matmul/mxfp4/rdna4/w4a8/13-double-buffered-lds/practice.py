# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
# Adapted for the RDNA 4 MXFP4 lessons from ROCm/FlyDSL PR 1374 (0556505).

"""Prepare lane-packed MXFP4 weights and multiply them with a prefetched RDNA 4 WMMA kernel."""

import ctypes
import math
from dataclasses import dataclass
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf
from flydsl.expr import const_expr
from flydsl.expr.typing import Vector as Vec
from torch.nn.functional import pad


@dataclass(frozen=True)
class LaneWeights:
    words: torch.Tensor
    scales: torch.Tensor
    base: torch.Tensor
    n: int
    k: int
    folded: bool
    normal_only: bool


def prepare_lane_weights(packed, scales):
    if (
        packed.ndim != 2
        or scales.ndim != 2
        or packed.dtype != torch.uint8
        or scales.dtype != torch.uint8
    ):
        raise ValueError("expected uint8 checkpoint matrices [N,K/2] and [N,K/32]")
    n, half_k = packed.shape
    k = 2 * half_k
    if not n or not k or k % 32 or scales.shape != (n, k // 32):
        raise ValueError("each output channel needs complete K32 scale groups")
    if not packed.is_cuda or packed.device != scales.device or not torch.version.hip:
        raise ValueError("expected weights and scales on the same RDNA 4 device")
    if torch.cuda.get_device_properties(packed.device).gcnArchName.split(":")[
        0
    ] not in ("gfx1200", "gfx1201"):
        raise ValueError("expected an RDNA 4 GPU")
    npad = (n + 15) // 16 * 16
    data = pad(packed, (0, 0, 0, npad - n)).reshape(npad, k // 8, 4)
    # Place K0..3 in the four low nibbles and K4..7 in the four high nibbles.
    low = torch.stack(
        (data[..., 0] & 15, data[..., 0] >> 4, data[..., 1] & 15, data[..., 1] >> 4), -1
    )
    high = torch.stack(
        (data[..., 2] & 15, data[..., 2] >> 4, data[..., 3] & 15, data[..., 3] >> 4), -1
    )
    split_bytes = low | (high << 4)
    panels = split_bytes.view(npad // 16, 16, k // 16, 2, 4)
    lane_words = panels.permute(0, 2, 3, 1, 4)
    words = lane_words.contiguous().view(torch.int32).squeeze(-1)
    raw = pad(scales, (0, 0, 0, npad - n), value=127).int()
    base = (raw.amax(1) - 13).clamp_min(1)
    shift = raw - base[:, None]
    folded = bool(((raw < 255) & (shift >= -15)).all())
    normal_only = folded and bool((shift >= -13).all())
    # Bias the folded exponent by 15 so it fits in an unsigned byte.
    scale_bytes = (shift + 15 if folded else raw).byte()
    scale_tiles = scale_bytes.view(npad // 16, 16, k // 32).transpose(1, 2).contiguous()
    return LaneWeights(words, scale_tiles, base, n, k, folded, normal_only)


def tensor_load(tensor, coord, dtype, width=1, cache_modifier=0):
    """Copy a contiguous fragment at a logical tensor coordinate to registers."""
    if len(coord) == 1:
        coord = coord[0]
    offset = fx.Int32(fx.crd2idx(coord, tensor.layout).unpack())
    view = fx.make_view(fx.get_iter(tensor) + offset, fx.make_layout(width, 1))
    atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy(width * dtype.width, cache_modifier), dtype
    )
    result = fx.make_rmem_tensor(width, dtype)
    fx.copy(atom, view, result)
    value = Vec(result.load())
    return dtype(value[0]) if const_expr(width == 1) else value


def expand_nibbles(packed, t0, t1):
    """The custom MXFP4 operation: eight exact FP8 bytes from one packed word."""
    packed = fx.Uint32(packed)
    even = packed & 0x0F0F0F0F
    odd = packed.shrui(fx.Uint32(4)) & 0x0F0F0F0F
    # perm_b32 indexes the eight bytes of (t0, t1) with magnitude bits
    # 0..2; nibble bit 3 becomes the FP8 sign bit at bit 7.
    ev = fx.Uint32(fx.rocdl.perm_b32(t1, t0, even & 0x07070707)) | (
        (even & 0x08080808) << 4
    )
    od = fx.Uint32(fx.rocdl.perm_b32(t1, t0, odd & 0x07070707)) | (
        (odd & 0x08080808) << 4
    )
    return Vec.from_elements([ev, od], fx.Uint32)


def _magnitude_offset(shift):
    # Each E5M2 exponent starts at bit two of its byte.
    offset = shift * 0x04040404
    return offset


def magnitude_words(shift, normal_only):
    # Little-endian E5M2 lookup bytes for E2M1 magnitudes
    # [0, .5, 1, 1.5, 2, 3, 4, 6]. Exponent increments occupy bit 2,
    # hence the replicated 0x04 offsets. Explicit tables below handle
    # shifts that cross into E5M2 subnormal encodings.
    # Give code zero a temporary .5 encoding to prevent cross-byte borrow,
    # then clear byte zero after the independent exponent adjustments.
    shift = fx.Int32(shift)
    offset = _magnitude_offset(fx.Uint32(shift))
    lo = (fx.Uint32(0x3E3C3838) + offset) & fx.Uint32(0xFFFFFF00)
    hi = fx.Uint32(0x46444240) + offset
    if not normal_only:
        lo = (shift == -14).select(fx.Uint32(0x06040200), lo)
        hi = (shift == -14).select(fx.Uint32(0x0E0C0A08), hi)
        lo = (shift == -15).select(fx.Uint32(0x03020100), lo)
        hi = (shift == -15).select(fx.Uint32(0x0A080604), hi)
    return lo, hi


MX_BLOCK_K = 32


def _panel_axis_strides(repeats):
    wave_stride = 16 * repeats
    return (1, wave_stride, 16)


def _word_coordinates(word, tile_n):
    local_channel = word % tile_n
    word_in_row = word // tile_n
    return local_channel, word_in_row


def _operand_rows(rows, stage_k, padding, swizzle_rows):
    row_stride = stage_k + padding
    if swizzle_rows:
        # Logical row bits 0 and 2 exchange places in physical LDS.
        row_shape = (2, 2, 2, rows // 8)
        row_strides = (4 * row_stride, 2 * row_stride, row_stride, 8 * row_stride)
        return row_shape, row_strides, row_stride
    return rows, row_stride, row_stride


@dataclass(frozen=True)
class Config:
    group_tile_m: int = 16
    group_tile_n: int = 64
    stage_k: int = 64
    waves_per_group_m: int = 1
    waves_per_group_n: int = 2
    traversal_group_m: int = 1
    split_k: int = 4
    wave_groups_m: int = 1
    wave_groups_n: int = 1
    k_unroll: int = 8
    right_cache_modifier: int = 0
    left_cache_modifier: int = 0
    left_in_registers: bool = True
    right_in_registers: bool = False
    panel_waves: bool = False
    b_lds_layout: str = "padding"
    lds_buffers: int = 1

    def __post_init__(self):
        if type(self.lds_buffers) is not int or self.lds_buffers not in (1, 2):
            raise ValueError("lds_buffers must be 1 or 2")
        if self.b_lds_layout not in (
            "baseline",
            "padding",
            "padding_swizzle",
            "fragment",
        ):
            raise ValueError("unknown B LDS layout")

    @property
    def b_lds_padding(self):
        if self.b_lds_layout == "fragment":
            padding_per_row = self.stage_k // 16
            return padding_per_row
        return 0 if self.b_lds_layout == "baseline" else 8

    def lds_rows(self, rows):
        return _operand_rows(
            rows,
            self.stage_k,
            self.b_lds_padding,
            self.b_lds_layout == "padding_swizzle",
        )

    @property
    def wave_groups(self):
        return self.wave_groups_m * self.wave_groups_n

    @property
    def compute_threads(self):
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def threads(self):
        return self.compute_threads * self.wave_groups

    @property
    def accumulator_values(self):
        return (
            8
            * (self.group_tile_m // (16 * self.waves_per_group_m))
            * (self.group_tile_n // (16 * self.waves_per_group_n))
        )

    @property
    def lds_bytes(self):
        left_values = (
            0 if self.left_in_registers else self.group_tile_m * (self.stage_k + 8)
        )
        right_values = (
            0
            if self.right_in_registers
            else (self.stage_k + self.b_lds_padding) * self.group_tile_n
        )
        return self.lds_buffers * self.wave_groups * (left_values + right_values)


def validate_config(config, shape=(16, 1024, 8192)):
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    if any(value <= 0 for value in (bm, bn, bk)):
        raise ValueError("Group tile dimensions and stage_k must be positive")
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("Shape must contain positive M,N,K")
    if shape[2] % MX_BLOCK_K:
        raise ValueError("MXFP4 requires complete 32-weight groups along K")
    if config.split_k not in (1, 2, 4):
        raise ValueError("split_k must be 1, 2, or 4")
    if (
        config.waves_per_group_m < 1
        or config.waves_per_group_n < 1
        or config.threads not in (32, 64, 128, 256)
    ):
        raise ValueError("Use one, two, four, or eight wave32 waves per block")
    if (
        bm % (16 * config.waves_per_group_m)
        or bn % (16 * config.waves_per_group_n)
        or bk % 16
    ):
        raise ValueError(
            "Group tile and stage_k must contain whole WMMA tiles and K fragments"
        )
    if any(
        value not in (1, 2, 4, 8)
        for value in (config.wave_groups_m, config.wave_groups_n)
    ):
        raise ValueError("Each wave-group dimension must be 1, 2, 4, or 8")
    if config.wave_groups > 1 and config.compute_threads != 32:
        raise ValueError("Independent groups each contain exactly one wave32")
    if not 1 <= config.k_unroll <= 16:
        raise ValueError("k_unroll must be between 1 and 16")
    if config.right_cache_modifier not in range(
        8
    ) or config.left_cache_modifier not in range(8):
        raise ValueError("cache modifiers must fit three bits")
    if not config.left_in_registers:
        chunks_per_row = bk // 8
        if config.compute_threads % chunks_per_row:
            raise ValueError("A staging threads must cover whole K rows")
        if bm % (config.compute_threads // chunks_per_row):
            raise ValueError("Every A staging thread must own complete chunks")
    if not config.right_in_registers and (bn * bk // 8) % config.compute_threads:
        raise ValueError("Every B staging thread must own complete eight-weight words")
    if config.traversal_group_m < 1:
        raise ValueError("traversal_group_m must be positive")
    if config.lds_bytes > 65536:
        raise ValueError("LDS allocation exceeds this lesson's 64 KiB limit")
    return config


def _copy_valid_columns(atom, source, destination, coordinates, extent, width):
    """Guard the contiguous axis with one predicate per copy atom."""
    values = fx.size(coordinates.shape[0]).to_py_value()
    rest_rows = fx.size(coordinates.shape[1]).to_py_value()
    rest_columns = fx.size(coordinates.shape[2]).to_py_value()
    atoms = values // width
    # Each predicate guards a complete vector transfer.
    predicate = fx.make_rmem_tensor(
        fx.make_layout(
            ((1, atoms), rest_rows, rest_columns), ((0, 1), atoms, atoms * rest_rows)
        ),
        fx.Boolean,
    )
    for z in fx.range_constexpr(rest_columns):
        for y in fx.range_constexpr(rest_rows):
            for x in fx.range_constexpr(atoms):
                coordinate = coordinates[(x * width, y, z)]
                column = fx.get_scalar(coordinate[1])
                predicate[(x, y, z)] = column + width <= extent
    fx.copy(atom, source, destination, pred=predicate)


def _create_staging_views(
    a_group_global_view,
    GROUP_TILE_M,
    GROUP_TILE_N,
    STAGE_K,
    LEFT_IN_REGISTERS,
    WAVE_GROUPS_M,
    WAVE_GROUPS_N,
    group_row,
    group_col,
    RIGHT_IN_REGISTERS,
    A_ROW_LAYOUT,
    B_LDS_PLAN,
    b_dtype,
    fragment_lds,
    LDS_BUFFERS,
):
    operand_type = a_group_global_view.dtype
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    A_LDS_STRIDE, B_LDS_STRIDE = A_ROW_LAYOUT[2], B_LDS_PLAN[2]

    @fx.struct
    class BSharedStorage:
        b: fx.Array[
            b_dtype, LDS_BUFFERS * WAVE_GROUPS * B_LDS_STRIDE * GROUP_TILE_N, 16
        ]

    @fx.struct
    class ASharedStorage:
        a: fx.Array[
            operand_type, LDS_BUFFERS * WAVE_GROUPS * GROUP_TILE_M * A_LDS_STRIDE, 16
        ]

    @fx.struct
    class BothSharedStorage:
        a: fx.Array[
            operand_type, LDS_BUFFERS * WAVE_GROUPS * GROUP_TILE_M * A_LDS_STRIDE, 16
        ]
        b: fx.Array[
            b_dtype, LDS_BUFFERS * WAVE_GROUPS * B_LDS_STRIDE * GROUP_TILE_N, 16
        ]

    if fx.const_expr(not LEFT_IN_REGISTERS and not RIGHT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(BothSharedStorage).peek()
    elif fx.const_expr(not LEFT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(ASharedStorage).peek()
    elif fx.const_expr(not RIGHT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(BSharedStorage).peek()

    def operand_view(storage, rows, row_layout):
        row_shape, row_strides, row_stride = row_layout
        group_size = rows * row_stride
        tiles = storage.view(
            fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, row_shape, STAGE_K),
                (WAVE_GROUPS_N * group_size, group_size, row_strides, 1),
            ),
        )
        return fx.slice(tiles, (group_row, group_col, None, None))

    a_group_staging_view = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_staging_view = operand_view(lds.a, GROUP_TILE_M, A_ROW_LAYOUT)
    b_group_staging_view = None
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        if fx.const_expr(fragment_lds):
            nsteps = STAGE_K // 16
            tile = lds.b.view(
                fx.make_layout(
                    (
                        (16, GROUP_TILE_N // 16),
                        (8, 2, nsteps),
                        WAVE_GROUPS_M,
                        WAVE_GROUPS_N,
                    ),
                    (
                        (8, 34 * nsteps * 8),
                        (1, 17 * 8, 34 * 8),
                        WAVE_GROUPS_N * GROUP_TILE_N * B_LDS_STRIDE,
                        GROUP_TILE_N * B_LDS_STRIDE,
                    ),
                )
            )
            b_group_staging_view = fx.slice(tile, (None, None, group_row, group_col))
        else:
            b_group_staging_view = operand_view(lds.b, GROUP_TILE_N, B_LDS_PLAN)
    return a_group_staging_view, b_group_staging_view


def _lds_slot(relative_tile, buffers):
    # Each split starts at slot zero, including splits that start on an odd K tile.
    # TODO 1. Choose the LDS slot for this tile within its split.
    slot_index = None
    if slot_index is None:
        raise NotImplementedError("Fill in slot_index.")
    return slot_index


def _slot_view(first_view, slot, slot_stride):
    # Slot is the outer axis. The inner group and operand layouts stay intact.
    return fx.make_view(fx.get_iter(first_view) + slot * slot_stride, first_view.layout)


@flyc.kernel
def _matmul_mxfp4_lanes(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    channel_base: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_M: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    B_LDS_PLAN: fx.Constexpr,
    FOLDED: fx.Constexpr,
    NORMAL_ONLY: fx.Constexpr,
    FRAGMENT_LDS: fx.Constexpr,
    PANEL_WAVES: fx.Constexpr,
    LDS_BUFFERS: fx.Constexpr,
):
    operand_type = a.dtype
    b_dtype = fx.Float8E5M2 if FOLDED else operand_type
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    wave_group = fx.thread_idx.x // THREADS_PER_GROUP
    thread_id_in_wave_group = fx.thread_idx.x % THREADS_PER_GROUP
    A_ROW_LAYOUT = (GROUP_TILE_M, STAGE_K + 8, STAGE_K + 8)
    LDS_READ_BITS = 64 if STAGE_K == 32 else 8
    B_ROW_PADDING = B_LDS_PLAN[2] - STAGE_K
    B_ROWS_ARE_FACTORED = isinstance(B_LDS_PLAN[0], tuple)
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )
    barrier_scope = (
        gpu.BarrierScope.Subgroup if WAVE_GROUPS > 1 else gpu.BarrierScope.Workgroup
    )

    def lds_barrier():
        # LDS-only ordering; global split-K publication keeps its agent atomics.
        if fx.const_expr(not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
            fx.barrier(address_spaces=lds_address_spaces, scope=barrier_scope)

    # 1. Bound each buffer by the size of its incoming tensor.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    # The launcher passes flattened N16 panels of packed words and scale bytes.
    b_packed_buffer = fx.rocdl.make_buffer_tensor(b_packed, max_size=False)
    b_scales_buffer = fx.rocdl.make_buffer_tensor(b_scales, max_size=False)
    base_buffer = fx.rocdl.make_buffer_tensor(channel_base, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    a_global_view = fx.make_view(
        fx.get_iter(a_buffer),
        fx.make_layout((m, k), (k, 1)),
    )
    c_global_view = fx.make_view(
        fx.get_iter(c_buffer),
        fx.make_layout((m, n), (n, 1)),
    )
    # Coordinate views are needed only where a contiguous axis can cross rows.
    REAL_K_STAGES = fx.ceildiv(k, STAGE_K).value
    HAS_EMPTY_K_STAGES = REAL_K_STAGES % SPLIT_K != 0
    HAS_K_TAIL = k % STAGE_K != 0
    HAS_N_TAIL = n % BLOCK_N != 0
    if fx.const_expr(HAS_K_TAIL):
        a_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, k))
        )
        a_coordinate_tiles = fx.flat_divide(a_coordinates, (BLOCK_M, STAGE_K))
    if fx.const_expr(HAS_N_TAIL):
        c_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
        )
        c_coordinate_tiles = fx.flat_divide(c_coordinates, (BLOCK_M, BLOCK_N))
    # 2. Decode block traversal separately from groups inside the block.
    group_layout = fx.make_layout((WAVE_GROUPS_M, WAVE_GROUPS_N), (WAVE_GROUPS_N, 1))
    group_coords = fx.idx2crd(wave_group, group_layout)
    group_row = fx.get_scalar(group_coords[0])
    group_col = fx.get_scalar(group_coords[1])

    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
    blocks_m = fx.size(c_block_tiles.shape[2]).to_py_value()
    blocks_n = fx.size(c_block_tiles.shape[3]).to_py_value()
    group_m_width = min(GROUP_M, blocks_m)
    # Consecutive splits share an output tile. Decode the output tile ID next.
    output_block_id = fx.block_idx.x // SPLIT_K
    split_id = fx.block_idx.x % SPLIT_K
    full_m_groups, tail_rows = divmod(blocks_m, group_m_width)
    full_rows = full_m_groups * group_m_width
    full_tile_count = full_rows * blocks_n

    # Five tile rows, two columns and group width three give full tile IDs
    # 0–5 and tail tile IDs 6–9. Tail-local IDs 0–3 cover rows 3–4.
    block_row = fx.Int32(0)
    block_col = fx.Int32(0)
    if tail_rows > 0 and output_block_id >= full_tile_count:
        tail_layout = fx.make_ordered_layout((tail_rows, blocks_n), (0, 1))
        tail_coords = fx.idx2crd(output_block_id - full_tile_count, tail_layout)
        block_row = full_rows + fx.get_scalar(tail_coords[0])
        block_col = fx.Int32(fx.get_scalar(tail_coords[1]))
    else:
        full_layout = fx.make_ordered_layout(
            (group_m_width, blocks_n, full_m_groups), (0, 1, 2)
        )
        full_coords = fx.idx2crd(output_block_id, full_layout)
        block_row = fx.get_scalar(full_coords[2]) * group_m_width + fx.get_scalar(
            full_coords[0]
        )
        block_col = fx.Int32(fx.get_scalar(full_coords[1]))

    # Select the complete block output, then this group's output tile.
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_group_tiles, (None, None, group_row, group_col))

    # Workspace IDs name group output tiles independently of launch order.
    output_group_layout = fx.make_layout(
        (blocks_m * WAVE_GROUPS_M, blocks_n * WAVE_GROUPS_N),
        (blocks_n * WAVE_GROUPS_N, 1),
    )
    output_group_row = block_row * WAVE_GROUPS_M + group_row
    output_group_col = block_col * WAVE_GROUPS_N + group_col
    flat_group_id = fx.get_scalar(
        fx.crd2idx((output_group_row, output_group_col), output_group_layout)
    )

    # A block tiles cover the output rows for one K stage.
    a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))

    mma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, operand_type, fx.Float32, elem_ty_b=b_dtype)
    )
    if fx.const_expr(PANEL_WAVES):
        # Give a wave its adjacent repeated M16/N16 panels before advancing to the next wave.
        repeat_m = GROUP_TILE_M // (MMA_M * WAVES_M)
        repeat_n = GROUP_TILE_N // (MMA_N * WAVES_N)
        mma = fx.make_tiled_mma(
            mma_atom,
            fx.make_layout((WAVES_M, WAVES_N, 1), (WAVES_N, 1, 0)),
            permutation=(
                fx.make_layout((16, WAVES_M, repeat_m), _panel_axis_strides(repeat_m)),
                fx.make_layout((16, WAVES_N, repeat_n), _panel_axis_strides(repeat_n)),
                16,
            ),
        )
    else:
        mma = fx.make_tiled_mma(
            mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
        )
    copy_word = fx.make_copy_atom(
        fx.UniversalCopy(8 * operand_type.width), operand_type
    )
    copy_value = fx.make_copy_atom(fx.UniversalCopy(operand_type.width), operand_type)

    # The first global A tile supplies the full-stage shape (GROUP_TILE_M, STAGE_K).
    # load_stage selects the actual source using block_row, group_row, and tile_k.
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))

    # Direct A uses the global shape model and skips LDS allocation for A.
    a_group_staging_view, b_group_staging_view = _create_staging_views(
        a_group_global_view,
        GROUP_TILE_M,
        GROUP_TILE_N,
        STAGE_K,
        LEFT_IN_REGISTERS,
        WAVE_GROUPS_M,
        WAVE_GROUPS_N,
        group_row,
        group_col,
        RIGHT_IN_REGISTERS,
        A_ROW_LAYOUT,
        B_LDS_PLAN,
        b_dtype,
        FRAGMENT_LDS,
        LDS_BUFFERS,
    )

    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)

    # Staging copies for A and B.
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy(8 * operand_type.width, LEFT_CACHE_MODIFIER), operand_type
    )
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Allocate per-thread registers for two full A stages in WMMA layout.
        # Staging holds the next load while compute holds the current stage.
        a_staging_fragment = thread_mma.make_fragment_A(a_group_global_view)
        a_compute_fragment = fx.make_fragment_like(a_staging_fragment)
        a_global_thread_copy = fx.make_tiled_copy_A(a_gmem_load, mma).get_slice(
            thread_id_in_wave_group
        )
    else:
        # Cooperatively load contiguous K chunks for the padded A tile in LDS.
        a_staging_thread_layout = fx.make_ordered_layout(
            (THREADS_PER_GROUP // (STAGE_K // 8), STAGE_K // 8),
            (1, 0),
        )
        a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
            a_staging_thread_layout, staging_value_layout
        )
        a_staging_thread_copy = fx.make_tiled_copy(
            copy_word, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)
        a_staging_destination = a_staging_thread_copy.partition_D(a_group_staging_view)
        a_staging_fragment = fx.make_fragment_like(a_staging_destination)

        a_global_thread_copy = fx.make_tiled_copy(
            a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)
    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

    # Distribute the (channel, eight-weight K word) pairs over the staging lanes.
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        WORDS_PER_CHANNEL = STAGE_K // 8
        WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
        # Preserve scalar lane ownership on row layouts spanning multiple panels
        # when each lane publishes more than a single pair of words.
        B_LOAD_WIDTH = (
            math.gcd(WORDS_PER_THREAD, 4)
            if FRAGMENT_LDS or GROUP_TILE_N == 16 or WORDS_PER_THREAD <= 2
            else 1
        )
        if fx.const_expr(B_ROWS_ARE_FACTORED):
            b_lds_words = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, 8))
        b_prefetch_scales = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint8)
        b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)

    lds_read = copy_word if LDS_READ_BITS == 8 * operand_type.width else copy_value
    b_word_copy = fx.make_copy_atom(fx.UniversalCopy64b(), b_dtype)
    b_value_copy = fx.make_copy_atom(fx.UniversalCopy(b_dtype.width), b_dtype)
    # MMA copies for A and B.
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    # WMMA consumes one MMA_K step at a time.
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Divide the three fragment axes into three inner and three outer axes.
        # For example, (8, 2, 2) becomes (8, 2, 1, 1, 1, 2) for two K steps.
        a_compute_tiled = fx.flat_divide(
            a_compute_fragment, (8, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
        )
        a_r_destination = a_r_tile
    else:
        a_lds2reg_thread_copy = fx.make_tiled_copy_A(lds_read, mma).get_slice(
            thread_id_in_wave_group
        )
        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)

    if fx.const_expr(RIGHT_IN_REGISTERS):
        # A typed shape model gives the WMMA register layout of (N,K).
        b_group_model = fx.make_view(
            fx.recast_iter(b_dtype, fx.get_iter(a_group_staging_view)),
            fx.make_layout((GROUP_TILE_N, STAGE_K), (1, GROUP_TILE_N)),
        )
        b_stage_model = fx.flat_divide(b_group_model, (GROUP_TILE_N, MMA_K))
        b_r_tile = thread_mma.make_fragment_B(
            fx.slice(b_stage_model, (None, None, 0, 0))
        )
        b_r_destination = b_r_tile
        b_compute_fragment = thread_mma.make_fragment_B(b_group_model)
        B_COLUMNS_PER_THREAD = GROUP_TILE_N // (MMA_N * WAVES_N)
        B_REGISTER_WORDS_PER_COLUMN = STAGE_K // MMA_K
        b_prefetch_scales = fx.make_rmem_tensor(
            B_REGISTER_WORDS_PER_COLUMN * B_COLUMNS_PER_THREAD, fx.Uint8
        )
        b_packed_register_fragment = fx.make_rmem_tensor(
            B_REGISTER_WORDS_PER_COLUMN * B_COLUMNS_PER_THREAD, fx.Uint32
        )
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (8, B_COLUMNS_PER_THREAD, 1)
        )
        # Each half-wave owns eight consecutive K positions per column.
        wave_n = thread_id_in_wave_group // 32 // WAVES_M
        b_first_column = wave_n * MMA_N + thread_id_in_wave_group % MMA_N
        column_stride = MMA_N * WAVES_N
        if fx.const_expr(PANEL_WAVES):
            wave_n = thread_id_in_wave_group // 32 % WAVES_N
            b_first_column = (
                wave_n * MMA_N * B_COLUMNS_PER_THREAD + thread_id_in_wave_group % MMA_N
            )
            column_stride = MMA_N
    else:
        b_group_staging_tiled = fx.flat_divide(
            b_group_staging_view, (GROUP_TILE_N, MMA_K)
        )

        # One K=16 slice of B determines the operand register shape.
        b_group_staging_initial_view = fx.slice(
            b_group_staging_tiled, (None, None, 0, 0)
        )

        b_group_staging2reg_copy_plan = fx.make_tiled_copy_B(
            b_word_copy if FRAGMENT_LDS or LDS_READ_BITS == 64 else b_value_copy, mma
        )

        b_lds2reg_thread_copy = b_group_staging2reg_copy_plan.get_slice(
            thread_id_in_wave_group
        )

        b_r_tile = thread_mma.make_fragment_B(b_group_staging_initial_view)

        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

    def lane_offset(local_channel, first_k, group_k):
        channel = output_group_col * GROUP_TILE_N + local_channel
        offset = (
            channel // 16 * (k // group_k) + first_k // group_k
        ) * 16 + channel % 16
        if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
            offset = (first_k < k).select(
                offset, ((n + 15) // 16) * 16 * (k // group_k)
            )
        return offset

    def load_b_packed_word(local_channel, first_k):
        return tensor_load(
            b_packed_buffer,
            (lane_offset(local_channel, first_k, 8),),
            fx.Uint32,
            cache_modifier=RIGHT_CACHE_MODIFIER,
        )

    def load_b_scale(local_channel, first_k):
        return tensor_load(
            b_scales_buffer,
            (lane_offset(local_channel, first_k, 32),),
            fx.Uint8,
            cache_modifier=RIGHT_CACHE_MODIFIER,
        )

    def expand_word(word, slot):
        lo, hi = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
        if fx.const_expr(FOLDED):
            shift = b_prefetch_scales[slot].to(fx.Int32) - 15
            lo, hi = magnitude_words(shift, NORMAL_ONLY)
        return expand_nibbles(word, lo, hi).bitcast(b_dtype)

    def prefetch_b_for_registers(stage_first_k):
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            local_channel = b_first_column + column_slot * column_stride
            for word_slot in fx.range_constexpr(B_REGISTER_WORDS_PER_COLUMN):
                first_k = (
                    stage_first_k
                    + word_slot * MMA_K
                    + (thread_id_in_wave_group % 32 // 16) * 8
                )
                b_packed_register_fragment[
                    column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                ] = load_b_packed_word(local_channel, first_k)
                if fx.const_expr(FOLDED):
                    b_prefetch_scales[
                        column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                    ] = load_b_scale(local_channel, first_k)

    def feed_word_coordinates(word):
        if fx.const_expr(FRAGMENT_LDS):
            # Consecutive lanes fetch the K-low and K-high halves of one N16 panel.
            return word // (16 * WORDS_PER_CHANNEL) * 16 + word % 16, (
                word // 16
            ) % WORDS_PER_CHANNEL
        return _word_coordinates(word, GROUP_TILE_N)

    def first_b_word(chunk):
        return (chunk * THREADS_PER_GROUP + thread_id_in_wave_group) * B_LOAD_WIDTH

    def prefetch_b_for_lds(stage_first_k):
        for chunk in fx.range_constexpr(WORDS_PER_THREAD // B_LOAD_WIDTH):
            word = first_b_word(chunk)
            local_channel, word_in_row = feed_word_coordinates(word)
            first_k = stage_first_k + word_in_row * 8
            if fx.const_expr(B_LOAD_WIDTH == 1):
                if fx.const_expr(FOLDED):
                    b_prefetch_scales[chunk] = load_b_scale(local_channel, first_k)
                b_packed_staging_fragment[chunk] = load_b_packed_word(
                    local_channel, first_k
                )
            else:
                words = tensor_load(
                    b_packed_buffer,
                    (lane_offset(local_channel, first_k, 8),),
                    fx.Uint32,
                    B_LOAD_WIDTH,
                    RIGHT_CACHE_MODIFIER,
                )
                if fx.const_expr(FOLDED):
                    scales = tensor_load(
                        b_scales_buffer,
                        (lane_offset(local_channel, first_k, 32),),
                        fx.Uint8,
                        B_LOAD_WIDTH,
                        RIGHT_CACHE_MODIFIER,
                    )
                for element in fx.range_constexpr(B_LOAD_WIDTH):
                    slot = chunk * B_LOAD_WIDTH + element
                    b_packed_staging_fragment[slot] = fx.Uint32(words[element])
                    if fx.const_expr(FOLDED):
                        b_prefetch_scales[slot] = fx.Uint8(scales[element])

    def load_nonempty_stage(tile_k):
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
        a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
        a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
        a_source = a_global_thread_copy.partition_S(a_group_view)

        stage_first_k = tile_k * STAGE_K
        if fx.const_expr(RIGHT_IN_REGISTERS):
            prefetch_b_for_registers(stage_first_k)
        else:
            prefetch_b_for_lds(stage_first_k)

        if fx.const_expr(HAS_K_TAIL):
            # A's extra K columns can alias the next row, including nonfinite values.
            is_k_tail = tile_k == REAL_K_STAGES - 1
            tail = scf.IfOp(is_k_tail.ir_value(), [], has_else=True)
            with ir.InsertionPoint(tail.then_block):
                coordinate_block = fx.slice(
                    a_coordinate_tiles, (None, None, block_row, tile_k)
                )
                coordinate_groups = fx.flat_divide(
                    coordinate_block, (GROUP_TILE_M, STAGE_K)
                )
                group_coordinates = fx.slice(
                    coordinate_groups, (None, None, group_row, 0)
                )
                a_global_destination.fill(0)
                thread_coordinates = a_global_thread_copy.partition_S(group_coordinates)
                _copy_valid_columns(
                    a_gmem_load,
                    a_source,
                    a_global_destination,
                    thread_coordinates,
                    k,
                    8,
                )
                scf.yield_([])
            with ir.InsertionPoint(tail.else_block):
                fx.copy(a_gmem_load, a_source, a_global_destination)
                scf.yield_([])
        else:
            fx.copy(a_gmem_load, a_source, a_global_destination)

    def load_stage(tile_k):
        if fx.const_expr(HAS_EMPTY_K_STAGES):
            # Check the stage before slicing. A singleton K-stage stride can be zero.
            stage_exists = tile_k < REAL_K_STAGES
            a_global_destination.fill(0)
            if fx.const_expr(FOLDED):
                b_prefetch_scales.fill(0)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_packed_register_fragment.fill(0)
            else:
                b_packed_staging_fragment.fill(0)
            if stage_exists:
                load_nonempty_stage(tile_k)
        else:
            load_nonempty_stage(tile_k)

    def publish_b_to_registers():
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            for word_slot in fx.range_constexpr(B_REGISTER_WORDS_PER_COLUMN):
                b_packed_word = fx.Uint32(
                    b_packed_register_fragment[
                        column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                    ]
                )
                values = expand_word(
                    b_packed_word, column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                )
                for value_id in fx.range_constexpr(8):
                    b_compute_fragment[(value_id, column_slot, word_slot)] = values[
                        value_id
                    ]

    def decode_b_slot(slot):
        b_packed_word = fx.Uint32(b_packed_staging_fragment[slot])
        return expand_word(b_packed_word, slot)

    def b_stage_word_view(word):
        row, word_in_row = feed_word_coordinates(word)
        if fx.const_expr(FRAGMENT_LDS):
            offset = fx.Int32(
                fx.crd2idx((row, word_in_row * 8), b_group_staging_view.layout).unpack()
            )
            return fx.make_view(
                fx.get_iter(b_group_staging_view) + offset, fx.make_layout(8, 1)
            )
        if fx.const_expr(B_ROWS_ARE_FACTORED):
            return fx.slice(b_lds_words, (row, None, 0, word_in_row))
        offset = row * (STAGE_K + B_ROW_PADDING) + word_in_row * 8
        return fx.make_view(
            fx.get_iter(b_group_staging_view) + offset, fx.make_layout(8, 1)
        )

    A_SLOT_STRIDE = WAVE_GROUPS * GROUP_TILE_M * A_ROW_LAYOUT[2]
    B_SLOT_STRIDE = WAVE_GROUPS * GROUP_TILE_N * B_LDS_PLAN[2]

    def publish_b_to_lds(buffer_slot):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            word = first_b_word(slot // B_LOAD_WIDTH) + slot % B_LOAD_WIDTH
            values = decode_b_slot(slot)
            b_decoded_fragment = fx.make_rmem_tensor(8, b_dtype)
            b_decoded_fragment.store(values)
            b_lds_destination = _slot_view(
                b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
            )
            fx.copy(b_word_copy, b_decoded_fragment, b_lds_destination)

    def publish_stage(buffer_slot):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Make the prefetched A stage current within each lane.
            fx.copy(copy_value, a_staging_fragment, a_compute_fragment)
        else:
            fx.copy(
                copy_word,
                a_staging_fragment,
                _slot_view(a_staging_destination, buffer_slot, A_SLOT_STRIDE),
            )
        if fx.const_expr(RIGHT_IN_REGISTERS):
            publish_b_to_registers()
        else:
            publish_b_to_lds(buffer_slot)
        lds_barrier()

    local_coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((GROUP_TILE_M, GROUP_TILE_N))
    )
    output_coordinates = thread_mma.partition_C(local_coordinates)
    group_sum = fx.make_fragment_like(c_accum)
    # A K stage that straddles a scale boundary uses independent K16 partials.
    STEPS_PER_SCALE = MX_BLOCK_K // MMA_K if STAGE_K % MX_BLOCK_K == 0 else 1

    def compute_stage(tile_k, buffer_slot):
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            if fx.const_expr(LEFT_IN_REGISTERS):
                # Keep the three inner axes that match a_r_tile. The outer
                # register-slot and M axes have one tile each, so only K varies.
                # The copy below moves this chunk into a_r_tile within the lane.
                a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                a_mma_view = fx.slice(
                    _slot_view(a_group_staging_tiled, buffer_slot, A_SLOT_STRIDE),
                    (None, None, 0, inner_k),
                )
                a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                b_mma_view = fx.slice(
                    _slot_view(b_group_staging_tiled, buffer_slot, B_SLOT_STRIDE),
                    (None, None, 0, inner_k),
                )
                b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
            fx.copy(copy_value, a_source, a_r_destination)
            fx.copy(
                b_word_copy
                if FRAGMENT_LDS and not RIGHT_IN_REGISTERS
                else b_value_copy,
                b_source,
                b_r_destination,
            )
            if fx.const_expr(FOLDED):
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
            else:
                if fx.const_expr(inner_k % STEPS_PER_SCALE == 0):
                    group_sum.fill(0)
                fx.gemm(mma_atom, group_sum, a_r_tile, b_r_tile, group_sum)
                if fx.const_expr((inner_k + 1) % STEPS_PER_SCALE == 0):
                    first_k = tile_k * STAGE_K + inner_k * MMA_K
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        channel = fx.get_scalar(output_coordinates[slot][1])
                        scale = load_b_scale(channel, first_k).to(fx.Int32)
                        exponent = scale - 127
                        scaled = fx.Float32(
                            llvm.intr_ldexp(
                                fx.Float32.ir_type,
                                group_sum[slot].ir_value(),
                                exponent.ir_value(),
                            )
                        )
                        c_accum[slot] = c_accum[slot] + (scale == 255).select(
                            fx.Float32(float("nan")), scaled
                        )

    # Prime one stage, then prefetch the next stage before consuming the current one.
    # Equal ceiling-counted slots cover K once. Surplus stages load zeros.
    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K).value
    initial_tile_k = split_id * tiles_per_split
    load_stage(initial_tile_k)
    publish_stage(0)

    def advance(relative_tile):
        next_tile_k = initial_tile_k + relative_tile
        load_stage(next_tile_k)
        compute_stage(next_tile_k - 1, _lds_slot(relative_tile - 1, LDS_BUFFERS))
        if fx.const_expr(LDS_BUFFERS == 1):
            lds_barrier()
        publish_stage(_lds_slot(relative_tile, LDS_BUFFERS))

    full_groups, tail_stages = divmod(tiles_per_split - 1, K_UNROLL)
    for group_k in range(full_groups):
        for step in fx.range_constexpr(K_UNROLL):
            advance(group_k * K_UNROLL + step + 1)
    for tail in fx.range_constexpr(tail_stages):
        advance(full_groups * K_UNROLL + tail + 1)

    # Drain the last published stage.
    last = tiles_per_split - 1
    compute_stage(initial_tile_k + last, _lds_slot(last, LDS_BUFFERS))
    lds_barrier()

    def store_output():
        c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            value = c_accum[slot]
            if fx.const_expr(FOLDED):
                channel = output_group_col * GROUP_TILE_N + fx.get_scalar(
                    output_coordinates[slot][1]
                )
                base = tensor_load(base_buffer, (channel,), fx.Int32)
                value = fx.Float32(
                    llvm.intr_ldexp(
                        fx.Float32.ir_type, value.ir_value(), (base - 127).ir_value()
                    )
                )
            c_registers[slot] = value.to(fx.BFloat16)
        # The MMA C plan stores into this group's selected output view.
        gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        reg2gmem_copy_plan = fx.make_tiled_copy_C(gmem_store_16b, mma)
        reg2gmem_thread_copy = reg2gmem_copy_plan.get_slice(thread_id_in_wave_group)
        reg2gmem_source = reg2gmem_thread_copy.retile(c_registers)
        reg2gmem_dest = reg2gmem_thread_copy.partition_D(c_group_view)
        # Complete groups store through C's descriptor, which also handles M tails.
        if fx.const_expr(HAS_N_TAIL):
            complete_n = (output_group_col + 1) * GROUP_TILE_N <= n
            n_tile = scf.IfOp(complete_n.ir_value(), [], has_else=True)
            with ir.InsertionPoint(n_tile.then_block):
                fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)
                scf.yield_([])
            with ir.InsertionPoint(n_tile.else_block):
                coordinate_block = fx.slice(
                    c_coordinate_tiles, (None, None, block_row, block_col)
                )
                coordinate_groups = fx.flat_divide(
                    coordinate_block, (GROUP_TILE_M, GROUP_TILE_N)
                )
                group_coordinates = fx.slice(
                    coordinate_groups, (None, None, group_row, group_col)
                )
                output_thread_coordinates = reg2gmem_thread_copy.partition_D(
                    group_coordinates
                )
                _copy_valid_columns(
                    gmem_store_16b,
                    reg2gmem_source,
                    reg2gmem_dest,
                    output_thread_coordinates,
                    n,
                    1,
                )
                scf.yield_([])
        else:
            fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)

    if SPLIT_K == 1:
        store_output()
    else:
        # Publish each thread's FP32 slots to the group's distinct split plane.
        tile_values = GROUP_TILE_M * GROUP_TILE_N
        thread_offset = thread_id_in_wave_group * ACCUMULATOR_VALUES
        partial_offset = (
            flat_group_id * SPLIT_K + split_id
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
            + flat_group_id * THREADS_PER_GROUP
            + thread_id_in_wave_group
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
                    flat_group_id * SPLIT_K + part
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
def _launch_matmul_mxfp4_lanes(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    channel_base: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 -- native stream default
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_M: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    B_LDS_PLAN: fx.Constexpr,
    FOLDED: fx.Constexpr,
    NORMAL_ONLY: fx.Constexpr,
    FRAGMENT_LDS: fx.Constexpr,
    PANEL_WAVES: fx.Constexpr,
    LDS_BUFFERS: fx.Constexpr,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS
    assert k % MX_BLOCK_K == 0, "MXFP4 requires complete 32-weight groups along K"
    _matmul_mxfp4_lanes(
        a,
        b_packed,
        b_scales,
        channel_base,
        c,
        partials,
        counters,
        m,
        n,
        k,
        GROUP_TILE_M=GROUP_TILE_M,
        GROUP_TILE_N=GROUP_TILE_N,
        STAGE_K=STAGE_K,
        WAVES_M=WAVES_M,
        WAVES_N=WAVES_N,
        WAVE_GROUPS_M=WAVE_GROUPS_M,
        WAVE_GROUPS_N=WAVE_GROUPS_N,
        K_UNROLL=K_UNROLL,
        RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
        LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
        LEFT_IN_REGISTERS=LEFT_IN_REGISTERS,
        RIGHT_IN_REGISTERS=RIGHT_IN_REGISTERS,
        GROUP_M=GROUP_M,
        SPLIT_K=SPLIT_K,
        B_LDS_PLAN=B_LDS_PLAN,
        FOLDED=FOLDED,
        NORMAL_ONLY=NORMAL_ONLY,
        FRAGMENT_LDS=FRAGMENT_LDS,
        PANEL_WAVES=PANEL_WAVES,
        LDS_BUFFERS=LDS_BUFFERS,
    ).launch(
        grid=(
            fx.ceildiv(m, BLOCK_M) * fx.ceildiv(n, BLOCK_N) * SPLIT_K,
            1,
            1,
        ),
        block=(THREADS_PER_BLOCK, 1, 1),
        stream=stream,
    )


@lru_cache(maxsize=128)
def _workspace_for(config, shape, device, stream, capture_id):
    """Cache buffers per config/device/stream/capture; this never launches GEMM."""
    if config.split_k == 1:
        return None
    m, n, _ = shape
    physical_m = config.group_tile_m * config.wave_groups_m
    tiles = (
        (math.ceil(m / physical_m))
        * config.wave_groups_m
        * (math.ceil(n / (config.group_tile_n * config.wave_groups_n)))
        * config.wave_groups_n
    )
    partial_count = tiles * config.split_k * config.group_tile_m * config.group_tile_n
    counter_count = tiles * config.compute_threads
    with torch.cuda.device(device), torch.cuda.stream(stream):
        partials = torch.empty(partial_count + 16, dtype=torch.float32, device=device)
        counters = torch.zeros(counter_count + 16, dtype=torch.int32, device=device)
        partials[-16:] = -777
        counters[-16:] = -123
    return partials, counters


@lru_cache(None)
def _capture_info_function():
    runtime = ctypes.CDLL("libamdhip64.so")
    function = runtime.hipStreamGetCaptureInfo
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    function.restype = ctypes.c_int
    return function


def _capture_id(stream):
    if not torch.cuda.is_current_stream_capturing():
        return 0
    status, identifier = ctypes.c_int(), ctypes.c_ulonglong()
    error = _capture_info_function()(
        ctypes.c_void_p(stream.cuda_stream),
        ctypes.byref(status),
        ctypes.byref(identifier),
    )
    if error:
        raise RuntimeError(f"hipStreamGetCaptureInfo failed: {error}")
    return identifier.value + 1  # Reserve zero for ordinary eager calls.


@lru_cache(maxsize=1)
def measured_configs():
    # Prepared-forward winners on the Radeon AI PRO R9700 (gfx1201).
    # Shapes with identical schedules share a config.
    by_projection = {
        # MLP gate/up
        (34816, 5120): {
            (1, 4, 8, 16): Config(
                group_tile_n=32,
                stage_k=128,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=4,
                k_unroll=2,
                right_cache_modifier=4,
                left_cache_modifier=4,
            ),
            (2,): Config(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=4,
                k_unroll=2,
                right_cache_modifier=4,
                left_cache_modifier=1,
                left_in_registers=False,
                b_lds_layout="fragment",
            ),
            (32,): Config(
                group_tile_m=64,
                stage_k=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=4,
                right_cache_modifier=4,
                left_cache_modifier=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (64,): Config(
                group_tile_m=64,
                stage_k=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                right_cache_modifier=4,
                left_cache_modifier=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (128,): Config(
                group_tile_m=128,
                stage_k=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=2,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (256, 1024): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
            ),
            (512,): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (513,): Config(
                group_tile_m=192,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=4,
                b_lds_layout="fragment",
            ),
            (768, 2048, 4096): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=4,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=2,
                panel_waves=True,
            ),
            (8192,): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=4,
                split_k=1,
                k_unroll=2,
                left_cache_modifier=2,
                panel_waves=True,
            ),
        },
        # Attention output
        (5120, 6144): {
            (1, 2, 4, 8): Config(
                group_tile_n=16,
                stage_k=256,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=4,
                k_unroll=2,
                b_lds_layout="fragment",
            ),
            (16,): Config(
                group_tile_n=16,
                stage_k=256,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=2,
                k_unroll=1,
                right_cache_modifier=4,
                b_lds_layout="fragment",
            ),
            (32,): Config(
                group_tile_m=32,
                group_tile_n=32,
                stage_k=256,
                waves_per_group_m=2,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (64,): Config(
                group_tile_m=64,
                stage_k=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=4,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (128,): Config(
                group_tile_m=128,
                stage_k=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=4,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (256,): Config(
                group_tile_m=256,
                stage_k=128,
                waves_per_group_m=8,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=4,
                b_lds_layout="fragment",
            ),
            (512,): Config(
                group_tile_m=256,
                stage_k=128,
                waves_per_group_m=8,
                waves_per_group_n=1,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="fragment",
            ),
            (1024,): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=4,
                split_k=1,
                right_cache_modifier=2,
                left_cache_modifier=2,
                panel_waves=True,
            ),
            (2048,): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=4,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
            ),
            (4096,): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=4,
                split_k=1,
                panel_waves=True,
            ),
            (8192,): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                left_cache_modifier=2,
                panel_waves=True,
            ),
        },
        # GDN B/A
        (96, 5120): {
            (1, 2, 32): Config(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
                traversal_group_m=2,
                k_unroll=2,
                right_cache_modifier=4,
                right_in_registers=True,
            ),
            (4, 8): Config(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
                traversal_group_m=8,
                k_unroll=2,
                right_cache_modifier=4,
                right_in_registers=True,
            ),
            (16,): Config(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
                k_unroll=2,
                left_cache_modifier=4,
                right_in_registers=True,
            ),
            (64,): Config(
                group_tile_m=32,
                group_tile_n=32,
                stage_k=128,
                waves_per_group_m=2,
                traversal_group_m=2,
                k_unroll=2,
                right_cache_modifier=4,
                panel_waves=True,
                b_lds_layout="fragment",
            ),
            (128, 256, 512): Config(
                group_tile_m=64,
                group_tile_n=32,
                stage_k=256,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=4,
                split_k=1,
                k_unroll=4,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (1024,): Config(
                group_tile_m=64,
                group_tile_n=32,
                stage_k=256,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=4,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (2048,): Config(
                group_tile_m=64,
                group_tile_n=32,
                stage_k=256,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=4,
                split_k=1,
                k_unroll=4,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (4096, 8192): Config(
                group_tile_m=128,
                group_tile_n=32,
                stage_k=256,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=4,
                split_k=1,
                k_unroll=2,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
        },
        # MLP down
        (5120, 17408): {
            (1,): Config(
                group_tile_n=16,
                stage_k=384,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=4,
            ),
            (2, 4, 8, 16): Config(
                group_tile_n=16,
                stage_k=192,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=4,
                k_unroll=2,
                right_in_registers=True,
                b_lds_layout="fragment",
            ),
            (32,): Config(
                group_tile_m=32,
                stage_k=128,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="padding_swizzle",
                lds_buffers=2,
            ),
            (64,): Config(
                group_tile_m=64,
                stage_k=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (128,): Config(
                group_tile_m=128,
                stage_k=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=2,
                split_k=2,
                panel_waves=True,
                b_lds_layout="fragment",
            ),
            (256,): Config(
                group_tile_m=256,
                stage_k=128,
                waves_per_group_m=8,
                waves_per_group_n=1,
                traversal_group_m=2,
                split_k=2,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="fragment",
            ),
            (512, 768): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=8,
                waves_per_group_n=1,
                traversal_group_m=3,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=2,
                left_cache_modifier=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (513,): Config(
                group_tile_m=192,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=4,
                b_lds_layout="fragment",
            ),
            (1024,): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=8,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=4,
                left_cache_modifier=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (2048,): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=8,
                waves_per_group_n=1,
                traversal_group_m=3,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=4,
                left_cache_modifier=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (4096, 8192): Config(
                group_tile_m=256,
                stage_k=128,
                waves_per_group_m=8,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=2,
                left_cache_modifier=2,
                panel_waves=True,
                b_lds_layout="fragment",
            ),
        },
        # GDN QKV/Z
        (16384, 5120): {
            (1, 4, 8, 16): Config(
                group_tile_n=32,
                stage_k=128,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=4,
                k_unroll=2,
            ),
            (2,): Config(
                group_tile_n=32,
                stage_k=128,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=4,
                k_unroll=2,
                left_cache_modifier=4,
            ),
            (32,): Config(
                group_tile_m=32,
                group_tile_n=256,
                waves_per_group_n=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
            ),
            (64,): Config(
                group_tile_m=64,
                group_tile_n=256,
                waves_per_group_n=8,
                split_k=1,
                k_unroll=2,
                left_cache_modifier=2,
            ),
            (128,): Config(
                group_tile_m=128,
                group_tile_n=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=2,
                lds_buffers=2,
            ),
            (256, 8192): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=2,
                panel_waves=True,
            ),
            (512,): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=4,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=2,
                left_cache_modifier=2,
                panel_waves=True,
            ),
            (1024, 2048): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (4096,): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
            ),
        },
        # Attention QKV
        (14336, 5120): {
            (1, 2, 4, 16): Config(
                group_tile_n=32,
                stage_k=128,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=4,
                k_unroll=2,
                right_cache_modifier=2,
            ),
            (8,): Config(
                group_tile_n=32,
                stage_k=128,
                waves_per_group_n=1,
                split_k=1,
                wave_groups_n=4,
                k_unroll=2,
            ),
            (32,): Config(
                group_tile_m=32,
                group_tile_n=256,
                waves_per_group_n=4,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=2,
                lds_buffers=2,
            ),
            (64,): Config(
                group_tile_m=64,
                group_tile_n=256,
                waves_per_group_n=8,
                split_k=1,
                k_unroll=2,
                left_cache_modifier=2,
            ),
            (128,): Config(
                group_tile_m=128,
                stage_k=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                split_k=1,
                k_unroll=4,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (256,): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=4,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="padding_swizzle",
            ),
            (512,): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="padding_swizzle",
            ),
            (1024, 2048): Config(
                group_tile_m=256,
                group_tile_n=128,
                stage_k=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                panel_waves=True,
                b_lds_layout="fragment",
                lds_buffers=2,
            ),
            (4096, 8192): Config(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=2,
                split_k=1,
                k_unroll=2,
                right_cache_modifier=2,
                left_cache_modifier=2,
                panel_waves=True,
            ),
        },
    }
    return {
        (m, n, k): config
        for (n, k), schedules in by_projection.items()
        for batch_sizes, config in schedules.items()
        for m in batch_sizes
    }


def default_config(m, n, k, folded, device):
    if folded:
        props = torch.cuda.get_device_properties(device)
        if (
            "R9700" in props.name
            and props.gcnArchName.split(":")[0] == "gfx1201"
            and props.multi_processor_count == 32
        ):
            config = measured_configs().get((m, n, k))
            if config is not None:
                return config
    if m <= 16:
        return Config(
            group_tile_n=32,
            waves_per_group_n=2,
            stage_k=32,
            split_k=1,
            k_unroll=4,
            right_in_registers=True,
        )
    return Config(
        group_tile_m=64,
        group_tile_n=64,
        waves_per_group_m=4,
        waves_per_group_n=1,
        stage_k=64,
        split_k=1,
        k_unroll=2,
    )


def _from_mapping(options):
    """Translate the former register/hybrid dictionaries to one tile and placement config."""
    settings = dict(options)
    # Archived schedules may specify either of the former exact decoders.
    if settings.pop("table_mode", "alu") not in ("alu", "lut"):
        raise ValueError("unknown legacy table_mode")
    engine = settings.pop("engine", None)
    if engine is None:
        return Config(**settings)
    if engine not in ("register", "hybrid"):
        raise ValueError("unknown engine")
    direct = engine == "register"
    wm = settings.pop("waves_m", 1 if direct else 4)
    wn = settings.pop("waves_n", 2)
    if direct:
        rm, rn = settings.pop("repeat_m", 1), settings.pop("repeat_n", 2)
        tile_m, tile_n, tile_k = 16 * wm * rm, 16 * wn * rn, 32
        settings.pop("fast_epilogue", None)
    else:
        tile_m, tile_n, tile_k = (
            settings.pop("tile_m", 256),
            settings.pop("tile_n", 128),
            settings.pop("tile_k", 64),
        )
        # These legacy hints controlled instruction scheduling in the old hybrid kernel.
        for name in (
            "stages",
            "operand_prefetch",
            "schedule",
            "operand_schedule",
            "epilogue_prefetch",
        ):
            settings.pop(name, None)
    traversal = settings.pop("cache_group_m", 1)
    return Config(
        group_tile_m=tile_m,
        group_tile_n=tile_n,
        stage_k=tile_k,
        waves_per_group_m=wm,
        waves_per_group_n=wn,
        traversal_group_m=traversal,
        right_in_registers=direct,
        split_k=1,
        panel_waves=True,
        **settings,
    )


def matmul_mxfp4_lanes(
    a,
    weights,
    *,
    out=None,
    config=None,
    stream=None,
):
    """Run the prefetched GEMM with prepared lane words and unit activation scales."""
    if (
        a.ndim != 2
        or not a.is_cuda
        or a.dtype != torch.float8_e4m3fn
        or not a.is_contiguous()
        or a.is_neg()
    ):
        raise ValueError("expected a contiguous E4M3FN activation matrix on the GPU")
    m, k = a.shape
    n = weights.n
    if min(m, n, k) <= 0 or k != weights.k or k % 32:
        raise ValueError("expected matching K with complete K32 groups")
    panels = (n + 15) // 16
    buffers = (
        (weights.words, (panels, k // 16, 2, 16), torch.int32),
        (weights.scales, (panels, k // 32, 16), torch.uint8),
        (weights.base, (panels * 16,), torch.int32),
    )
    for tensor, shape, dtype in buffers:
        if (
            tensor.device != a.device
            or tensor.shape != shape
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
        ):
            raise ValueError("incompatible prepared weights")
    if max(m * k, 2 * m * n, weights.words.nbytes) >= 2**32:
        raise ValueError("the kernel uses 32-bit byte offsets")
    if stream is not None and stream.device != a.device:
        raise ValueError("stream and inputs must be on the same device")
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    if (
        out.shape != (m, n)
        or out.dtype != torch.bfloat16
        or out.device != a.device
        or not out.is_contiguous()
        or out.is_neg()
        or out.requires_grad
    ):
        raise ValueError(
            "expected a contiguous writable BF16 output [M,N] on the activation device"
        )
    for tensor in (a, weights.words, weights.scales, weights.base):
        if (
            out.data_ptr() < tensor.data_ptr() + tensor.nbytes
            and tensor.data_ptr() < out.data_ptr() + out.nbytes
        ):
            raise ValueError("output overlaps an input")
    if config is None:
        config = default_config(m, n, k, weights.folded, a.device)
    elif not isinstance(config, Config):
        config = _from_mapping(config)
    validate_config(config, (m, n, k))
    with torch.cuda.device(a.device), torch.cuda.stream(stream):
        current = torch.cuda.current_stream(a.device)
        partials, counters = fx.Empty(), fx.Empty()
        if config.split_k > 1:
            workspace = _workspace_for(
                config, (m, n, k), a.device, current, _capture_id(current)
            )
            partials, counters = (buffer[:-16] for buffer in workspace)
        _launch_matmul_mxfp4_lanes(
            a,
            weights.words.view(-1),
            weights.scales.view(-1),
            weights.base.view(-1),
            out,
            partials,
            counters,
            m,
            n,
            k,
            stream=fx.Stream(current),
            GROUP_TILE_M=config.group_tile_m,
            GROUP_TILE_N=config.group_tile_n,
            STAGE_K=config.stage_k,
            WAVES_M=config.waves_per_group_m,
            WAVES_N=config.waves_per_group_n,
            WAVE_GROUPS_M=config.wave_groups_m,
            WAVE_GROUPS_N=config.wave_groups_n,
            K_UNROLL=config.k_unroll,
            RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
            LEFT_CACHE_MODIFIER=config.left_cache_modifier,
            LEFT_IN_REGISTERS=config.left_in_registers,
            RIGHT_IN_REGISTERS=config.right_in_registers,
            GROUP_M=config.traversal_group_m,
            SPLIT_K=config.split_k,
            B_LDS_PLAN=config.lds_rows(config.group_tile_n),
            FOLDED=weights.folded,
            NORMAL_ONLY=weights.normal_only,
            FRAGMENT_LDS=config.b_lds_layout == "fragment",
            PANEL_WAVES=config.panel_waves,
            LDS_BUFFERS=config.lds_buffers,
        )
        torch.autograd.graph.increment_version(out)
    return out


def solve():
    assert [_lds_slot(i, 2) for i in range(5)] == [0, 1, 0, 1, 0]
    assert _magnitude_offset(2) == 0x08080808
    assert _panel_axis_strides(2) == (1, 32, 16)
    codes = torch.arange(16, device="cuda", dtype=torch.uint8).repeat(4)
    packed = (codes[::2] | (codes[1::2] << 4)).repeat(19, 1)
    a = torch.eye(64, device="cuda").to(torch.float8_e4m3fn)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    values = torch.where(codes < 8, 1, -1) * levels[(codes & 7).long()]
    # A 28-exponent span exercises folded E5M2 subnormals. A wider span
    # and an E8M0 NaN exercise the grouped fallback.
    for pair, folded in (
        ((117, 125), True),
        ((110, 138), True),
        ((100, 140), False),
        ((117, 255), False),
    ):
        scales = torch.tensor(pair, device="cuda", dtype=torch.uint8).repeat(19, 1)
        weights = prepare_lane_weights(packed, scales)
        assert weights.folded == folded
        assert weights.words[0, 0, 0, 0].item() == 0x73625140
        factors = (scales.float() - 127).exp2().masked_fill(scales == 255, torch.nan)
        expected = (values * factors.repeat_interleave(32, 1)).T.bfloat16()
        if 255 in pair:
            expected.fill_(
                torch.nan
            )  # Every output dot product touches that K32 group.
        for left in (False, True):
            for right in (False, True):
                cfg = Config(
                    left_in_registers=left,
                    right_in_registers=right,
                    b_lds_layout="fragment",
                    stage_k=32,
                    lds_buffers=2,
                    split_k=1,
                    k_unroll=2,
                )
                out = matmul_mxfp4_lanes(a, weights, config=cfg)
                torch.testing.assert_close(
                    out, expected, rtol=0, atol=0, equal_nan=True
                )
    # Cross a hybrid M/N tile boundary with distinct scales in each channel.
    m, n, k = 65, 83, 128
    packed = torch.arange(n * k // 2, device="cuda").byte().reshape(n, k // 2)
    scales = (
        116 + torch.arange(n * k // 32, device="cuda").reshape(n, k // 32) % 10
    ).byte()
    weights = prepare_lane_weights(packed, scales)
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(1)
    dense = torch.where(codes < 8, 1, -1) * levels[(codes & 7).long()]
    dense *= (scales.float() - 127).exp2().repeat_interleave(32, dim=1)
    a = (
        (torch.arange(m * k + 1, device="cuda") % 7 - 3)
        .to(torch.float8_e4m3fn)[1:]
        .view(m, k)
    )
    guard = torch.full((m * n + 8,), 99, device="cuda", dtype=torch.bfloat16)
    out = guard[:-8].view(m, n)
    assert matmul_mxfp4_lanes(a, weights, out=out) is out
    torch.testing.assert_close(out, (a.float() @ dense.T).bfloat16(), rtol=0, atol=0)
    # Exercise both operands staged as well as each direct path on a mixed-sign matmul.
    # The last of four splits is empty when stage_k is 48.
    for buffers in (1, 2):
        for left in (False, True):
            for right in (False, True):
                cfg = Config(
                    group_tile_m=32,
                    group_tile_n=32,
                    waves_per_group_n=1,
                    stage_k=48 if left else 64,
                    split_k=4 if buffers == 1 else 1,
                    k_unroll=2,
                    left_in_registers=left,
                    right_in_registers=right,
                    b_lds_layout="fragment",
                    panel_waves=True,
                    lds_buffers=buffers,
                )
                matmul_mxfp4_lanes(a, weights, out=out, config=cfg)
                torch.testing.assert_close(
                    out, (a.float() @ dense.T).bfloat16(), rtol=0, atol=0
                )
                assert (guard[-8:] == 99).all().item()
    for panel_waves in (False, True):
        for direct_b in (False, True):
            cfg = Config(
                group_tile_m=32,
                group_tile_n=64,
                waves_per_group_n=2,
                split_k=1,
                stage_k=32,
                panel_waves=panel_waves,
                right_in_registers=direct_b,
            )
            matmul_mxfp4_lanes(a, weights, out=out, config=cfg)
            torch.testing.assert_close(
                out, (a.float() @ dense.T).bfloat16(), rtol=0, atol=0
            )
            assert (guard[-8:] == 99).all().item()
    # Three stages per split put the second split on an odd global tile.
    # Each independent wave group owns separate A and B slots.
    short_a = a[:, :96].contiguous()
    short_b = prepare_lane_weights(
        packed[:, :48].contiguous(), scales[:, :3].contiguous()
    )
    cfg = Config(
        group_tile_m=16,
        group_tile_n=16,
        stage_k=16,
        waves_per_group_n=1,
        wave_groups_m=2,
        wave_groups_n=2,
        split_k=2,
        k_unroll=3,
        left_in_registers=False,
        right_in_registers=False,
        lds_buffers=2,
    )
    matmul_mxfp4_lanes(short_a, short_b, config=cfg, out=out)
    torch.testing.assert_close(
        out, (short_a.float() @ dense[:, :96].T).bfloat16(), rtol=0, atol=0
    )
    assert (guard[-8:] == 99).all().item()
    return "LDS slots 0, 1, 0, 1, 0. Both buffer counts and all four operand placements passed."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
