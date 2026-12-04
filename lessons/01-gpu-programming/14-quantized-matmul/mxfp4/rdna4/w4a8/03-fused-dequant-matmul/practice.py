"""Fuse MXFP4 register lookup decode into the WMMA pipeline."""

import argparse
import ctypes
import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf

MX_BLOCK_K = 32
# Allow scalar ALU, vector memory and LDS operations to cross a scheduling fence.
DECODE_FENCE_MASK = 0x0004 | 0x0010 | 0x0080
ALIGNED_SHAPES = ((16, 1024, 8192), (32, 1024, 8192), (16, 4096, 8192))
EDGE_SHAPES = ((17, 77, 96), (17, 1046, 8224), (31, 1025, 8224), (1030, 1046, 1024))
SHAPES = (*ALIGNED_SHAPES, *EDGE_SHAPES)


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
    right_cache_modifier: int = 2
    left_cache_modifier: int = 0
    left_in_registers: bool = True
    right_in_registers: bool = False
    fp8_lut: bool = True

    @property
    def name(self):
        return (
            f"15_tile{self.group_tile_m}x{self.group_tile_n}_stagek{self.stage_k}"
            f"_waves{self.waves_per_group_m}x{self.waves_per_group_n}_groups{self.wave_groups_m}x{self.wave_groups_n}"
            f"_traversalm{self.traversal_group_m}_splitk{self.split_k}"
            f"_u{self.k_unroll}_ac{self.left_cache_modifier}_bc{self.right_cache_modifier}_ar{int(self.left_in_registers)}"
            + ("_br1" if self.right_in_registers else "")
            + ("_fp8lut" if self.fp8_lut else "")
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
            0 if self.right_in_registers else self.stage_k * self.group_tile_n
        )
        return self.wave_groups * (left_values + right_values)


def validate_config(config, shape=(16, 1024, 8192)):
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    if any(value <= 0 for value in (bm, bn, bk)):
        raise ValueError("Group tile dimensions and stage_k must be positive")
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("Shape must contain positive M,N,K")
    assert shape[2] % MX_BLOCK_K == 0, (
        "MXFP4 requires complete 32-weight groups along K"
    )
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
        value not in (1, 2) for value in (config.wave_groups_m, config.wave_groups_n)
    ):
        raise ValueError("Each wave-group dimension must be 1 or 2")
    if config.wave_groups > 1 and config.compute_threads != 32:
        raise ValueError("Independent groups each contain exactly one wave32")
    if config.k_unroll not in (1, 2, 4, 8, 16):
        raise ValueError("k_unroll must be 1, 2, 4, 8, or 16")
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


# Starting schedules for these matrix shapes.
CONFIGS_BY_SHAPE = {
    (16, 1024, 8192): Config(
        group_tile_n=32,
        waves_per_group_n=1,
        k_unroll=2,
        right_cache_modifier=0,
        left_cache_modifier=2,
    ),
    (32, 1024, 8192): Config(
        group_tile_m=32,
        k_unroll=2,
    ),
    (16, 4096, 8192): Config(
        stage_k=32,
        traversal_group_m=2,
        k_unroll=2,
        right_cache_modifier=1,
    ),
    (17, 77, 96): Config(
        group_tile_n=32,
        waves_per_group_n=1,
        split_k=1,
        k_unroll=2,
        right_cache_modifier=0,
    ),
    (17, 1046, 8224): Config(
        group_tile_m=32,
        stage_k=32,
        right_cache_modifier=1,
    ),
    (31, 1025, 8224): Config(
        group_tile_m=32,
        group_tile_n=128,
        waves_per_group_n=4,
        k_unroll=2,
        right_cache_modifier=0,
    ),
    (1030, 1046, 1024): Config(
        group_tile_m=128,
        stage_k=32,
        waves_per_group_m=2,
        traversal_group_m=4,
        split_k=1,
        k_unroll=2,
        right_cache_modifier=0,
    ),
}


def default_config(shape):
    if shape in CONFIGS_BY_SHAPE:
        return CONFIGS_BY_SHAPE[shape]
    return Config(
        stage_k=32,
        waves_per_group_n=1,
        split_k=4 if shape[2] >= 256 else 1,
        k_unroll=2,
    )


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
    B_ROW_LAYOUT,
):
    operand_type = a_group_global_view.dtype
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    A_LDS_STRIDE, B_LDS_STRIDE = A_ROW_LAYOUT[2], B_ROW_LAYOUT[2]

    @fx.struct
    class BSharedStorage:
        b: fx.Array[operand_type, WAVE_GROUPS * B_LDS_STRIDE * GROUP_TILE_N, 16]

    @fx.struct
    class ASharedStorage:
        a: fx.Array[operand_type, WAVE_GROUPS * GROUP_TILE_M * A_LDS_STRIDE, 16]

    @fx.struct
    class BothSharedStorage:
        a: fx.Array[operand_type, WAVE_GROUPS * GROUP_TILE_M * A_LDS_STRIDE, 16]
        b: fx.Array[operand_type, WAVE_GROUPS * B_LDS_STRIDE * GROUP_TILE_N, 16]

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
        b_group_staging_view = operand_view(lds.b, GROUP_TILE_N, B_ROW_LAYOUT)
    return a_group_staging_view, b_group_staging_view


def _decode_mxfp4_word(b_packed_word, operand_type, fp8_lut):
    """Decode eight unscaled E2M1 values, each exactly representable in E4M3FN."""
    if operand_type == fx.Float8E4M3FN and fp8_lut:
        return _decode_fp8_lut(b_packed_word)
    # The eight little-endian byte entries are twice the E2M1 magnitudes.
    # Each perm_b32 looks up the four even or four odd nibbles in parallel.
    low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
    even_codes = b_packed_word & 0x07070707
    odd_codes = (b_packed_word >> 4) & 0x07070707
    even_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes))
    odd_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes))

    signed_values = []
    for value_id in range(8):
        magnitudes = even_magnitudes if value_id % 2 == 0 else odd_magnitudes
        doubled_magnitude = (magnitudes >> (8 * (value_id // 2))) & 255
        magnitude = doubled_magnitude.to(fx.Int32).to(fx.Float32) * 0.5
        code = (b_packed_word >> (value_id * 4)) & 15
        signed = ((code & 8) != 0).select(-magnitude, magnitude)
        signed_values.append(signed)
    if operand_type == fx.BFloat16:
        return tuple(value.to(fx.BFloat16) for value in signed_values)
    values = []
    for slot in range(0, 8, 2):
        pair = fx.Uint32(
            fx.rocdl.cvt_pk_fp8_f32(
                fx.Uint32.ir_type,
                signed_values[slot],
                signed_values[slot + 1],
                fx.Uint32(0),
                False,
            )
        )
        values.append(pair.to(fx.Uint8).bitcast(fx.Float8E4M3FN))
        values.append((pair >> 8).to(fx.Uint8).bitcast(fx.Float8E4M3FN))
    return tuple(values)


def _decode_fp8_lut(word):
    # The eight E2M1 magnitudes encoded as E4M3FN, four bytes per register.
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    even = fx.Uint32(fx.rocdl.perm_b32(high, low, word & 0x07070707)) | (
        (word & 0x08080808) << 4
    )
    odd = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    values = []
    for i in fx.range_constexpr(8):
        group = even if i % 2 == 0 else odd
        values.append((group >> (8 * (i // 2))).to(fx.Uint8).bitcast(fx.Float8E4M3FN))
    return tuple(values)


@flyc.kernel
def _matmul_mxfp4_w4a8(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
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
    FP8_LUT: fx.Constexpr = True,
    DECODE_WORD_BOUNDARIES: fx.Constexpr = (),
    FENCE_DECODES: fx.Constexpr = False,
    LDS_PLAN: fx.Constexpr = (),
):
    operand_type = a.dtype
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    wave_group = fx.thread_idx.x // THREADS_PER_GROUP
    thread_id_in_wave_group = fx.thread_idx.x % THREADS_PER_GROUP
    # A staging plan supplies row layouts, the LDS read width, and lane order.
    A_ROW_LAYOUT = (GROUP_TILE_M, STAGE_K + 8, STAGE_K + 8)
    B_ROW_LAYOUT = (GROUP_TILE_N, STAGE_K, STAGE_K)
    LDS_READ_BITS = 64 if STAGE_K == 32 else 8
    STAGING_LANE_MAP = ()
    if fx.const_expr(LDS_PLAN):
        A_ROW_LAYOUT, B_ROW_LAYOUT, LDS_READ_BITS, STAGING_LANE_MAP = LDS_PLAN
    B_ROW_PADDING = B_ROW_LAYOUT[2] - STAGE_K
    B_ROWS_ARE_FACTORED = isinstance(B_ROW_LAYOUT[0], tuple)
    staging_lane = thread_id_in_wave_group
    if fx.const_expr(STAGING_LANE_MAP):
        staging_lane = STAGING_LANE_MAP[0](staging_lane)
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
    # Checkpoint weights and scales each have one contiguous K row per channel.
    packed_k = k // 2
    scale_k = k // MX_BLOCK_K
    b_packed_global_view = fx.make_view(
        fx.get_iter(b_packed), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    b_scales_global_view = fx.make_view(
        fx.get_iter(b_scales), fx.make_layout((n, scale_k), (scale_k, 1))
    )
    b_packed_buffer = fx.rocdl.make_buffer_tensor(b_packed_global_view, max_size=False)
    b_scales_buffer = fx.rocdl.make_buffer_tensor(b_scales_global_view, max_size=False)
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
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, operand_type, fx.Float32)
    )
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    copy_word = fx.make_copy_atom(
        fx.UniversalCopy(8 * operand_type.width), operand_type
    )
    copy_value = fx.make_copy_atom(fx.UniversalCopy(operand_type.width), operand_type)

    # At a given K position each copy slot selects one channel's word or scale.
    b_thread_layout = fx.make_layout((GROUP_TILE_N, 1), (1, 0))
    b_packed_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy32b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
    packed_value_layout = fx.make_layout((1, 4), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        b_thread_layout, packed_value_layout
    )
    b_packed_copy = fx.make_tiled_copy(b_packed_load, packed_copy_tv, packed_copy_tile)

    b_scale_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy8b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
    scale_value_layout = fx.make_layout((1, 1), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        b_thread_layout, scale_value_layout
    )
    b_scale_copy = fx.make_tiled_copy(b_scale_load, scale_copy_tv, scale_copy_tile)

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
        B_ROW_LAYOUT,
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
        ).get_slice(staging_lane)
        a_staging_destination = a_staging_thread_copy.partition_D(a_group_staging_view)
        a_staging_fragment = fx.make_fragment_like(a_staging_destination)

        a_global_thread_copy = fx.make_tiled_copy(
            a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(staging_lane)
    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

    # Distribute the (channel, eight-weight K word) pairs over the staging lanes.
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        WORDS_PER_CHANNEL = STAGE_K // 8
        WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
        if fx.const_expr(B_ROWS_ARE_FACTORED):
            b_lds_words = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, 8))
        b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)
        if fx.const_expr(len(DECODE_WORD_BOUNDARIES) > 0):
            b_decoded_staging = fx.make_rmem_tensor(
                fx.make_layout((8, WORDS_PER_THREAD), (1, 8)), operand_type
            )

    lds_read = copy_word if LDS_READ_BITS == 8 * operand_type.width else copy_value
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
            fx.get_iter(a_group_staging_view),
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
        b_packed_register_fragment = fx.make_rmem_tensor(
            B_REGISTER_WORDS_PER_COLUMN * B_COLUMNS_PER_THREAD, fx.Uint32
        )
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (8, B_COLUMNS_PER_THREAD, 1)
        )
        # Each half-wave owns eight consecutive K positions per column.
        wave_n = thread_id_in_wave_group // 32 // WAVES_M
        b_first_column = wave_n * MMA_N + thread_id_in_wave_group % MMA_N
    else:
        b_group_staging_tiled = fx.flat_divide(
            b_group_staging_view, (GROUP_TILE_N, MMA_K)
        )

        # One K=16 slice of B determines the operand register shape.
        b_group_staging_initial_view = fx.slice(
            b_group_staging_tiled, (None, None, 0, 0)
        )

        b_group_staging2reg_copy_plan = fx.make_tiled_copy_B(lds_read, mma)

        b_lds2reg_thread_copy = b_group_staging2reg_copy_plan.get_slice(
            thread_id_in_wave_group
        )

        b_r_tile = thread_mma.make_fragment_B(b_group_staging_initial_view)

        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

    def b_word_tile(buffer, row_width, first_k, weights_per_byte, copy_bytes):
        # Keep the checkpoint row stride. Padded channels naturally land past
        # the buffer, which returns zero for out-of-bounds loads.
        first_channel = output_group_col * GROUP_TILE_N
        start = first_channel * row_width + first_k // weights_per_byte
        if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
            # A padded K word could alias the next row. Redirect it past the end.
            start = (first_k < k).select(start, n * row_width)
        return fx.make_view(
            fx.get_iter(buffer) + start,
            fx.make_layout((GROUP_TILE_N, copy_bytes), (row_width, 1)),
        )

    def load_b_packed_word(local_channel, first_k):
        packed_group_view = b_word_tile(b_packed_buffer, packed_k, first_k, 2, 4)
        thread_copy = b_packed_copy.get_slice(local_channel)
        packed_source = thread_copy.partition_S(packed_group_view)
        packed_registers = fx.make_fragment_like(packed_source)
        fx.copy(b_packed_load, packed_source, packed_registers)
        # Assemble the four copied bytes in the same order as the standalone LUT.
        word = fx.Uint32(0)
        for byte_slot in fx.range_constexpr(4):
            byte = fx.Uint8(packed_registers[byte_slot]).to(fx.Uint32)
            word = word | (byte << (8 * byte_slot))
        return word

    def load_b_scale(local_channel, first_k):
        scale_group_view = b_word_tile(b_scales_buffer, scale_k, first_k, MX_BLOCK_K, 1)
        thread_copy = b_scale_copy.get_slice(local_channel)
        scale_source = thread_copy.partition_S(scale_group_view)
        scale_register = fx.make_fragment_like(scale_source)
        fx.copy(b_scale_load, scale_source, scale_register)
        return fx.Uint8(scale_register[0])

    def prefetch_b_for_registers(stage_first_k):
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            local_channel = b_first_column + column_slot * MMA_N * WAVES_N
            for word_slot in fx.range_constexpr(B_REGISTER_WORDS_PER_COLUMN):
                first_k = (
                    stage_first_k
                    + word_slot * MMA_K
                    + (thread_id_in_wave_group % 32 // 16) * 8
                )
                b_packed_register_fragment[
                    column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                ] = load_b_packed_word(local_channel, first_k)

    def prefetch_b_for_lds(stage_first_k):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            word = slot * THREADS_PER_GROUP + staging_lane
            local_channel = word // WORDS_PER_CHANNEL
            first_k = stage_first_k + (word % WORDS_PER_CHANNEL) * 8
            b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)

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
                values = _decode_mxfp4_word(b_packed_word, operand_type, FP8_LUT)
                for value_id in fx.range_constexpr(8):
                    b_compute_fragment[(value_id, column_slot, word_slot)] = values[
                        value_id
                    ]

    def decode_b_slot(slot):
        b_packed_word = fx.Uint32(b_packed_staging_fragment[slot])
        return _decode_mxfp4_word(b_packed_word, operand_type, FP8_LUT)

    def b_stage_word_view(word):
        if fx.const_expr(B_ROWS_ARE_FACTORED):
            row = word // WORDS_PER_CHANNEL
            word_in_row = word % WORDS_PER_CHANNEL
            return fx.slice(b_lds_words, (row, None, 0, word_in_row))
        # Keep the linear word address for the flat layouts to limit live VGPRs.
        offset = word * 8
        if fx.const_expr(B_ROW_PADDING):
            offset += (word // WORDS_PER_CHANNEL) * B_ROW_PADDING
        return fx.make_view(
            fx.get_iter(b_group_staging_view) + offset, fx.make_layout(8, 1)
        )

    def publish_b_to_lds(already_decoded):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            word = slot * THREADS_PER_GROUP + staging_lane  # noqa: F841 (practice TODO)
            if fx.const_expr(already_decoded and len(DECODE_WORD_BOUNDARIES) > 0):
                b_decoded_fragment = fx.slice(b_decoded_staging, (None, slot))
            else:
                values = decode_b_slot(slot)
                b_decoded_fragment = fx.make_rmem_tensor(8, operand_type)
                for value_id in fx.range_constexpr(8):
                    b_decoded_fragment[value_id] = values[value_id]
            # TODO 1. Select the eight contiguous values for this word in LDS.
            b_lds_destination = None
            if b_lds_destination is None:
                raise NotImplementedError("Fill in b_lds_destination.")
            fx.copy(copy_word, b_decoded_fragment, b_lds_destination)

    def publish_stage(already_decoded=False):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Make the prefetched A stage current within each lane.
            fx.copy(copy_value, a_staging_fragment, a_compute_fragment)
        else:
            fx.copy(copy_word, a_staging_fragment, a_staging_destination)
        if fx.const_expr(RIGHT_IN_REGISTERS):
            publish_b_to_registers()
        else:
            publish_b_to_lds(already_decoded)
        lds_barrier()

    local_coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((GROUP_TILE_M, GROUP_TILE_N))
    )
    output_coordinates = thread_mma.partition_C(local_coordinates)
    group_sum = fx.make_fragment_like(c_accum)
    # A K stage that straddles a scale boundary uses independent K16 partials.
    STEPS_PER_SCALE = MX_BLOCK_K // MMA_K if STAGE_K % MX_BLOCK_K == 0 else 1

    def compute_stage(tile_k, has_next_stage=False):
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            if fx.const_expr(LEFT_IN_REGISTERS):
                # Keep the three inner axes that match a_r_tile. The outer
                # register-slot and M axes have one tile each, so only K varies.
                # The copy below moves this chunk into a_r_tile within the lane.
                a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                a_mma_view = fx.slice(a_group_staging_tiled, (None, None, 0, inner_k))
                a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                b_mma_view = fx.slice(b_group_staging_tiled, (None, None, 0, inner_k))
                b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
            fx.copy(copy_value, a_source, a_r_destination)
            fx.copy(copy_value, b_source, b_r_destination)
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
            if fx.const_expr(has_next_stage and len(DECODE_WORD_BOUNDARIES) > 0):
                # These words are for the next stage. Current operands are still in LDS.
                first_slot = DECODE_WORD_BOUNDARIES[inner_k]
                stop_slot = DECODE_WORD_BOUNDARIES[inner_k + 1]
                fence_chunk = (
                    FENCE_DECODES
                    and first_slot < stop_slot
                    and inner_k + 1 < STAGE_K // MMA_K
                )
                if fx.const_expr(fence_chunk):
                    fx.rocdl.sched_barrier(DECODE_FENCE_MASK)
                for slot in fx.range_constexpr(first_slot, stop_slot):
                    values = decode_b_slot(slot)
                    for value_id in fx.range_constexpr(8):
                        b_decoded_staging[(value_id, slot)] = values[value_id]
                if fx.const_expr(fence_chunk):
                    fx.rocdl.sched_barrier(DECODE_FENCE_MASK)

    # Prime one stage, then prefetch the next stage before consuming the current one.
    # Equal ceiling-counted slots cover K once. Surplus stages load zeros.
    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K).value
    initial_tile_k = split_id * tiles_per_split
    load_stage(initial_tile_k)
    publish_stage()

    full_groups, tail_stages = divmod(tiles_per_split - 1, K_UNROLL)
    for group_k in range(full_groups):
        for step in fx.range_constexpr(K_UNROLL):
            next_tile_k = initial_tile_k + group_k * K_UNROLL + step + 1
            load_stage(next_tile_k)
            compute_stage(next_tile_k - 1, has_next_stage=True)
            lds_barrier()
            publish_stage(already_decoded=True)
    for tail in fx.range_constexpr(tail_stages):
        next_tile_k = initial_tile_k + full_groups * K_UNROLL + tail + 1
        load_stage(next_tile_k)
        compute_stage(next_tile_k - 1, has_next_stage=True)
        lds_barrier()
        publish_stage(already_decoded=True)

    # Drain the last published stage.
    compute_stage(initial_tile_k + tiles_per_split - 1)
    lds_barrier()

    def store_output():
        c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            c_registers[slot] = c_accum[slot].to(fx.BFloat16)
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
def _launch_matmul_mxfp4_w4a8(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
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
    FP8_LUT: fx.Constexpr = True,
    DECODE_WORD_BOUNDARIES: fx.Constexpr = (),
    FENCE_DECODES: fx.Constexpr = False,
    LDS_PLAN: fx.Constexpr = (),
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS
    assert k % MX_BLOCK_K == 0, "MXFP4 requires complete 32-weight groups along K"
    _matmul_mxfp4_w4a8(
        a,
        b_packed,
        b_scales,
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
        FP8_LUT=FP8_LUT,
        DECODE_WORD_BOUNDARIES=DECODE_WORD_BOUNDARIES,
        FENCE_DECODES=FENCE_DECODES,
        LDS_PLAN=LDS_PLAN,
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


def check_workspace(workspace):
    if workspace is None:
        return
    partials, counters = workspace
    assert torch.all(partials[-16:] == -777).item(), "Partial sentinel changed"
    assert torch.all(counters[-16:] == -123).item(), "Counter sentinel changed"
    assert torch.all(counters[:-16] == 0).item(), "Arrival counters not reset"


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


def matmul_mxfp4_w4a8(
    activations,
    packed_weights,
    scales,
    *,
    out=None,
    config=None,
    stream=None,
    decode_word_boundaries=(),
    fence_decodes=False,
):
    """Multiply E4M3FN A by MXFP4 weights with complete 32-weight K groups."""
    if (
        not isinstance(activations, torch.Tensor)
        or activations.dtype != torch.float8_e4m3fn
    ):
        raise TypeError("activations must be an E4M3FN tensor")
    return _checkpoint_matmul(
        activations,
        packed_weights,
        scales,
        out=out,
        config=config,
        stream=stream,
        decode_word_boundaries=decode_word_boundaries,
        fence_decodes=fence_decodes,
        dtype=torch.float8_e4m3fn,
    )


def _checkpoint_matmul(
    activations,
    packed_weights,
    scales,
    *,
    dtype,
    out=None,
    config=None,
    stream=None,
    decode_word_boundaries=(),
    fence_decodes=False,
):
    """Specialize the same schedule for the benchmark's matched BF16 control."""
    a = activations
    b_packed = packed_weights
    b_scales = scales
    c = out
    for name, tensor in (
        ("activations", a),
        ("packed_weights", b_packed),
        ("scales", b_scales),
    ):
        if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
            raise TypeError(f"{name} must be a torch.Tensor")
    if a.dtype != dtype or not a.is_cuda:
        raise TypeError(f"activations must be a {dtype} ROCm GPU tensor")
    if b_packed.dtype != torch.uint8 or b_scales.dtype != torch.uint8:
        raise TypeError("packed_weights and scales must use torch.uint8")
    if any(t.device != a.device for t in (b_packed, b_scales)):
        raise ValueError("all tensors must be on the same device")
    for name, tensor in (
        ("activations", a),
        ("packed_weights", b_packed),
        ("scales", b_scales),
    ):
        if (
            not tensor.is_cuda
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous on a ROCm GPU")
        if tensor.is_neg():
            raise ValueError(f"{name} must not be a negative view")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("matmul_mxfp4_w4a8 does not support autograd")
    if a.ndim != 2:
        raise ValueError("activations must be a 2-D row-major matrix")
    m, k = a.shape
    if b_packed.ndim != 2 or b_scales.ndim != 2:
        raise ValueError("packed weights and scales must both be 2-D")
    n = b_packed.shape[0]
    shape = (m, n, k)
    if config is None:
        config = default_config(shape)
    validate_config(config, shape)
    if config.lds_bytes * a.element_size() > 65536:
        raise ValueError("Operand storage exceeds 64 KiB LDS")
    if type(decode_word_boundaries) is not tuple:
        raise TypeError(
            "decode_word_boundaries must be a tuple of integer slot boundaries"
        )
    if type(fence_decodes) is not bool:
        raise TypeError("fence_decodes must be boolean")
    if fence_decodes and not decode_word_boundaries:
        raise ValueError("fence_decodes requires decode_word_boundaries")
    if decode_word_boundaries:
        if config.right_in_registers:
            raise ValueError("Interleaved decode requires B staging through LDS")
        words = config.group_tile_n * config.stage_k // (8 * config.compute_threads)
        if (
            len(decode_word_boundaries) != config.stage_k // 16 + 1
            or any(type(boundary) is not int for boundary in decode_word_boundaries)
            or decode_word_boundaries[0] != 0
            or decode_word_boundaries[-1] != words
            or any(left > right for left, right in pairwise(decode_word_boundaries))
        ):
            raise ValueError(
                "Decode boundaries must partition the lane's words across the K steps"
            )
    if b_packed.shape != (n, k // 2) or b_scales.shape != (n, k // MX_BLOCK_K):
        raise ValueError("expected packed weights (N, K/2) and scales (N, K/32)")
    if c is not None:
        if type(c) not in (torch.Tensor, torch.nn.Parameter):
            raise TypeError("out must be a torch.Tensor")
        if c.dtype != torch.bfloat16 or c.shape != (m, n):
            raise ValueError("out must be a BF16 matrix with shape (M,N)")
        if (
            c.device != a.device
            or c.layout != torch.strided
            or not c.is_contiguous()
            or c.is_neg()
        ):
            raise ValueError("out must be contiguous on the input device")
        if torch.is_grad_enabled() and c.requires_grad:
            raise RuntimeError("matmul_mxfp4_w4a8 does not support autograd")
        output_start = c.data_ptr()
        output_stop = output_start + c.numel() * c.element_size()
        for name, tensor in (
            ("activations", a),
            ("packed_weights", b_packed),
            ("scales", b_scales),
        ):
            input_start = tensor.data_ptr()
            input_stop = input_start + tensor.numel() * tensor.element_size()
            if output_start < input_stop and input_start < output_stop:
                raise ValueError(f"out must not overlap {name}")
    if stream is not None and stream.device != a.device:
        raise ValueError("stream and inputs must use the same device")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    arch = torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
    if arch != "gfx1201":
        raise RuntimeError(
            f"This software-dequantized lesson requires gfx1201; detected {arch}"
        )

    supplied_out = c is not None
    with torch.cuda.device(a.device), torch.cuda.stream(stream):
        current_stream = torch.cuda.current_stream(a.device)
        if c is None:
            c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        partials, counters = fx.Empty(), fx.Empty()
        if config.split_k > 1:
            workspace = _workspace_for(
                config,
                shape,
                a.device,
                current_stream,
                _capture_id(current_stream),
            )
            partials, counters = (storage[:-16] for storage in workspace)
        _launch_matmul_mxfp4_w4a8(
            a,
            b_packed,
            b_scales,
            c,
            partials,
            counters,
            m,
            n,
            k,
            stream=fx.Stream(current_stream),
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
            FP8_LUT=config.fp8_lut,
            DECODE_WORD_BOUNDARIES=decode_word_boundaries,
            FENCE_DECODES=fence_decodes,
            LDS_PLAN=getattr(config, "_lds_plan", ()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(c)
    return c


def quantize_mxfp4(weight_bf16):
    """Offline E2M1 encoder with block scales along K and checkpoint-style (N, K/2) packing."""
    k, n = weight_bf16.shape
    if min(k, n) <= 0:
        raise ValueError("K and N must be positive")
    assert k % MX_BLOCK_K == 0, "MXFP4 requires complete 32-weight groups along K"
    blocks = weight_bf16.float().reshape(k // MX_BLOCK_K, MX_BLOCK_K, n)
    maxima = blocks.abs().amax(dim=1)
    exponents = (
        torch.floor(torch.log2(maxima.masked_fill(maxima.isnan(), 0))) - 2
    ).clamp(-127, 127)
    scale = torch.exp2(exponents)
    normalized = blocks / scale[:, None, :]

    # Midpoints between E2M1 magnitudes. At a midpoint, choose the even code.
    boundaries = normalized.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    absolute = normalized.abs()
    magnitude = torch.zeros_like(absolute, dtype=torch.uint8)
    for code, midpoint in enumerate(boundaries):
        above = absolute > midpoint if code % 2 == 0 else absolute >= midpoint
        magnitude += above
    codes = magnitude | (normalized.signbit().to(torch.uint8) << 3)
    codes = codes.reshape(k, n).T
    b_packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    scale_bytes = torch.where(maxima.isnan(), 255, exponents + 127).to(torch.uint8)
    scale_bytes = scale_bytes.T.contiguous()
    dense = torch_dequantize_mxfp4(b_packed, scale_bytes, (k, n))
    return b_packed, scale_bytes, dense


def torch_dequantize_mxfp4(packed_weights, scales, shape):
    """Unpack the row-major nibbles and apply their own K-block scales."""
    b_packed = packed_weights
    b_scales = scales
    k, n = shape
    assert k % MX_BLOCK_K == 0, "MXFP4 requires complete 32-weight groups along K"
    codes = torch.stack((b_packed & 15, b_packed >> 4), dim=-1).reshape(n, k)
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=b_packed.device,
    )
    magnitudes = levels[(codes & 7).long()]
    values = torch.where((codes & 8) == 0, magnitudes, -magnitudes)
    scale = torch.exp2(b_scales.float() - 127)
    scale = torch.where(b_scales == 255, torch.nan, scale)
    scale_by_weight = scale.repeat_interleave(MX_BLOCK_K, dim=1)
    return (values * scale_by_weight).to(torch.bfloat16).T.contiguous()


def _gpu_input(tensor, poison=None):
    if poison is None:
        return tensor.cuda()
    storage = torch.full(
        (tensor.numel() + 16,), poison, dtype=tensor.dtype, device="cuda"
    )
    view = storage[:-16].view(tensor.shape)
    view.copy_(tensor)
    return view


def _check_matmul(inputs, b_bf16_cpu, config, *, poison=False):
    a_cpu, b_packed_cpu, b_scales_cpu = inputs
    a_cpu = a_cpu.to(torch.float8_e4m3fn)
    a = _gpu_input(a_cpu, float("nan") if poison else None)
    b_packed = _gpu_input(b_packed_cpu, 255 if poison else None)
    b_scales = _gpu_input(b_scales_cpu, 255 if poison else None)
    m, k = a.shape
    n = b_packed.shape[0]
    storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device=a.device)
    c = storage[:-16].view(m, n)
    for _ in range(2):
        c.fill_(float("nan"))
        assert matmul_mxfp4_w4a8(a, b_packed, b_scales, out=c, config=config) is c
    torch.cuda.synchronize()
    expected = (a_cpu.float() @ b_bf16_cpu.float()).to(torch.bfloat16)
    torch.testing.assert_close(
        c.cpu(), expected, rtol=0.016, atol=0.03125, equal_nan=True
    )
    assert torch.all(storage[-16:] == -99).item(), "Output sentinel changed"
    if config.split_k > 1:
        stream = torch.cuda.current_stream(a.device)
        check_workspace(
            _workspace_for(config, (m, n, k), a.device, stream, _capture_id(stream))
        )
    return c


def solve(shape=ALIGNED_SHAPES[1], seed=13, config=None, *, poison=False):
    m, n, k = shape
    generator = torch.Generator().manual_seed(seed)
    a_cpu = torch.randn((m, k), generator=generator).to(torch.bfloat16)
    b_cpu = torch.randn((k, n), generator=generator).to(torch.bfloat16)
    b_packed_cpu, b_scales_cpu, b_bf16_cpu = quantize_mxfp4(b_cpu)
    if config is None:
        config = default_config(shape)
    c = _check_matmul(
        (a_cpu, b_packed_cpu, b_scales_cpu),
        b_bf16_cpu,
        config,
        poison=poison,
    )
    return {
        "shape_MNK": shape,
        "config": config.name,
        "decode": "lut",
        "first_four": c[0, :4].cpu().tolist(),
        "last_value": c[-1, -1].item(),
        "packed_bytes": b_packed_cpu.numel(),
        "scale_bytes": b_scales_cpu.numel(),
        "dense_reference_bytes": b_bf16_cpu.numel() * b_bf16_cpu.element_size(),
        "runtime_dense_temporary_bytes": 0,
    }


def _check_fp8_lut():
    # Identity activations expose every scaled MXFP4 weight as a BF16 output.
    codes = torch.arange(16, dtype=torch.uint8).repeat(2)
    packed = (codes[::2] | (codes[1::2] << 4)).repeat(256, 1)
    scales = torch.arange(256, dtype=torch.uint8).view(-1, 1)
    packed_gpu, scales_gpu = packed.cuda(), scales.cuda()
    a = torch.eye(32, device="cuda").to(torch.float8_e4m3fn)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = torch.where(codes < 8, 1, -1) * levels[(codes & 7).long()]
    weights = values * (scales.float() - 127).exp2()
    weights[-1] = torch.nan
    expected = weights.bfloat16().float().T
    for direct_a, direct_b in (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ):
        cfg = Config(
            stage_k=32,
            split_k=1,
            left_in_registers=direct_a,
            right_in_registers=direct_b,
        )
        actual = matmul_mxfp4_w4a8(a, packed_gpu, scales_gpu, config=cfg)
        torch.testing.assert_close(
            actual.cpu().float(), expected, rtol=0, atol=0, equal_nan=True
        )


def check_edges():
    _check_fp8_lut()
    # One packed word from the register lookup walkthrough.
    a = torch.eye(8, 32, dtype=torch.bfloat16)
    b_packed = torch.tensor([[0x91, 0xB2, 0xD4, 0xF6]], dtype=torch.uint8).repeat(1, 4)
    b_scales = torch.full((1, 1), 126, dtype=torch.uint8)
    word = torch.tensor(
        [0.25, -0.25, 0.5, -0.75, 1.0, -1.5, 2.0, -3.0], dtype=torch.bfloat16
    )
    c = _check_matmul(
        (a, b_packed, b_scales),
        word.repeat(4).view(32, 1),
        default_config((8, 1, 32)),
        poison=True,
    )
    torch.testing.assert_close(c.cpu()[:, 0], word, rtol=0, atol=0)

    # Scale 127 keeps these E2M1 midpoints and odd codes directly visible.
    trace = torch.tensor(
        [0.5, 1.5, 3.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        dtype=torch.bfloat16,
    ).view(-1, 1)
    trace = torch.cat((trace, trace.new_zeros((22, 1))))
    b_packed, b_scales, _ = quantize_mxfp4(trace)
    assert (
        b_scales.item() == 127
        and b_packed[0].tolist() == [0x31, 0x05, 0x22, 0x44, 0x66] + [0] * 11
    )

    for registers in (True, False):
        config = Config(
            group_tile_m=16,
            group_tile_n=32,
            stage_k=64,
            waves_per_group_n=1,
            split_k=4,
            k_unroll=2,
            left_in_registers=registers,
            right_in_registers=registers,
        )
        for suffix in range(1, 8):
            for n in (suffix, 32 + suffix):
                solve((3, n, 96), config=config, poison=True)

        # A's first row must stay finite even though the next row contains NaN.
        a = torch.ones((2, 32), dtype=torch.bfloat16)
        a[1].fill_(float("nan"))
        b_packed = torch.full((9, 32 // 2), 0x22, dtype=torch.uint8)
        b_scales = torch.full((9, 1), 127, dtype=torch.uint8)
        b_scales[-1, 0] = 255
        dense = torch_dequantize_mxfp4(b_packed, b_scales, (32, 9))
        _check_matmul((a, b_packed, b_scales), dense, config, poison=True)


def main():
    if globals().get("_COURSE_CHECK_ONLY", False):
        for shape in SHAPES:
            print("Exercise passed:", solve(shape), flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, default=EDGE_SHAPES[0])
    parser.add_argument(
        "--check-only", action="store_true", help="Run correctness checks"
    )
    parser.add_argument("--edge-checks", action="store_true")
    args = parser.parse_args()
    shape = tuple(args.shape)
    if min(shape) <= 0:
        parser.error("M, N, and K must be positive")
    print("Exercise passed:", solve(shape), flush=True)
    if args.edge_checks:
        check_edges()
        print("MXFP4 edge checks passed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
