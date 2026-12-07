"""Select standalone fused MXFP4 schedules or a separate decode and matmul."""

import ctypes
import math
from dataclasses import dataclass, replace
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

    @property
    def name(self):
        return (
            f"15_tile{self.group_tile_m}x{self.group_tile_n}_stagek{self.stage_k}"
            f"_waves{self.waves_per_group_m}x{self.waves_per_group_n}_groups{self.wave_groups_m}x{self.wave_groups_n}"
            f"_traversalm{self.traversal_group_m}_splitk{self.split_k}"
            f"_u{self.k_unroll}_ac{self.left_cache_modifier}_bc{self.right_cache_modifier}_ar{int(self.left_in_registers)}"
            + ("_br1" if self.right_in_registers else "")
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
        return 2 * self.wave_groups * (left_values + right_values)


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
        raise ValueError("gfx11 cache modifiers must fit three bits")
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


# The aligned shapes use the schedules measured in the LUT sweep.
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
    # The leading value mode has one boolean per vector, not per BF16.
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
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    A_LDS_STRIDE, B_LDS_STRIDE = A_ROW_LAYOUT[2], B_ROW_LAYOUT[2]

    @fx.struct
    class BSharedStorage:
        b: fx.Array[fx.BFloat16, WAVE_GROUPS * B_LDS_STRIDE * GROUP_TILE_N, 16]

    @fx.struct
    class ASharedStorage:
        a: fx.Array[fx.BFloat16, WAVE_GROUPS * GROUP_TILE_M * A_LDS_STRIDE, 16]

    @fx.struct
    class BothSharedStorage:
        a: fx.Array[fx.BFloat16, WAVE_GROUPS * GROUP_TILE_M * A_LDS_STRIDE, 16]
        b: fx.Array[fx.BFloat16, WAVE_GROUPS * B_LDS_STRIDE * GROUP_TILE_N, 16]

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


def _decode_mxfp4_word(b_packed_word, scale_byte):
    """Decode eight consecutive K weights using their shared E8M0 scale."""
    # The eight little-endian byte entries are twice the E2M1 magnitudes.
    # Each perm_b32 looks up the four even or four odd nibbles in parallel.
    low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
    even_codes = b_packed_word & 0x07070707
    odd_codes = (b_packed_word >> 4) & 0x07070707
    even_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes))
    odd_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes))

    values = []
    for value_id in range(8):
        magnitudes = even_magnitudes if value_id % 2 == 0 else odd_magnitudes
        doubled_magnitude = (magnitudes >> (8 * (value_id // 2))) & 255
        # Subtracting 128 applies the E8M0 scale and cancels the table's factor of two.
        value = doubled_magnitude.to(fx.Int32).to(fx.Float32)
        power = scale_byte - 128
        scaled = fx.Float32(
            llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
        )
        # Take the BF16 bits and restore the sign from the original nibble.
        code = (b_packed_word >> (value_id * 4)) & 15
        bits = (scaled.bitcast(fx.Uint32) >> 16) | ((code & 8) << 12)
        bits = (scale_byte == 255).select(fx.Uint32(0x7FC0), bits)
        values.append(bits.to(fx.Uint16).bitcast(fx.BFloat16))
    return tuple(values)


@flyc.kernel
def _matmul_mxfp4_w4a16(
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
    DECODE_WORD_BOUNDARIES: fx.Constexpr = (),
    FENCE_DECODES: fx.Constexpr = False,
    LDS_PLAN: fx.Constexpr = (),
):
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
    LDS_READ_BITS, STAGING_LANE_MAP = 16, ()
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
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, fx.BFloat16, fx.Float32)
    )
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    copy_128b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    copy_16b = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)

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
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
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
            copy_128b, a_staging_copy_tv, a_staging_copy_tile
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
        b_scale_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint8)
        if fx.const_expr(len(DECODE_WORD_BOUNDARIES) > 0):
            b_decoded_staging = fx.make_rmem_tensor(
                fx.make_layout((8, WORDS_PER_THREAD), (1, 8)), fx.BFloat16
            )

    lds_read = copy_128b if LDS_READ_BITS == 128 else copy_16b
    # MMA copies for A and B.
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    # WMMA consumes one MMA_K step at a time.
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Divide the three fragment axes into three inner and three outer axes.
        # For example, (16, 2, 2) becomes (16, 2, 1, 1, 1, 2) for two K steps.
        a_compute_tiled = fx.flat_divide(
            a_compute_fragment, (MMA_K, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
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
        # Use 16-row slots when a stage starts between two scale boundaries.
        B_REGISTER_ROWS_PER_SCALE = MX_BLOCK_K if STAGE_K % MX_BLOCK_K == 0 else MMA_K
        B_REGISTER_SCALE_SLOTS = STAGE_K // B_REGISTER_ROWS_PER_SCALE
        B_REGISTER_WORDS_PER_COLUMN = STAGE_K // 8
        B_REGISTER_WORDS_PER_SCALE = B_REGISTER_ROWS_PER_SCALE // 8
        b_packed_register_fragment = fx.make_rmem_tensor(
            B_REGISTER_WORDS_PER_COLUMN * B_COLUMNS_PER_THREAD, fx.Uint32
        )
        b_scale_register_fragment = fx.make_rmem_tensor(
            B_REGISTER_SCALE_SLOTS * B_COLUMNS_PER_THREAD, fx.Uint8
        )
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (MMA_K, B_COLUMNS_PER_THREAD, 1)
        )
        # gfx11 WMMA duplicates each lane's B column in the other half-wave.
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
        if fx.const_expr(HAS_K_TAIL):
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
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                first_k = stage_first_k + scale_slot * B_REGISTER_ROWS_PER_SCALE
                b_scale_register_fragment[
                    column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                ] = load_b_scale(local_channel, first_k)

            for word_slot in fx.range_constexpr(B_REGISTER_WORDS_PER_COLUMN):
                first_k = stage_first_k + word_slot * 8
                b_packed_register_fragment[
                    column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                ] = load_b_packed_word(local_channel, first_k)

    def prefetch_b_for_lds(stage_first_k):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            word = slot * THREADS_PER_GROUP + staging_lane
            local_channel = word // WORDS_PER_CHANNEL
            first_k = stage_first_k + (word % WORDS_PER_CHANNEL) * 8
            b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)
            b_scale_staging_fragment[slot] = load_b_scale(local_channel, first_k)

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
                b_scale_register_fragment.fill(0)
            else:
                b_packed_staging_fragment.fill(0)
                b_scale_staging_fragment.fill(0)
            if stage_exists:
                load_nonempty_stage(tile_k)
        else:
            load_nonempty_stage(tile_k)

    def publish_b_to_registers():
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                scale_byte = fx.Uint8(
                    b_scale_register_fragment[
                        column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                    ]
                ).to(fx.Int32)
                for word_in_scale in fx.range_constexpr(B_REGISTER_WORDS_PER_SCALE):
                    word_slot = scale_slot * B_REGISTER_WORDS_PER_SCALE + word_in_scale
                    b_packed_word = fx.Uint32(
                        b_packed_register_fragment[
                            column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                        ]
                    )
                    values = _decode_mxfp4_word(b_packed_word, scale_byte)
                    for value_id in fx.range_constexpr(8):
                        local_k = word_slot * 8 + value_id
                        b_compute_fragment[
                            (local_k % MMA_K, column_slot, local_k // MMA_K)
                        ] = values[value_id]

    def decode_b_slot(slot):
        b_packed_word = fx.Uint32(b_packed_staging_fragment[slot])
        scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
        return _decode_mxfp4_word(b_packed_word, scale_byte)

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
            word = slot * THREADS_PER_GROUP + staging_lane
            if fx.const_expr(already_decoded and len(DECODE_WORD_BOUNDARIES) > 0):
                b_decoded_fragment = fx.slice(b_decoded_staging, (None, slot))
            else:
                values = decode_b_slot(slot)
                b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                for value_id in fx.range_constexpr(8):
                    b_decoded_fragment[value_id] = values[value_id]
            b_lds_destination = b_stage_word_view(word)
            fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)

    def publish_stage(already_decoded=False):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Make the prefetched A stage current within each lane.
            fx.copy(copy_16b, a_staging_fragment, a_compute_fragment)
        else:
            fx.copy(copy_128b, a_staging_fragment, a_staging_destination)
        if fx.const_expr(RIGHT_IN_REGISTERS):
            publish_b_to_registers()
        else:
            publish_b_to_lds(already_decoded)
        lds_barrier()

    def compute_stage(has_next_stage=False):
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
            fx.copy(copy_16b, a_source, a_r_destination)
            fx.copy(copy_16b, b_source, b_r_destination)
            fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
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
            compute_stage(has_next_stage=True)
            lds_barrier()
            publish_stage(already_decoded=True)
    for tail in fx.range_constexpr(tail_stages):
        next_tile_k = initial_tile_k + full_groups * K_UNROLL + tail + 1
        load_stage(next_tile_k)
        compute_stage(has_next_stage=True)
        lds_barrier()
        publish_stage(already_decoded=True)

    # Drain the last published stage.
    compute_stage()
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
def _launch_matmul_mxfp4_w4a16(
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
    _matmul_mxfp4_w4a16(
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


def matmul_mxfp4_w4a16(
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
    """Multiply BF16 A by channel-first MXFP4 weights with complete 32-weight K groups."""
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
    if a.dtype != torch.bfloat16 or not a.is_cuda:
        raise TypeError("activations must be a BF16 ROCm GPU tensor")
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
            raise RuntimeError("matmul_mxfp4_w4a16 does not support autograd")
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
            raise RuntimeError("matmul_mxfp4_w4a16 does not support autograd")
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
    if arch not in ("gfx1151", "gfx1152"):
        raise RuntimeError(
            f"This software-dequantized lesson requires gfx1151/gfx1152; detected {arch}"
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
        _launch_matmul_mxfp4_w4a16(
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


BLOCK_THREADS = 32
WEIGHTS_PER_BYTE = 2
WEIGHTS_PER_SCALE = 32
BYTES_PER_WORD = 4
WEIGHTS_PER_WORD = BYTES_PER_WORD * WEIGHTS_PER_BYTE
WORDS_PER_SCALE = WEIGHTS_PER_SCALE // WEIGHTS_PER_WORD
BLOCK_WEIGHTS = BLOCK_THREADS * WEIGHTS_PER_WORD
BLOCK_SCALES = BLOCK_WEIGHTS // WEIGHTS_PER_SCALE


@flyc.kernel
def _dequantize_mxfp4(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
    n: fx.Constexpr,
    packed_copy_bits: fx.Constexpr,
    output_copy_bits: fx.Constexpr,
):
    # Packed bytes and scale groups both advance along K within one channel.
    packed_width = fx.ceildiv(k, WEIGHTS_PER_BYTE).value
    scale_groups = fx.ceildiv(k, WEIGHTS_PER_SCALE).value
    b_packed_global_view = fx.make_view(
        fx.get_iter(b_packed), fx.make_layout((n, packed_width), (packed_width, 1))
    )
    b_scales_global_view = fx.make_view(
        fx.get_iter(b_scales), fx.make_layout((n, scale_groups), (scale_groups, 1))
    )
    out_global_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))

    blocks_k = fx.ceildiv(k, BLOCK_WEIGHTS).value
    block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
    flat_block_idx = fx.block_idx.x
    block_coords = fx.idx2crd(flat_block_idx, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    packed_tiles = fx.flat_divide(
        b_packed_global_view, (1, BLOCK_THREADS * BYTES_PER_WORD)
    )
    scale_tiles = fx.flat_divide(b_scales_global_view, (1, BLOCK_SCALES))
    output_tiles = fx.flat_divide(out_global_view, (1, BLOCK_WEIGHTS))
    packed_block = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block = fx.slice(output_tiles, (None, None, block_row, block_col))

    packed_copy_atom = fx.make_copy_atom(fx.UniversalCopy(packed_copy_bits), fx.Uint8)
    packed_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    packed_value_layout = fx.make_layout((1, BYTES_PER_WORD), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        packed_thread_layout, packed_value_layout
    )
    packed_copy_plan = fx.make_tiled_copy(
        packed_copy_atom, packed_copy_tv, packed_copy_tile
    )

    scale_copy_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    scale_thread_layout = fx.make_layout((1, BLOCK_SCALES), (1, 1))
    scale_value_layout = fx.make_layout((1, 1), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        scale_thread_layout, scale_value_layout
    )
    scale_copy_plan = fx.make_tiled_copy(
        scale_copy_atom, scale_copy_tv, scale_copy_tile
    )

    output_copy_atom = fx.make_copy_atom(
        fx.UniversalCopy(output_copy_bits), fx.BFloat16
    )
    output_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    output_value_layout = fx.make_layout((1, WEIGHTS_PER_WORD), (1, 1))
    output_copy_tile, output_copy_tv = fx.make_layout_tv(
        output_thread_layout, output_value_layout
    )
    output_copy_plan = fx.make_tiled_copy(
        output_copy_atom, output_copy_tv, output_copy_tile
    )

    lane = fx.thread_idx.x
    first_weight = block_col * BLOCK_WEIGHTS + lane * WEIGHTS_PER_WORD
    thread_packed_copy = packed_copy_plan.get_slice(lane)
    thread_scale_copy = scale_copy_plan.get_slice(lane // WORDS_PER_SCALE)
    thread_output_copy = output_copy_plan.get_slice(lane)
    packed_source = thread_packed_copy.partition_S(packed_block)
    scale_source = thread_scale_copy.partition_S(scale_block)
    output_destination = thread_output_copy.partition_D(output_block)

    # Only a partial K tile needs to check whether the lane owns a word.
    lane_is_valid = True
    if fx.const_expr(k % BLOCK_WEIGHTS):
        lane_is_valid = first_weight < k

    if lane_is_valid:
        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        output_register = fx.make_fragment_like(output_destination)

        has_word_tail = k % WEIGHTS_PER_WORD != 0
        load_valid = None
        if fx.const_expr(has_word_tail):
            # Seed any missing bytes before the predicated load.
            packed_register.fill(0)
            load_valid = fx.make_fragment_like(packed_source, dtype=fx.Boolean)
            for byte_slot in fx.range_constexpr(BYTES_PER_WORD):
                load_valid[byte_slot] = first_weight + byte_slot * WEIGHTS_PER_BYTE < k
        fx.copy(packed_copy_atom, packed_source, packed_register, pred=load_valid)
        fx.copy(scale_copy_atom, scale_source, scale_register)

        packed_word = fx.Uint32(0)
        for byte_slot in fx.range_constexpr(BYTES_PER_WORD):
            byte = fx.Uint8(packed_register[byte_slot]).to(fx.Uint32)
            packed_word = packed_word | (byte << (8 * byte_slot))

        low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
        even_codes = packed_word & 0x07070707
        odd_codes = (packed_word >> 4) & 0x07070707
        even_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes))
        odd_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes))

        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
        power = scale_byte - 128
        for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
            code = (packed_word >> (4 * slot)) & 15
            magnitudes = even_magnitudes if slot % 2 == 0 else odd_magnitudes
            doubled = ((magnitudes >> (8 * (slot // 2))) & 255).to(fx.Float32)
            value = ((code & 8) != 0).select(-doubled, doubled)
            scaled = fx.Float32(
                llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
            )
            scaled = (scale_byte == 255).select(fx.Float32(float("nan")), scaled)
            output_register[slot] = scaled.to(fx.BFloat16)

        store_valid = None
        if fx.const_expr(has_word_tail):
            store_valid = fx.make_fragment_like(output_destination, dtype=fx.Boolean)
            for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
                store_valid[slot] = first_weight + slot < k
        fx.copy(output_copy_atom, output_register, output_destination, pred=store_valid)


@flyc.jit
def _launch_dequantize_mxfp4(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
    n: fx.Constexpr,
    packed_copy_bits: fx.Constexpr,
    output_copy_bits: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_mxfp4(
        b_packed, b_scales, out, k, n, packed_copy_bits, output_copy_bits
    ).launch(
        grid=(n * fx.ceildiv(k, BLOCK_WEIGHTS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_mxfp4(packed_weights, scales, k, *, out=None):
    """Expand row-packed MXFP4 and its (N, ceil(K/32)) scales into BF16 W[N, K]."""
    b_packed = packed_weights
    b_scales = scales
    b = out
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    for name, tensor, ndim, dtype in (
        ("packed_weights", b_packed, 2, torch.uint8),
        ("scales", b_scales, 2, torch.uint8),
        ("out", b, 2, torch.bfloat16),
    ):
        if name == "out" and tensor is None:
            continue
        if (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.dtype != dtype
        ):
            raise TypeError(f"{name} must be a {dtype} tensor")
        if (
            not tensor.is_cuda
            or tensor.ndim != ndim
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous {ndim}-D ROCm GPU tensor")
        if tensor.device != b_packed.device:
            raise ValueError(f"{name} must be on the packed_weights device")
    n = b_packed.shape[0]
    if n <= 0 or b_packed.shape[1] != math.ceil(k / WEIGHTS_PER_BYTE):
        raise ValueError(
            "packed_weights must have shape (N, ceil(K/2)) with positive N"
        )
    if b_scales.shape != (n, math.ceil(k / WEIGHTS_PER_SCALE)):
        raise ValueError("scales must have shape (N, ceil(K/32))")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")

    supplied_out = b is not None
    if supplied_out:
        if b.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        if torch.is_grad_enabled() and b.requires_grad:
            raise RuntimeError("dequantize_mxfp4 does not support autograd")
        start = b.data_ptr()
        stop = start + b.numel() * b.element_size()
        for source in (b_packed, b_scales):
            if start < source.data_ptr() + source.numel() and source.data_ptr() < stop:
                raise ValueError("out must not overlap packed weights or scales")

    with torch.cuda.device(b_packed.device):
        if b is None:
            b = torch.empty((n, k), dtype=torch.bfloat16, device=b_packed.device)
        # Whole words keep every row aligned when the base is aligned.
        whole_words = k % WEIGHTS_PER_WORD == 0
        packed_copy_bits = 32 if whole_words and b_packed.data_ptr() % 4 == 0 else 8
        output_copy_bits = 128 if whole_words and b.data_ptr() % 16 == 0 else 16
        _launch_dequantize_mxfp4(
            b_packed,
            b_scales,
            b,
            k,
            n,
            packed_copy_bits,
            output_copy_bits,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(b)
    return b


DOWN = (5120, 17408)
GATE_UP = (34816, 5120)

_DOWN_16 = Config(
    group_tile_n=64,
    stage_k=64,
    waves_per_group_n=4,
    split_k=2,
    k_unroll=2,
    left_cache_modifier=2,
)
_M32 = replace(
    _DOWN_16,
    group_tile_m=32,
    k_unroll=1,
    right_cache_modifier=0,
    left_cache_modifier=0,
)
_DOWN_64 = Config(
    group_tile_m=64,
    group_tile_n=32,
    stage_k=32,
    waves_per_group_n=1,
    wave_groups_n=2,
    split_k=1,
    k_unroll=4,
    right_cache_modifier=0,
)
_GATE_UP_16 = replace(_DOWN_16, group_tile_n=128, left_cache_modifier=0)
_GATE_UP_64 = replace(_M32, group_tile_m=64, waves_per_group_n=2, k_unroll=2)
_GATE_UP_128 = replace(
    _GATE_UP_16,
    group_tile_m=128,
    split_k=1,
    k_unroll=1,
    left_in_registers=False,
)
_DOWN_128 = replace(
    _GATE_UP_128,
    stage_k=32,
    right_cache_modifier=0,
    left_cache_modifier=2,
)
_LARGE = replace(_GATE_UP_128, group_tile_m=256, stage_k=32, waves_per_group_m=2)
_FUSED_CONFIGS = {
    DOWN: {
        16: _DOWN_16,
        32: _M32,
        64: _DOWN_64,
        128: _DOWN_128,
        256: _LARGE,
        512: _LARGE,
    },
    GATE_UP: {
        16: _GATE_UP_16,
        32: _M32,
        64: _GATE_UP_64,
        128: _GATE_UP_128,
        256: _LARGE,
        512: _LARGE,
    },
}


def select_config(shape):
    """Return a fused configuration for (M,N,K), or None for two launches."""
    m, n, k = shape
    configs = _FUSED_CONFIGS.get((n, k))
    if m < 1 or configs is None:
        raise ValueError("Use a positive M and one of the two Quark projection shapes")

    # TODO 1. Fill in fused_m_limit. See the lesson README.
    fused_m_limit = None
    if fused_m_limit is None:
        raise NotImplementedError("Fill in fused_m_limit.")
    if m > fused_m_limit:
        return None

    # TODO 2. Fill in m_bucket. See the lesson README.
    m_bucket = None
    if m_bucket is None:
        raise NotImplementedError("Fill in m_bucket.")
    return configs[m_bucket]


def matmul_mxfp4_tuned(a, b_packed, b_scales, *, out=None, config=None):
    """Multiply BF16 A by checkpoint-native MXFP4 B with the measured schedules."""
    inputs = (
        ("a", a, torch.bfloat16),
        ("b_packed", b_packed, torch.uint8),
        ("b_scales", b_scales, torch.uint8),
    )
    for name, tensor, dtype in inputs:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if (
            tensor.ndim != 2
            or tensor.layout != torch.strided
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous two-dimensional GPU tensor")
        if tensor.device != a.device:
            raise ValueError("All inputs must be on the same device")

    m, k = a.shape
    n = b_packed.shape[0]
    if config is None:
        config = select_config((m, n, k))
    if config is not None:
        return matmul_mxfp4_w4a16(a, b_packed, b_scales, out=out, config=config)

    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    arch = torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1152"):
        raise RuntimeError(f"This lesson requires gfx1151/gfx1152; detected {arch}")
    if torch.is_grad_enabled() and a.requires_grad:
        raise RuntimeError("matmul_mxfp4_tuned does not support autograd")
    if out is not None:
        if (
            not isinstance(out, torch.Tensor)
            or out.shape != (m, n)
            or out.dtype != a.dtype
            or out.device != a.device
            or out.layout != torch.strided
            or not out.is_contiguous()
            or out.is_neg()
        ):
            raise ValueError("out must be a contiguous BF16 (M,N) matrix on A's device")
        if torch.is_grad_enabled() and out.requires_grad:
            raise RuntimeError("matmul_mxfp4_tuned does not support autograd")
        start = out.data_ptr()
        stop = start + out.numel() * out.element_size()
        for name, tensor, _ in inputs:
            tensor_start = tensor.data_ptr()
            tensor_stop = tensor_start + tensor.numel() * tensor.element_size()
            if start < tensor_stop and tensor_start < stop:
                raise ValueError(f"out must not overlap {name}")

    b = dequantize_mxfp4(b_packed, b_scales, k)
    return torch.mm(a, b.T, out=out)


def solve():
    assert select_config((1, *DOWN)) == _DOWN_16
    assert select_config((16, *DOWN)) == _DOWN_16
    assert select_config((17, *DOWN)) == _M32
    assert select_config((33, *DOWN)) == _DOWN_64
    assert select_config((128, *DOWN)) == _DOWN_128
    assert select_config((128, *GATE_UP)) == _GATE_UP_128
    for projection in (DOWN, GATE_UP):
        assert select_config((129, *projection)) == _LARGE
        assert select_config((512, *projection)) == _LARGE
        assert select_config((513, *projection)) is None

    a_small = torch.ones((3, 32), dtype=torch.bfloat16, device="cuda")
    packed_small = torch.full((17, 16), 0x22, dtype=torch.uint8, device="cuda")
    scales_small = torch.full((17, 1), 127, dtype=torch.uint8, device="cuda")
    register_config = replace(default_config((3, 17, 32)), right_in_registers=True)
    small = matmul_mxfp4_tuned(
        a_small, packed_small, scales_small, config=register_config
    )
    torch.testing.assert_close(small, torch.full_like(small, 32), rtol=0, atol=0)

    for m, (n, k) in ((512, DOWN), (513, GATE_UP)):
        a = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
        a[:, 32] = 1
        a[256:, 31] = 1
        b_packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
        b_scales = torch.full((n, k // 32), 127, dtype=torch.uint8, device="cuda")
        b_scales[:, 0] = 126
        b_scales[::2, 1] = 128

        storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
        c = storage[:-16].view(m, n)
        assert matmul_mxfp4_tuned(a, b_packed, b_scales, out=c) is c
        torch.cuda.synchronize()

        expected = torch.ones_like(c)
        expected[:, ::2] = 2
        expected[256:] += 0.5
        torch.testing.assert_close(c, expected, rtol=0, atol=0)
        assert (storage[-16:] == -99).all().item()

    return (
        "Down uses fused at M=512 and gate/up uses two launches at M=513. "
        "C[0,0] = 2.0 and C[256,0] = 2.5 in both."
    )


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
