# SPDX-License-Identifier: MIT
"""Dense MXFP4, M=256. Adapted from ROCm/aiter fa5432ae (pipeline.py)."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf
from flydsl.expr.typing import Vector

M, N, K = 256, 5120, 5120
MX_BLOCK_K = 32


@dataclass(frozen=True)
class RepackedWeights:
    words: torch.Tensor  # split-nibble uint8 [K/8, N, 4]
    scales: torch.Tensor  # uint8 [K/32, N]


def repack_mxfp4_weights(packed, scales):
    """Prepare reusable contiguous copies on the checkpoint tensors' device."""
    if not isinstance(packed, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise TypeError("packed and scales must be tensors")
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("packed and scales must be uint8")
    if packed.device != scales.device or packed.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected two matrices on the same device")
    n, packed_k = packed.shape
    if min(n, packed_k) < 1 or packed_k % 16 or scales.shape != (n, packed_k // 16):
        raise ValueError(
            "expected checkpoint shapes [N,K/2] and [N,K/32] with complete scale groups"
        )
    channel_words = packed.reshape(n, packed_k // 4, 4)
    codes = torch.stack((channel_words & 15, channel_words >> 4), dim=-1).flatten(-2)
    split_words = codes[..., :4] | (codes[..., 4:] << 4)
    word_major = split_words.permute(1, 0, 2)
    scale_major = scales.transpose(0, 1)
    return RepackedWeights(
        word_major.clone(memory_format=torch.contiguous_format),
        scale_major.clone(memory_format=torch.contiguous_format),
    )


def _word_coordinates(word, tile_n):
    local_channel = word % tile_n
    word_in_row = word // tile_n
    return local_channel, word_in_row


def _make_b_loaders(b_packed_buffer, b_scales_buffer, output_group_col, n, k):
    """Build word and scale loads with the same channel mapping."""
    GROUP_TILE_N = 128
    b_thread_layout = fx.make_layout((GROUP_TILE_N, 1), (1, 0))
    b_packed_load = fx.make_copy_atom(fx.rocdl.BufferCopy32b(6), fx.Uint8)
    packed_value_layout = fx.make_layout((1, 4), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        b_thread_layout, packed_value_layout
    )
    b_packed_copy = fx.make_tiled_copy(b_packed_load, packed_copy_tv, packed_copy_tile)
    b_scale_load = fx.make_copy_atom(fx.rocdl.BufferCopy8b(6), fx.Uint8)
    scale_value_layout = fx.make_layout((1, 1), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        b_thread_layout, scale_value_layout
    )
    b_scale_copy = fx.make_tiled_copy(b_scale_load, scale_copy_tv, scale_copy_tile)

    def b_word_tile(buffer, local_channel, first_k, group_k, copy_bytes):
        first_channel = output_group_col * GROUP_TILE_N
        start = ((first_k // group_k) * n + first_channel) * copy_bytes
        return fx.make_view(
            fx.get_iter(buffer) + start,
            fx.make_layout((GROUP_TILE_N, copy_bytes), (copy_bytes, 1)),
        )

    def load_b_packed_word(local_channel, first_k):
        packed_group_view = b_word_tile(b_packed_buffer, local_channel, first_k, 8, 4)
        thread_copy = b_packed_copy.get_slice(local_channel)
        packed_source = thread_copy.partition_S(packed_group_view)
        packed_registers = fx.make_fragment_like(packed_source)
        fx.copy(b_packed_load, packed_source, packed_registers)
        word = fx.Uint32(0)
        for byte_slot in fx.range_constexpr(4):
            byte = fx.Uint8(packed_registers[byte_slot]).to(fx.Uint32)
            word = word | (byte << (8 * byte_slot))
        return word

    def load_b_scale(local_channel, first_k):
        scale_group_view = b_word_tile(
            b_scales_buffer, local_channel, first_k, MX_BLOCK_K, 1
        )
        thread_copy = b_scale_copy.get_slice(local_channel)
        scale_source = thread_copy.partition_S(scale_group_view)
        scale_register = fx.make_fragment_like(scale_source)
        fx.copy(b_scale_load, scale_source, scale_register)
        return fx.Uint8(scale_register[0])

    return load_b_packed_word, load_b_scale


def _lds_slot(relative_tile, buffers):
    slot_index = relative_tile % buffers
    return slot_index


def _slot_view(first_view, slot, slot_stride):
    # Each slot spans all wave groups and preserves their row layouts.
    return fx.make_view(fx.get_iter(first_view) + slot * slot_stride, first_view.layout)


def _bf16_tables(scale_byte, select_bias=False):
    # The BF16 exponent field for codes 1..7 is scale plus [-1, 0, 0, 1, 1, 2, 2].
    # Code zero has zero in both byte tables. Codes 3, 5 and 7 set fraction bit 6.
    scale = scale_byte.to(fx.Uint32)
    parity = scale & 1
    high_base = scale >> 1
    odd = parity != 0
    low_first = odd.select(fx.Uint32(0xC0800000), fx.Uint32(0x40008000))
    low_last = odd.select(fx.Uint32(0xC0804000), fx.Uint32(0x4000C080))
    if select_bias:
        # Reuse the parity predicate to select both packed exponent offsets.
        # This saves VALU instructions in the selected K32 schedules.
        high_first = high_base * 0x01010100 - odd.select(fx.Uint32(0), fx.Uint32(0x100))
        high_last = high_base * 0x01010101 + odd.select(
            fx.Uint32(0x01010101), fx.Uint32(0x01010000)
        )
    else:
        high_first = high_base * 0x01010100 - ((1 - parity) << 8)
        high_last = (high_base + 1) * 0x01010101 - (1 - parity) * 0x00000101
    return low_first, low_last, high_first, high_last


def _lookup_bf16_pairs(codes, low_first, low_last, high_first, high_last):
    selectors = codes & 0x07070707
    low_bytes = fx.Uint32(fx.rocdl.perm_b32(low_last, low_first, selectors))
    high_bytes = fx.Uint32(fx.rocdl.perm_b32(high_last, high_first, selectors))
    signed_high_bytes = high_bytes | ((codes & 0x08080808) << 4)
    # Interleave byte planes into two dwords, each containing two BF16 values.
    return (
        fx.Uint32(
            fx.rocdl.perm_b32(signed_high_bytes, low_bytes, fx.Uint32(0x05010400))
        ),
        fx.Uint32(
            fx.rocdl.perm_b32(signed_high_bytes, low_bytes, fx.Uint32(0x07030602))
        ),
    )


def _decode_edge_word(word, scale_byte):
    # Use the lesson 05 arithmetic with the prepared nibble order.
    low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
    first_codes = word & 0x0F0F0F0F
    last_codes = (word >> 4) & 0x0F0F0F0F
    first_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, first_codes & 0x07070707))
    last_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, last_codes & 0x07070707))
    power = scale_byte - 128
    values = []
    for slot in fx.range_constexpr(8):
        codes, magnitudes = (
            (first_codes, first_magnitudes)
            if slot < 4
            else (last_codes, last_magnitudes)
        )
        shift = 8 * (slot % 4)
        code = (codes >> shift) & 15
        doubled = ((magnitudes >> shift) & 255).to(fx.Float32)
        value = ((code & 8) != 0).select(-doubled, doubled)
        scaled = fx.Float32(
            llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
        )
        scaled = (scale_byte == 255).select(fx.Float32(float("nan")), scaled)
        values.append(scaled.to(fx.BFloat16))
    return tuple(values)


def _decode_bf16_word(split_word, tables):
    first = _lookup_bf16_pairs(split_word, *tables)
    last = _lookup_bf16_pairs(split_word >> 4, *tables)
    return Vector.from_elements([*first, *last], fx.Uint32).bitcast(fx.BFloat16)


def _decode_mxfp4_word(split_word, scale_byte, destination, tables=None):
    normal_scale = (scale_byte >= 2) & (scale_byte <= 252)
    decode = scf.IfOp(normal_scale.ir_value(), [], has_else=True)
    with ir.InsertionPoint(decode.then_block):
        if tables is None:
            tables = _bf16_tables(scale_byte)
        destination.store(_decode_bf16_word(split_word, tables))
        scf.yield_([])
    with ir.InsertionPoint(decode.else_block):
        values = _decode_edge_word(split_word, scale_byte)
        for value_id in fx.range_constexpr(8):
            destination[value_id] = values[value_id]
        scf.yield_([])


def _store_output(c_accum, c_group_view, mma, thread_id_in_wave_group):
    """The fixed projection fills every output tile."""
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
        c_registers[slot] = c_accum[slot].to(fx.BFloat16)
    gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
    reg2gmem_copy_plan = fx.make_tiled_copy_C(gmem_store_16b, mma)
    reg2gmem_thread_copy = reg2gmem_copy_plan.get_slice(thread_id_in_wave_group)
    reg2gmem_source = reg2gmem_thread_copy.retile(c_registers)
    reg2gmem_dest = reg2gmem_thread_copy.partition_D(c_group_view)
    fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)


def _create_staging_views(
    GROUP_TILE_M,
    GROUP_TILE_N,
    STAGE_K,
    A_ROW_LAYOUT,
    B_ROW_LAYOUT,
    LDS_BUFFERS,
):
    A_LDS_STRIDE, B_LDS_STRIDE = A_ROW_LAYOUT[2], B_ROW_LAYOUT[2]

    @fx.struct
    class BothSharedStorage:
        a: fx.Array[fx.BFloat16, LDS_BUFFERS * GROUP_TILE_M * A_LDS_STRIDE, 16]
        b: fx.Array[fx.BFloat16, LDS_BUFFERS * B_LDS_STRIDE * GROUP_TILE_N, 16]

    lds = fx.SharedAllocator().allocate(BothSharedStorage).peek()

    def operand_view(storage, row_layout):
        row_shape, row_strides, _ = row_layout
        return storage.view(fx.make_layout((row_shape, STAGE_K), (row_strides, 1)))

    a_group_staging_view = operand_view(lds.a, A_ROW_LAYOUT)
    b_group_staging_view = operand_view(lds.b, B_ROW_LAYOUT)
    return a_group_staging_view, b_group_staging_view


def _b_offset(row, word_in_row, stage_k):
    # TODO 1. Permute eight-element vectors with the low three bits of the row.
    result = None
    if result is None:
        raise NotImplementedError("Complete _b_offset.")
    return result


@flyc.kernel
def _matmul_pipeline(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    c: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    GROUP_TILE_M = 256
    GROUP_TILE_N = 128
    STAGE_K = 64
    WAVES_M = 2
    WAVES_N = 4
    K_UNROLL = 2
    SPLIT_K = 1
    A_ROW_LAYOUT = ((2, 2, 2, 32), (288, 144, 72, 576), 72)
    B_ROW_LAYOUT = (128, 64, 64)
    LDS_BUFFERS = 1

    MMA_M, MMA_N, MMA_K = 16, 16, 16
    # Each lane decodes two K8 words from each of two K32 scale groups.
    WORDS_PER_SCALE = 2
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    thread_id_in_wave_group = fx.thread_idx.x
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )

    def lds_barrier():
        fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)

    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_packed_buffer = fx.rocdl.make_buffer_tensor(b_packed, max_size=False)
    b_scales_buffer = fx.rocdl.make_buffer_tensor(b_scales, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    rows = m
    a_global_view = fx.make_view(
        fx.get_iter(a_buffer),
        fx.make_layout((rows, k), (k, 1)),
    )
    c_global_view = fx.make_view(
        fx.get_iter(c_buffer),
        fx.make_layout((rows, n), (n, 1)),
    )
    # M fits one tile. Consecutive workgroups cover neighboring columns.
    block_row = 0
    block_col = fx.block_idx.x
    c_block_tiles = fx.flat_divide(c_global_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    a_block_tiles = fx.flat_divide(a_global_view, (GROUP_TILE_M, STAGE_K))
    mma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, fx.BFloat16, fx.Float32)
    )
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    copy_128b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    copy_16b = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    load_b_packed_word, load_b_scale = _make_b_loaders(
        b_packed_buffer, b_scales_buffer, block_col, n, k
    )
    a_group_staging_view, b_group_staging_view = _create_staging_views(
        GROUP_TILE_M,
        GROUP_TILE_N,
        STAGE_K,
        A_ROW_LAYOUT,
        B_ROW_LAYOUT,
        LDS_BUFFERS,
    )
    swizzle = fx.static(fx.SwizzleType.get(3, 3, 3))
    layout = fx.make_composed_layout(swizzle, 0, b_group_staging_view.layout)
    b_group_staging_view = fx.make_view(fx.get_iter(b_group_staging_view), layout)
    A_SLOT_STRIDE = GROUP_TILE_M * A_ROW_LAYOUT[2]
    B_SLOT_STRIDE = GROUP_TILE_N * B_ROW_LAYOUT[2]
    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    c_accum.fill(0)
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    a_staging_thread_layout = fx.make_ordered_layout(
        (THREADS_PER_GROUP // (STAGE_K // 8), STAGE_K // 8),
        (1, 0),
    )
    a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
        a_staging_thread_layout, staging_value_layout
    )
    a_staging_thread_copy = fx.make_tiled_copy(
        copy_128b, a_staging_copy_tv, a_staging_copy_tile
    ).get_slice(thread_id_in_wave_group)
    a_staging_destination = a_staging_thread_copy.partition_D(a_group_staging_view)
    a_staging_fragment = fx.make_fragment_like(a_staging_destination)

    a_global_thread_copy = fx.make_tiled_copy(
        a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
    ).get_slice(thread_id_in_wave_group)
    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)
    # Distribute the (channel, eight-weight K word) pairs over the staging lanes.
    WORDS_PER_CHANNEL = STAGE_K // 8
    WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
    b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)
    b_scale_staging_fragment = fx.make_rmem_tensor(
        WORDS_PER_THREAD // WORDS_PER_SCALE, fx.Uint8
    )
    lds_read = copy_128b
    CHUNK_TILE_M = GROUP_TILE_M
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (CHUNK_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    a_lds2reg_thread_copy = fx.make_tiled_copy_A(lds_read, mma).get_slice(
        thread_id_in_wave_group
    )
    a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)
    b_group_staging_tiled = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, MMA_K))

    # One K=16 slice of B determines the operand register shape.
    b_group_staging_initial_view = fx.slice(b_group_staging_tiled, (None, None, 0, 0))

    b_group_staging2reg_copy_plan = fx.make_tiled_copy_B(lds_read, mma)

    b_lds2reg_thread_copy = b_group_staging2reg_copy_plan.get_slice(
        thread_id_in_wave_group
    )

    b_r_tile = thread_mma.make_fragment_B(b_group_staging_initial_view)

    b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

    def prefetch_b_for_lds(stage_first_k):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
            local_channel, word_in_row = _word_coordinates(word, GROUP_TILE_N)
            first_k = stage_first_k + word_in_row * 8
            b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)
            if fx.const_expr(slot % WORDS_PER_SCALE == 0):
                b_scale_staging_fragment[slot // WORDS_PER_SCALE] = load_b_scale(
                    local_channel, first_k
                )

    def load_stage(tile_k):
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
        a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
        a_group_view = fx.slice(a_group_tiles, (None, None, 0, 0))
        a_source = a_global_thread_copy.partition_S(a_group_view)
        stage_first_k = tile_k * STAGE_K
        prefetch_b_for_lds(stage_first_k)
        fx.copy(a_gmem_load, a_source, a_global_destination)

    def b_stage_word_view(word):
        row, word_in_row = _word_coordinates(word, GROUP_TILE_N)
        offset = _b_offset(row, word_in_row, STAGE_K)
        return fx.make_view(
            fx.get_iter(b_group_staging_view) + offset, fx.make_layout(8, 1)
        )

    def decode_b_stage_to_registers():
        decoded_words = []
        for scale_slot in fx.range_constexpr(WORDS_PER_THREAD // WORDS_PER_SCALE):
            scale_byte = fx.Uint8(b_scale_staging_fragment[scale_slot]).to(fx.Int32)
            tables = _bf16_tables(scale_byte)
            for within_scale in fx.range_constexpr(WORDS_PER_SCALE):
                slot = scale_slot * WORDS_PER_SCALE + within_scale
                packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                _decode_mxfp4_word(packed_word, scale_byte, decoded_word, tables)
                decoded_words.append(decoded_word.load())
        return tuple(decoded_words)

    def publish_b_to_lds(buffer_slot, decoded_words):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
            b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
            b_decoded_fragment.store(decoded_words[slot])
            b_lds_destination = _slot_view(
                b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
            )
            fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)

    def publish_stage(buffer_slot, decoded_b_stage):
        a_lds_destination = _slot_view(
            a_staging_destination, buffer_slot, A_SLOT_STRIDE
        )
        fx.copy(copy_128b, a_staging_fragment, a_lds_destination)
        publish_b_to_lds(buffer_slot, decoded_b_stage)
        lds_barrier()

    def a_chunk_source(a_slot_tiled, inner_k, chunk):
        a_mma_view = fx.slice(a_slot_tiled, (None, None, chunk, inner_k))
        return a_lds2reg_thread_copy.partition_S(a_mma_view)

    def compute_stage(buffer_slot):
        b_slot_tiled = _slot_view(b_group_staging_tiled, buffer_slot, B_SLOT_STRIDE)
        a_slot_tiled = _slot_view(a_group_staging_tiled, buffer_slot, A_SLOT_STRIDE)
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            b_mma_view = fx.slice(b_slot_tiled, (None, None, 0, inner_k))
            b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
            a_source = a_chunk_source(a_slot_tiled, inner_k, 0)
            fx.copy(copy_16b, a_source, a_r_destination)
            fx.copy(copy_16b, b_source, b_r_destination)
            fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K).value
    initial_tile_k = 0
    load_stage(initial_tile_k)
    decoded_initial_b = decode_b_stage_to_registers()
    publish_stage(0, decoded_initial_b)

    def advance(relative_tile, slot_tile):
        load_stage(initial_tile_k + relative_tile)
        decoded_next_b = decode_b_stage_to_registers()
        compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
        lds_barrier()
        publish_stage(_lds_slot(slot_tile, LDS_BUFFERS), decoded_next_b)

    last_tile = tiles_per_split - 1
    full_groups, tail_stages = divmod(last_tile, K_UNROLL)
    for group_k in range(full_groups):
        for step in fx.range_constexpr(K_UNROLL):
            relative_tile = group_k * K_UNROLL + step + 1
            advance(relative_tile, step + 1)
    for tail in fx.range_constexpr(tail_stages):
        relative_tile = full_groups * K_UNROLL + tail + 1
        advance(relative_tile, relative_tile)
    compute_stage(_lds_slot(last_tile, LDS_BUFFERS))
    lds_barrier()

    _store_output(c_accum, c_group_view, mma, thread_id_in_wave_group)


@flyc.jit
def _launch(
    a: fx.Tensor, words: fx.Tensor, scales: fx.Tensor, out: fx.Tensor, stream: fx.Stream
):
    _matmul_pipeline(a, words, scales, out, M, N, K).launch(
        grid=(N // 128, 1, 1), block=(256, 1, 1), stream=stream
    )


def matmul_mxfp4_repacked(a, prepared, *, out=None):
    """Run this lesson's fixed projection on the current ROCm stream."""
    if (
        not a.is_cuda
        or torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
        != "gfx1151"
    ):
        raise ValueError("This schedule targets gfx1151")
    if out is None:
        out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    for tensor, shape, dtype in (
        (a, (M, K), torch.bfloat16),
        (prepared.words, (K // 8, N, 4), torch.uint8),
        (prepared.scales, (K // 32, N), torch.uint8),
        (out, (M, N), torch.bfloat16),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != a.device
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                f"Expected aligned contiguous {dtype} {shape} on {a.device}"
            )
    _launch(
        a,
        prepared.words,
        prepared.scales,
        out,
        fx.Stream(torch.cuda.current_stream(a.device)),
    )
    return out


def solve():
    assert _b_offset(5, 2, 64) == 376
    torch.manual_seed(7)
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    packed = torch.randint(256, (N, K // 2), dtype=torch.uint8, device="cuda")
    scales = torch.randint(124, 130, (N, K // 32), dtype=torch.uint8, device="cuda")
    prepared = repack_mxfp4_weights(packed, scales)
    actual = matmul_mxfp4_repacked(a, prepared)
    # Independent reference reads checkpoint nibbles in their original order.
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(N, K)
    dense = levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
    dense *= (scales.float() - 127).exp2().repeat_interleave(32, dim=1)
    expected = (a.float() @ dense.T).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.03125)
    print(f"PASS M={M} N={N} K={K}")


if __name__ == "__main__":
    try:
        solve()
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
