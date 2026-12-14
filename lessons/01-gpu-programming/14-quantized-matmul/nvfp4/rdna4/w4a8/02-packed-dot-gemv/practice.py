# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""NVFP4 W4A8 on RDNA 4, adapted from the RDNA 3 packed dot kernel."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

GROUP_K = 16
TILE_N, TILE_K = 64, 64


@dataclass(frozen=True)
class RepackedWeights:
    packed: torch.Tensor
    scales: torch.Tensor
    channels: int
    k: int
    multiplier: torch.Tensor


def _tile_groups(rows, width):
    n, columns = rows.shape
    if n % TILE_N or columns % width:
        rows = torch.nn.functional.pad(rows, (0, (-columns) % width, 0, (-n) % TILE_N))
    n_tiles = rows.shape[0] // TILE_N
    k_tiles = rows.shape[1] // width
    channel_first_tiles = rows.reshape(n_tiles, TILE_N, k_tiles, width)
    tiles = channel_first_tiles.transpose(1, 2)
    return tiles.clone(memory_format=torch.contiguous_format)


def _check_tensor(name, tensor, dtype, rank, device):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if (
        tensor.ndim != rank
        or tensor.device != device
        or tensor.layout != torch.strided
        or not tensor.is_contiguous()
        or tensor.is_neg()
    ):
        raise ValueError(f"{name} must be a contiguous rank-{rank} tensor on {device}")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError("NVFP4 dequantization does not support autograd")


def repack_nvfp4_weights(packed, scales, tensor_scale, *, scale_is_divisor=False):
    """Prepare matching weight and scale panels. Apply the multiplier at output."""
    if not isinstance(packed, torch.Tensor):
        raise TypeError("packed must be a uint8 tensor")
    device = packed.device
    _check_tensor("packed", packed, torch.uint8, 2, device)
    if isinstance(scales, torch.Tensor) and scales.dtype == torch.float8_e4m3fn:
        scales = scales.view(torch.uint8)
    _check_tensor("scales", scales, torch.uint8, 2, device)
    if not isinstance(tensor_scale, torch.Tensor) or tensor_scale.shape not in (
        (),
        (1,),
    ):
        raise ValueError("tensor_scale must be an FP32 scalar or length-one tensor")
    _check_tensor(
        "tensor_scale", tensor_scale, torch.float32, tensor_scale.ndim, device
    )

    n, half_k = packed.shape
    k = 2 * half_k
    if min(n, k) <= 0 or k % GROUP_K or scales.shape != (n, k // GROUP_K):
        raise ValueError(
            "expected [N,K/2] weights and [N,K/16] scales with complete K16 groups"
        )
    multiplier = tensor_scale.reciprocal() if scale_is_divisor else tensor_scale
    words = packed.reshape(*packed.shape[:-1], -1, 4)
    b0, b1, b2, b3 = words.unbind(-1)
    first_byte = (b0 & 15) | (b2 << 4)
    second_byte = (b0 >> 4) | (b2 & 240)
    split_nibbles = torch.stack(
        (
            first_byte,
            second_byte,
            (b1 & 15) | (b3 << 4),
            (b1 >> 4) | (b3 & 240),
        ),
        dim=-1,
    ).reshape_as(packed)

    return RepackedWeights(
        _tile_groups(split_nibbles, TILE_K // 2),
        _tile_groups(scales, TILE_K // GROUP_K),
        n,
        k,
        multiplier.reshape(1),
    )


@dataclass(frozen=True)
class Config:
    group_tile_m: int = 1
    group_tile_n: int = 8
    stage_k: int = 512
    waves_per_group_n: int = 4
    k_unroll: int = 1
    right_cache_modifier: int = 0
    left_cache_modifier: int = 0
    lanes_per_column: int = 4

    def validate(self):
        if (
            self.group_tile_m not in (1, 2, 4, 8, 16)
            or self.group_tile_n not in (1, 2, 4, 8, 16, 32, 64)
            or self.waves_per_group_n not in (1, 2, 4, 8)
            or self.lanes_per_column not in (2, 4, 8, 16, 32)
            or self.group_tile_n < 32 // self.lanes_per_column
        ):
            raise ValueError("expected power-of-two tiles covering at least one wave")
        columns_per_wave = 32 // self.lanes_per_column
        waves_n = min(self.waves_per_group_n, self.group_tile_n // columns_per_wave)
        waves_k = self.waves_per_group_n // waves_n
        if self.stage_k <= 0 or self.stage_k % (16 * waves_k * self.lanes_per_column):
            raise ValueError("stage K must tile the K16 groups across all K lanes")
        if self.k_unroll not in (1, 2, 4, 8, 16):
            raise ValueError("k_unroll must be 1, 2, 4, 8, or 16")
        if self.left_cache_modifier not in range(
            8
        ) or self.right_cache_modifier not in range(8):
            raise ValueError("gfx12 cache modifiers must fit three bits")


# fmt: off
# BEGIN R9700 PRESETS
_PRESETS = {
    (1, 5120, 17408): Config(1, 16, 128, 4, 1, 0, 0, 2),
    (2, 5120, 17408): Config(2, 8, 256, 1, 1, 0, 0, 4),
    (4, 5120, 17408): Config(4, 8, 256, 1, 1, 0, 0, 8),
    (8, 5120, 17408): Config(8, 16, 128, 4, 1, 0, 2, 2),
    (16, 5120, 17408): Config(8, 16, 128, 1, 1, 0, 0, 4),
    (1, 17408, 5120): Config(1, 4, 2048, 8, 1, 4, 4, 8),
    (2, 17408, 5120): Config(2, 8, 512, 4, 1, 0, 0, 4),
    (4, 17408, 5120): Config(4, 8, 256, 4, 1, 4, 4, 4),
    (8, 17408, 5120): Config(8, 8, 1024, 8, 1, 4, 4, 4),
    (16, 17408, 5120): Config(16, 8, 256, 4, 1, 2, 0, 4),
}
# END R9700 PRESETS
# fmt: on


def default_config(m, n, k):
    return _PRESETS.get((m, n, k)) or _inherited(m, n, k)


def _inherited(m, n, k):
    """Apply the original RDNA 3 dot schedules, keeping dot active for every lesson case."""
    num_cu = 20
    tiny = n <= 8 * num_cu
    short_projection = tiny and k <= 5632
    small_grid_deep_k = 128 * num_cu <= n < 192 * num_cu and k > 8192
    tile_m = min(4 if tiny else 8, 1 << (m - 1).bit_length())
    dot = Config(group_tile_m=tile_m)
    if m == 1:
        return _select_dot_decode(dot, n, k, num_cu)
    if tiny:
        if 5 <= m <= 8 and not short_projection:
            return replace(
                dot,
                group_tile_m=8,
                group_tile_n=2,
                stage_k=4096,
                waves_per_group_n=8,
                lanes_per_column=16,
                k_unroll=2,
                right_cache_modifier=2,
            )
        if 13 <= m <= 16 and m % 4:
            return replace(
                dot,
                group_tile_m=8,
                group_tile_n=2,
                stage_k=1024,
                lanes_per_column=16,
                k_unroll=2,
                right_cache_modifier=2,
            )
        return replace(
            dot,
            group_tile_n=4,
            stage_k=1024,
            waves_per_group_n=8 if m >= 9 else 4,
            lanes_per_column=8,
            k_unroll=1 if m >= 9 else 2,
            right_cache_modifier=2,
        )
    if n <= 48 * num_cu:
        return replace(dot, group_tile_n=4, lanes_per_column=8)
    if m == 4 and n <= 64 * num_cu and 6144 <= k <= 8192 and k % 256 == 0:
        return replace(dot, waves_per_group_n=8, right_cache_modifier=2)
    if m >= 5 and n <= 64 * num_cu and 5632 <= k <= 8192:
        return replace(dot, stage_k=1024, waves_per_group_n=8, right_cache_modifier=2)
    if small_grid_deep_k:
        return replace(
            dot,
            group_tile_n=4,
            stage_k=1024,
            waves_per_group_n=8,
            lanes_per_column=8,
            right_cache_modifier=2,
        )
    if m >= 5 and (k % 512 == 256 or n >= 672 * num_cu and k <= 5632):
        return replace(dot, stage_k=256, right_cache_modifier=2)
    if n >= 1408 * num_cu:
        return replace(dot, stage_k=256)
    return dot


def _select_dot_decode(dot: Config, n: int, k: int, num_cu: int) -> Config:
    dot = replace(dot, right_cache_modifier=2)
    if n <= 8 * num_cu:
        return replace(
            dot, group_tile_n=2, stage_k=1024, lanes_per_column=16, k_unroll=2
        )
    if 128 * num_cu <= n < 1024 * num_cu and k % 512 == 256:
        return replace(dot, group_tile_n=16, stage_k=256, waves_per_group_n=2)
    if k >= 12288 and n > 64 * num_cu:
        short_stage = k % 2048 != 0
        return replace(
            dot,
            stage_k=512 if short_stage else 1024,
            lanes_per_column=4 if short_stage else 8,
            waves_per_group_n=8,
            k_unroll=2,
        )
    if 64 * num_cu <= n < 384 * num_cu or n >= 1024 * num_cu and k <= 4096:
        deep_stage = 3072 < k <= 8192 and n < 384 * num_cu
        return replace(
            dot,
            group_tile_n=4,
            lanes_per_column=8,
            waves_per_group_n=4 if k <= 3072 else 8,
            stage_k=2048 if deep_stage else 1024,
            k_unroll=2 if n < 128 * num_cu and k % 4096 == 0 else 1,
        )
    return replace(
        dot, waves_per_group_n=8, stage_k=512 if n >= 1024 * num_cu else 1024
    )


_compiled_dots: dict[
    tuple[torch.device, int, int, int, int, Config], Callable[..., None]
] = {}


def _lookup(word):
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    selectors = word & 0x07070707
    first = fx.Uint32(fx.rocdl.perm_b32(high, low, selectors)) | (
        (word & 0x08080808) << 4
    )
    second = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    return first, second


def _load_multiplier(multiplier):
    multiplier = fx.make_view(fx.get_iter(multiplier), fx.make_layout(1, 1))
    factor = fx.make_fragment_like(multiplier)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32), multiplier, factor)
    return fx.Float32(factor[0])


def _scale_value(byte):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [byte.ir_value(), fx.Int32(0).ir_value()],
            [],
            [],
        )
    )


def _dot4(left, right, acc):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.dot4.f32.fp8.fp8",
            [fx.Uint32(left).ir_value(), right.ir_value(), acc.ir_value()],
            [],
            [],
        )
    )


def _accumulate(acc, partial, scale):
    # TODO 1. Fill in updated. See the lesson README.
    updated = None
    if updated is None:
        raise NotImplementedError("Fill in updated.")
    return updated


@flyc.kernel
def _rdna4_nvfp4_dot(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    multiplier: fx.Tensor,
    out: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_PER_GROUP_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LANES_PER_COLUMN: fx.Constexpr,
):
    columns_per_wave = 32 // LANES_PER_COLUMN
    waves_n = min(WAVES_PER_GROUP_N, GROUP_TILE_N // columns_per_wave)
    waves_k = WAVES_PER_GROUP_N // waves_n
    rows_per_wave_m = min(m, GROUP_TILE_M)
    # Use buffer bounds when the cost of the row predicates repeats across
    # several four-row tiles. Shorter grids skip the inactive loads.
    use_row_bounds = GROUP_TILE_M == 4 and m > 4 * GROUP_TILE_M
    mask_m = not use_row_bounds and m % GROUP_TILE_M != 0 and m > GROUP_TILE_M

    columns_per_slot = columns_per_wave * waves_n
    column_slots = GROUP_TILE_N // columns_per_slot
    accumulator_slots = rows_per_wave_m * column_slots
    k_lanes = LANES_PER_COLUMN * waves_k
    groups_per_stage = STAGE_K // 16
    chunks_per_stage = groups_per_stage // k_lanes
    n_panels = fx.get_scalar(fx.ceil_div(n, 64))
    k_tiles = fx.get_scalar(fx.ceil_div(k, 64))
    k_groups = k // 16
    # Bind each operand to its full logical view before selecting block tiles.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    weight_buffer = fx.rocdl.make_buffer_tensor(weights, max_size=False)
    scale_buffer = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    factor = _load_multiplier(multiplier)
    out_buffer = fx.rocdl.make_buffer_tensor(out, max_size=False)
    a_global_view = fx.make_view(fx.get_iter(a_buffer), fx.make_layout((m, k), (k, 1)))
    c_global_view = fx.make_view(
        fx.get_iter(out_buffer), fx.make_layout((m, n), (n, 1))
    )
    weight_panels = fx.make_view(
        fx.get_iter(weight_buffer),
        fx.make_layout((n_panels, k_tiles, 64, 32), (k_tiles * 2048, 2048, 32, 1)),
    )
    scale_panels = fx.make_view(
        fx.get_iter(scale_buffer),
        fx.make_layout((n_panels, k_tiles, 64, 4), (k_tiles * 256, 256, 4, 1)),
    )
    # Columns run within an N64 panel first, and scale groups within a K64 tile.
    packed_columns = (64, n_panels)
    packed_k_groups = (4, k_tiles)
    b_global_view = fx.make_view(
        fx.get_iter(weight_panels),
        fx.make_layout(
            (packed_columns, packed_k_groups, 8),
            ((32, k_tiles * 2048), (8, 2048), 1),
        ),
    )
    scale_global_view = fx.make_view(
        fx.get_iter(scale_panels),
        fx.make_layout(
            (packed_columns, packed_k_groups, 1),
            ((4, k_tiles * 256), (1, 256), 1),
        ),
    )

    # Expose one K16 group as the innermost axis for the activation copy.
    a_k16_view = fx.make_view(
        fx.get_iter(a_global_view),
        fx.make_layout((m, k_groups, 16), (k, 16, 1)),
    )

    blocks_m = fx.get_scalar(fx.ceil_div(m, GROUP_TILE_M))
    blocks_n = fx.get_scalar(fx.ceil_div(n, GROUP_TILE_N))
    block_layout = fx.make_ordered_layout((blocks_m, blocks_n), (1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    output_group_row = fx.get_scalar(block_coords[0])
    output_group_column = fx.get_scalar(block_coords[1])
    first_row = output_group_row * GROUP_TILE_M
    column_start = output_group_column * GROUP_TILE_N
    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    wave_k = wave // waves_n
    wave_n = wave % waves_n
    lane_k = lane % LANES_PER_COLUMN
    lane_n = lane // LANES_PER_COLUMN
    local_column = wave_n * columns_per_wave + lane_n
    first_column = column_start + local_column
    lane_group = wave_k * LANES_PER_COLUMN + lane_k

    a_global_tiles = fx.flat_divide(a_k16_view, (1, k_lanes, 16))
    b_global_tiles = fx.flat_divide(b_global_view, (GROUP_TILE_N, k_lanes, 8))
    scale_global_tiles = fx.flat_divide(scale_global_view, (GROUP_TILE_N, k_lanes, 1))
    c_global_tiles = fx.flat_divide(c_global_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(
        c_global_tiles, (None, None, output_group_row, output_group_column)
    )
    c_scalar_tiles = fx.flat_divide(c_group_view, (1, 1))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.Uint8)
    load_weight = fx.make_copy_atom(
        fx.rocdl.BufferCopy64b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
    load_scale = fx.make_copy_atom(
        fx.rocdl.BufferCopy8b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
    store_c = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)

    # A's K thread slice is shared by all lanes with the same K16 group.
    a_thread_layout = fx.make_ordered_layout((k_lanes, 1), (0, 1))
    a_value_layout = fx.make_ordered_layout((1, 16), (1, 0))
    a_tile, a_tv = fx.make_layout_tv(a_thread_layout, a_value_layout)
    a_plan = fx.make_tiled_copy(load_a, a_tv, a_tile)
    a_thread_copy = a_plan.get_slice(lane_group)
    a_model = fx.slice(a_global_tiles, (0, None, None, 0, 0, 0))
    a_registers = fx.make_fragment_like(a_thread_copy.partition_S(a_model))
    a_destination = a_thread_copy.retile(a_registers)

    # K16 groups come in fours inside each physical K64 tile of the repack.
    b_thread_layout = fx.make_ordered_layout((columns_per_slot, k_lanes, 1), (1, 0, 2))
    weight_value_layout = fx.make_ordered_layout((1, 1, 8), (2, 1, 0))
    weight_tile, weight_tv = fx.make_layout_tv(b_thread_layout, weight_value_layout)
    weight_plan = fx.make_tiled_copy(load_weight, weight_tv, weight_tile)
    scale_value_layout = fx.make_ordered_layout((1, 1, 1), (2, 1, 0))
    scale_tile, scale_tv = fx.make_layout_tv(b_thread_layout, scale_value_layout)
    scale_plan = fx.make_tiled_copy(load_scale, scale_tv, scale_tile)
    copy_lane = fx.get_scalar(
        fx.crd2idx((local_column, lane_group, 0), b_thread_layout)
    )
    weight_thread_copy = weight_plan.get_slice(copy_lane)
    scale_thread_copy = scale_plan.get_slice(copy_lane)
    weight_model = fx.slice(b_global_tiles, (None, None, None, 0, 0, 0))
    scale_model = fx.slice(scale_global_tiles, (None, None, None, 0, 0, 0))
    weight_registers = fx.make_fragment_like(
        weight_thread_copy.partition_S(weight_model)
    )
    scale_registers = fx.make_fragment_like(scale_thread_copy.partition_S(scale_model))
    weight_destination = weight_thread_copy.retile(weight_registers)
    scale_destination = scale_thread_copy.retile(scale_registers)
    if fx.const_expr(waves_k > 1):
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
    accum = fx.make_rmem_tensor(accumulator_slots, fx.Float32)
    activation = fx.make_rmem_tensor(rows_per_wave_m * 4, fx.Uint32)
    accum.fill(0)

    def load_a_row(row, k_chunk):
        source = fx.slice(a_global_tiles, (0, None, None, first_row + row, k_chunk, 0))
        fx.copy(load_a, a_thread_copy.partition_S(source), a_destination)

    def save_a_words(row):
        words = a_registers.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(4):
            activation[row * 4 + word] = words[word]

    def load_a_register_rows(k_chunk):
        if fx.const_expr(mask_m):
            activation.fill(0)
        for row in fx.range_constexpr(rows_per_wave_m):
            if fx.const_expr(mask_m):
                if first_row + row < m:
                    load_a_row(row, k_chunk)
                    save_a_words(row)
            else:
                load_a_row(row, k_chunk)
                save_a_words(row)

    def load_packed_b(k_chunk):
        chunk = (None, None, None, output_group_column, k_chunk, 0)
        weight_view = fx.slice(b_global_tiles, chunk)
        scale_view = fx.slice(scale_global_tiles, chunk)
        weight_source = weight_thread_copy.partition_S(weight_view)
        scale_source = scale_thread_copy.partition_S(scale_view)
        fx.copy(load_weight, weight_source, weight_destination)
        fx.copy(load_scale, scale_source, scale_destination)

    def compute_chunk(first_k_group):
        k_chunk = first_k_group // k_lanes
        load_a_register_rows(k_chunk)
        load_packed_b(k_chunk)
        words = weight_registers.load().bitcast(fx.Uint32)
        scale_bytes = scale_registers.load()

        for slot in fx.range_constexpr(column_slots):
            scale = _scale_value(fx.Int32(scale_bytes[slot]) & 255)
            w0, w1 = _lookup(fx.Uint32(words[slot * 2]))
            w2, w3 = _lookup(fx.Uint32(words[slot * 2 + 1]))
            for row in fx.range_constexpr(rows_per_wave_m):
                base = row * 4
                first = _dot4(activation[base], w0, fx.Float32(0))
                second = _dot4(activation[base + 1], w1, first)
                third = _dot4(activation[base + 2], w2, second)
                partial = _dot4(activation[base + 3], w3, third)
                index = row * column_slots + slot
                accum[index] = _accumulate(accum[index], partial, scale)

    def compute_stage(first_group, chunk_count, mask_k):
        for slot in fx.range_constexpr(chunk_count):
            first_k_group = first_group + slot * k_lanes
            if fx.const_expr(mask_k):
                if first_k_group + lane_group < k_groups:
                    compute_chunk(first_k_group)
            else:
                compute_chunk(first_k_group)

    full_stages, tail_groups = divmod(k_groups, groups_per_stage)
    unrolled_groups, tail_stages = divmod(full_stages, K_UNROLL)
    for stage_group in range(unrolled_groups):
        for step in fx.range_constexpr(K_UNROLL):
            compute_stage(
                (stage_group * K_UNROLL + step) * groups_per_stage,
                chunks_per_stage,
                False,
            )
    for step in fx.range_constexpr(tail_stages):
        compute_stage(
            (unrolled_groups * K_UNROLL + step) * groups_per_stage,
            chunks_per_stage,
            False,
        )
    if fx.const_expr(tail_groups != 0):
        first_tail_group = full_stages * groups_per_stage
        tail_chunks = fx.get_scalar(fx.ceil_div(tail_groups, k_lanes))
        compute_stage(first_tail_group, tail_chunks, True)

    for row in fx.range_constexpr(rows_per_wave_m):
        for slot in fx.range_constexpr(column_slots):
            total = accum[row * column_slots + slot]
            for step in fx.range_constexpr(LANES_PER_COLUMN.bit_length() - 1):
                total = total + fx.Float32(fx.gpu.shuffle_xor(total, 1 << step, 32))
            accum[row * column_slots + slot] = total

    def store_result(row, column_in_block, value):
        fragment = fx.make_rmem_tensor(1, fx.BFloat16)
        fragment[0] = (value * factor).to(fx.BFloat16)
        destination = fx.slice(c_scalar_tiles, (None, 0, row, column_in_block))
        fx.copy(store_c, fragment, destination)

    def store_output():
        for row in fx.range_constexpr(rows_per_wave_m):
            for slot in fx.range_constexpr(column_slots):
                column_offset = slot * columns_per_slot
                if fx.const_expr(use_row_bounds):
                    # C discards whole rows beyond M. N tails can alias
                    # the next row and still require a predicate.
                    valid = fx.Boolean(True)
                    if fx.const_expr(n % GROUP_TILE_N != 0):
                        valid = first_column + column_offset < n
                else:
                    valid = (first_row + row < m) & (first_column + column_offset < n)
                if valid:
                    store_result(
                        row,
                        local_column + column_offset,
                        accum[row * column_slots + slot],
                    )

    if fx.const_expr(waves_k == 1):
        if lane_k == 0:
            store_output()
    else:
        # One LDS exchange combines K partials from different waves.
        storage = shared.allocate(
            fx.Array[fx.Float32, waves_k * GROUP_TILE_M * GROUP_TILE_N, 16]
        ).peek()
        wave_partials = storage.view(
            fx.make_layout(
                (waves_k, GROUP_TILE_M, GROUP_TILE_N),
                (
                    GROUP_TILE_M * GROUP_TILE_N,
                    GROUP_TILE_N,
                    1,
                ),
            )
        )
        if lane_k == 0:
            for row in fx.range_constexpr(rows_per_wave_m):
                for slot in fx.range_constexpr(column_slots):
                    wave_partials[
                        wave_k,
                        row,
                        local_column + slot * columns_per_slot,
                    ] = accum[row * column_slots + slot]
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        if (wave_k == 0) & (lane_k == 0):
            for row in fx.range_constexpr(rows_per_wave_m):
                for slot in fx.range_constexpr(column_slots):
                    total = fx.Float32(0)
                    for part in fx.range_constexpr(waves_k):
                        total += wave_partials[
                            part,
                            row,
                            local_column + slot * columns_per_slot,
                        ]
                    accum[row * column_slots + slot] = total
            store_output()


@flyc.jit
def _launch_nvfp4_dot(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    multiplier: fx.Tensor,
    out: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_PER_GROUP_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LANES_PER_COLUMN: fx.Constexpr,
):
    blocks_n = fx.get_scalar(fx.ceil_div(n, GROUP_TILE_N))
    blocks_m = fx.get_scalar(fx.ceil_div(m, GROUP_TILE_M))
    _rdna4_nvfp4_dot(
        a,
        weights,
        scales,
        multiplier,
        out,
        m,
        n,
        k,
        GROUP_TILE_M=GROUP_TILE_M,
        GROUP_TILE_N=GROUP_TILE_N,
        STAGE_K=STAGE_K,
        WAVES_PER_GROUP_N=WAVES_PER_GROUP_N,
        K_UNROLL=K_UNROLL,
        RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
        LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
        LANES_PER_COLUMN=LANES_PER_COLUMN,
    ).launch(
        grid=(blocks_m * blocks_n, 1, 1),
        block=(
            32 * WAVES_PER_GROUP_N,
            1,
            1,
        ),
        stream=stream,
    )


def _packed_fp8_dot(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    config: Config,
) -> None:
    m, k = x.shape
    n = out.shape[1]
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    args = (x, weight, scales, table, out)
    key = (x.device, m, n, k, x.stride(0), config)
    compiled = _compiled_dots.get(key)
    if compiled is not None:
        compiled(*args, m, n, k, stream)
        return

    tensors = [flyc.from_torch_tensor(tensor, use_32bit_stride=True) for tensor in args]
    compiled = flyc.compile(
        _launch_nvfp4_dot,
        *tensors,
        m,
        n,
        k,
        stream,
        GROUP_TILE_M=config.group_tile_m,
        GROUP_TILE_N=config.group_tile_n,
        STAGE_K=config.stage_k,
        WAVES_PER_GROUP_N=config.waves_per_group_n,
        K_UNROLL=config.k_unroll,
        RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
        LEFT_CACHE_MODIFIER=config.left_cache_modifier,
        LANES_PER_COLUMN=config.lanes_per_column,
    )
    if compiled is not None:
        _compiled_dots[key] = compiled


def matmul_nvfp4_packed_dot(a, weights, config=None, out=None):
    """Multiply FP8 activation rows with prepacked NVFP4 weights."""
    if (
        a.ndim != 2
        or a.dtype != torch.float8_e4m3fn
        or not a.is_cuda
        or not a.is_contiguous()
        or a.storage_offset() % 16
    ):
        raise ValueError("expected 16-byte aligned contiguous FP8 activations on ROCm")
    if torch.is_grad_enabled() and a.requires_grad:
        raise RuntimeError("the packed-dot forward does not support autograd")
    m, k = a.shape
    n = weights.channels
    if min(n, k) <= 0 or k % 16 or k != weights.k or weights.packed.device != a.device:
        raise ValueError("expected compatible prepared weights")
    panel_grid = (((n + 63) // 64), ((k + 63) // 64), TILE_N)
    for name, tensor, dtype, shape in (
        ("weight panels", weights.packed, torch.uint8, (*panel_grid, 32)),
        ("scale panels", weights.scales, torch.uint8, (*panel_grid, 4)),
        ("multiplier", weights.multiplier, torch.float32, (1,)),
    ):
        _check_tensor(name, tensor, dtype, len(shape), a.device)
        if tensor.shape != shape:
            raise ValueError(f"Expected {name} with shape {shape}")
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    _check_tensor("out", out, torch.bfloat16, 2, a.device)
    if out.shape != (m, n):
        raise ValueError("wrong output shape")
    if not m:
        return out
    config = default_config(m, n, k) if config is None else config
    config.validate()
    if (
        torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
        != "gfx1201"
    ):
        raise ValueError("this lesson targets gfx1201")
    with torch.cuda.device(a.device):
        _packed_fp8_dot(
            a.view(torch.uint8),
            weights.packed,
            weights.scales,
            weights.multiplier,
            out,
            config,
        )
    return out


def _reference(a, packed, scales, factor):
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.stack((packed % 16, packed // 16), -1).flatten(1).long()
    w = torch.cat((levels, -levels))[codes]
    w *= scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    return ((a.float() @ w.T) * factor).bfloat16()


def solve():
    checkpoint = _accumulate(16.0, 16.0, 1.5) * 0.5
    assert _accumulate(3.0, -2.0, 0.25) == 2.5
    assert checkpoint == 20
    tests = [
        (1, 16, 32, Config(1, 16, 32, 1, lanes_per_column=2)),
        (3, 71, 272, Config(2, 8, 128, 2, lanes_per_column=4)),
        (5, 99, 528, Config(4, 16, 128, 1, 2, lanes_per_column=4)),
        (17, 9, 144, Config(4, 4, 128, 1, lanes_per_column=8)),
        (1, 65, 16, None),
    ]
    generator = torch.Generator().manual_seed(23)
    for m, n, k, schedule in tests:
        a = torch.randint(-4, 5, (m, k), generator=generator).float() / 2
        a[0] = 1
        a = a.to(torch.float8_e4m3fn)
        packed = torch.randint(256, (n, k // 2), generator=generator, dtype=torch.uint8)
        scales = torch.randint(
            40, 68, (n, k // 16), generator=generator, dtype=torch.uint8
        )
        if k == 32:
            packed[0, :16] = 0x22
            scales[0, :2] = torch.tensor([0x38, 0x3C])
        multiplier = torch.tensor([0.5])
        expected = _reference(a, packed, scales, multiplier)
        weights = repack_nvfp4_weights(
            packed.cuda(),
            scales.cuda(),
            torch.tensor(2.0, device="cuda"),
            scale_is_divisor=True,
        )
        guard = torch.full((m + 2, n), -77.0, device="cuda", dtype=torch.bfloat16)
        out = guard[1:-1]
        result = matmul_nvfp4_packed_dot(a.cuda(), weights, config=schedule, out=out)
        torch.cuda.synchronize()
        assert result is out and (guard[[0, -1]] == -77).all()
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        if k == 32:
            assert result[0, 0].item() == checkpoint
    return "BF16 C[0,0] = (16 × 1 + 16 × 1.5) × 0.5 = 20."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
