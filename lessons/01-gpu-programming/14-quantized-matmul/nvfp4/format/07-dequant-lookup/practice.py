# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Decode repacked NVFP4 with a fixed-scale BF16 or FP16 lookup table."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
WORD_K = 8
PALETTE_ROWS = 256


@dataclass(frozen=True)
class Config:
    tile_n: int = 64
    tile_k: int = 64

    def __post_init__(self):
        if type(self.tile_n) is not int or self.tile_n <= 0:
            raise ValueError("tile_n must be a positive integer")
        if type(self.tile_k) is not int or self.tile_k <= 0 or self.tile_k % GROUP_K:
            raise ValueError("tile_k must contain whole K16 groups")
        if self.block_threads > 1024:
            raise ValueError("a panel must fit in one gfx1151 block (1024 threads)")

    @property
    def groups_per_row(self):
        return self.tile_k // GROUP_K

    @property
    def block_threads(self):
        return self.tile_n * self.groups_per_row


DEFAULT_CONFIG = Config()


@dataclass(frozen=True)
class RepackedWeights:
    packed: torch.Tensor
    scales: torch.Tensor
    channels: int
    k: int
    config: Config
    tables: torch.Tensor


def _tile_groups(rows, tile_n, width):
    n, columns = rows.shape
    if n % tile_n or columns % width:
        rows = torch.nn.functional.pad(rows, (0, (-columns) % width, 0, (-n) % tile_n))
    n_tiles = rows.shape[0] // tile_n
    k_tiles = rows.shape[1] // width
    channel_first_tiles = rows.reshape(n_tiles, tile_n, k_tiles, width)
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


def repack_nvfp4_weights(
    packed, scales, tensor_scale, *, scale_is_divisor=False, config=DEFAULT_CONFIG
):
    """Prepare split-nibble panels and both production lookup tables."""
    if not isinstance(config, Config):
        raise TypeError("config must be a Config")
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
    multiplier = tensor_scale.reciprocal() if scale_is_divisor else tensor_scale  # noqa: F841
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

    block_scales = torch.arange(PALETTE_ROWS, device=packed.device, dtype=torch.int32)
    block_scales = block_scales.to(torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], device=packed.device, dtype=torch.float32
    )
    # TODO 1. Fold the layer multiplier into all 256 block scales.
    scaled_blocks = None
    if scaled_blocks is None:
        raise NotImplementedError("Fill in scaled_blocks.")
    values = scaled_blocks.reshape(PALETTE_ROWS, 1) * levels
    tables = (
        torch.stack(
            (
                values.to(torch.bfloat16).view(torch.uint8),
                values.to(torch.float16).view(torch.uint8),
            )
        )
        .view(2, PALETTE_ROWS, 8, 2)
        .transpose(2, 3)
        .contiguous()
    )
    return RepackedWeights(
        _tile_groups(split_nibbles, config.tile_n, config.tile_k // 2),
        _tile_groups(scales, config.tile_n, config.groups_per_row),
        n,
        k,
        config,
        tables.view(torch.int32).view(2, PALETTE_ROWS, 4),
    )


def _decode_palette_word(word, lo0, lo1, hi0, hi1, element_type):
    # Low nibbles encode K[0:4], high nibbles encode K[4:8].
    first_codes = word & 0x07070707
    last_codes = (word >> 4) & 0x07070707
    first_lo = fx.Uint32(fx.rocdl.perm_b32(lo1, lo0, first_codes))
    first_hi = fx.Uint32(fx.rocdl.perm_b32(hi1, hi0, first_codes)) ^ (
        (word << 4) & 0x80808080
    )
    last_lo = fx.Uint32(fx.rocdl.perm_b32(lo1, lo0, last_codes))
    last_hi = fx.Uint32(fx.rocdl.perm_b32(hi1, hi0, last_codes)) ^ (word & 0x80808080)

    pairs = fx.make_rmem_tensor(4, fx.Uint32)
    for index in fx.range_constexpr(2):
        interleave = fx.Uint32(0x05010400 + 0x02020202 * index)
        pairs[index] = fx.Uint32(
            fx.rocdl.perm_b32(fx.Uint32(first_hi), first_lo, interleave)
        )
        pairs[index + 2] = fx.Uint32(
            fx.rocdl.perm_b32(fx.Uint32(last_hi), last_lo, interleave)
        )
    decoded = fx.make_rmem_tensor(WORD_K, element_type)
    decoded.store(pairs.load().bitcast(element_type))
    return decoded


@flyc.kernel
def _dequantize_lookup(
    weight: fx.Tensor,
    scales: fx.Tensor,
    table: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    TILE_N: fx.Constexpr,
    TILE_K: fx.Constexpr,
):
    # One block owns TILE_N channels by TILE_K consecutive output weights.
    groups_per_row = TILE_K // GROUP_K
    n_panels = fx.get_scalar(fx.ceil_div(n, TILE_N))
    k_tiles = fx.get_scalar(fx.ceil_div(k, TILE_K))
    output_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    block_layout = fx.make_ordered_layout((n_panels, k_tiles), (1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    output_tiles = fx.flat_divide(output_view, (TILE_N, TILE_K))
    block = (None, None, block_row, block_col)
    output_block_view = fx.slice(output_tiles, block)

    # Each lane owns one K16 span in one row of this block.
    output_lane_tiles = fx.flat_divide(output_block_view, (1, GROUP_K))
    lane = fx.thread_idx.x
    thread_layout = fx.make_ordered_layout((TILE_N, groups_per_row), (1, 0))
    lane_coords = fx.idx2crd(lane, thread_layout)
    local_row = fx.get_scalar(lane_coords[0])
    local_group = fx.get_scalar(lane_coords[1])
    channel = block_row * TILE_N + local_row
    first_k = block_col * TILE_K + local_group * GROUP_K
    lane_valid = (
        True if n % TILE_N == 0 and k % TILE_K == 0 else (channel < n) & (first_k < k)
    )

    # Map the same output panel to packed bytes and block scales.
    group_bytes = GROUP_K // 2
    row_bytes = TILE_K // 2
    panel_bytes = TILE_N * row_bytes
    panel_scales = TILE_N * groups_per_row
    weight_buffer = fx.rocdl.make_buffer_tensor(weight, max_size=False)
    scale_buffer = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    columns = (TILE_N, n_panels)
    weight_view = fx.make_view(
        fx.get_iter(weight_buffer),
        fx.make_layout(
            (columns, (row_bytes, k_tiles)),
            ((row_bytes, k_tiles * panel_bytes), (1, panel_bytes)),
        ),
    )
    scale_view = fx.make_view(
        fx.get_iter(scale_buffer),
        fx.make_layout(
            (columns, (groups_per_row, k_tiles)),
            ((groups_per_row, k_tiles * panel_scales), (1, panel_scales)),
        ),
    )
    palette_buffer = fx.rocdl.make_buffer_tensor(table, max_size=False)
    palette_view = fx.make_view(  # noqa: F841
        fx.get_iter(palette_buffer), fx.make_layout((PALETTE_ROWS, 4), (4, 1))
    )

    weight_tiles = fx.flat_divide(weight_view, (TILE_N, row_bytes))
    scale_tiles = fx.flat_divide(scale_view, (TILE_N, groups_per_row))
    weight_block_view = fx.slice(weight_tiles, block)
    scale_block_view = fx.slice(scale_tiles, block)

    if lane_valid:
        output_lane_view = fx.slice(
            output_lane_tiles, (0, None, local_row, local_group)
        )
        output_words = fx.flat_divide(output_lane_view, (WORD_K,))

        # The input copies use the same row and group as the output lane.
        weight_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Uint8)
        scale_atom = fx.make_copy_atom(fx.rocdl.BufferCopy8b(), fx.Uint8)
        palette_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        store_atom = fx.make_copy_atom(fx.UniversalCopy128b(), out.element_type)
        weight_value_layout = fx.make_ordered_layout((1, group_bytes), (1, 0))
        weight_tile, weight_tv = fx.make_layout_tv(thread_layout, weight_value_layout)
        weight_plan = fx.make_tiled_copy(weight_atom, weight_tv, weight_tile)
        scale_value_layout = fx.make_ordered_layout((1, 1), (1, 0))
        scale_tile, scale_tv = fx.make_layout_tv(thread_layout, scale_value_layout)
        scale_plan = fx.make_tiled_copy(scale_atom, scale_tv, scale_tile)
        weight_copy = weight_plan.get_slice(lane)
        scale_copy = scale_plan.get_slice(lane)

        weight_source = weight_copy.partition_S(weight_block_view)
        scale_source = scale_copy.partition_S(scale_block_view)
        codes = fx.make_fragment_like(weight_source)
        scale = fx.make_fragment_like(scale_source)
        weight_destination = weight_copy.retile(codes)
        scale_destination = scale_copy.retile(scale)
        fx.copy(weight_atom, weight_source, weight_destination)
        fx.copy(scale_atom, scale_source, scale_destination)

        # TODO 2. Convert the scale byte to an unsigned row index.
        index = None
        if index is None:
            raise NotImplementedError("Fill in index.")
        values = fx.make_rmem_tensor(4, fx.Int32)
        # TODO 3. Select all four words of the indexed row.
        palette_source = None
        if palette_source is None:
            raise NotImplementedError("Fill in palette_source.")
        fx.copy(palette_atom, palette_source, values)

        words = codes.load().bitcast(fx.Uint32)
        lut = values.load().bitcast(fx.Uint32)
        for slot in fx.range_constexpr(GROUP_K // WORD_K):
            decoded = _decode_palette_word(
                fx.Uint32(words[slot]), lut[0], lut[1], lut[2], lut[3], out.element_type
            )
            destination = fx.slice(output_words, (None, slot))
            fx.copy(store_atom, decoded, destination)


@flyc.jit
def _launch_dequantize_lookup(
    weight,
    scales,
    table,
    out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    TILE_N: fx.Constexpr,
    TILE_K: fx.Constexpr,
    stream: fx.Stream,
):
    blocks_n = fx.ceildiv(n, TILE_N)
    blocks_k = fx.ceildiv(k, TILE_K)
    _dequantize_lookup(weight, scales, table, out, n, k, TILE_N, TILE_K).launch(
        grid=(blocks_n * blocks_k, 1, 1),
        block=(TILE_N * (TILE_K // GROUP_K), 1, 1),
        stream=stream,
    )


def dequantize_lookup(prepared, *, dtype=torch.bfloat16, out=None):
    """Decode split-nibble tiles into dense W[N,K] using the selected table."""
    if not isinstance(prepared, RepackedWeights):
        raise TypeError("expected split-nibble weights from repack_nvfp4_weights")
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("expected BF16 or FP16 output")
    packed, scales, tables = prepared.packed, prepared.scales, prepared.tables
    n, k = prepared.channels, prepared.k
    if type(k) is not int or k <= 0 or k % GROUP_K or type(n) is not int or n <= 0:
        raise ValueError("N must be positive and K must be a positive multiple of 16")
    if not isinstance(packed, torch.Tensor):
        raise TypeError("packed must be a uint8 tensor")
    device = packed.device
    if device.type != "cuda" or torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm GPU tensors")
    _check_tensor("packed", packed, torch.uint8, 4, device)
    _check_tensor("scales", scales, torch.uint8, 4, device)
    _check_tensor("tables", tables, torch.int32, 3, device)
    config = prepared.config
    tiles = (math.ceil(n / config.tile_n), math.ceil(k / config.tile_k), config.tile_n)
    if packed.shape != (*tiles, config.tile_k // 2) or scales.shape != (
        *tiles,
        config.groups_per_row,
    ):
        raise ValueError(
            "prepared weights and scales must match the logical (N, K) tiles"
        )
    if tables.shape != (2, PALETTE_ROWS, 4) or tables.data_ptr() % 16:
        raise ValueError("expected two aligned 256 by 4 int32 scale tables")
    supplied_out = out is not None
    if supplied_out:
        _check_tensor("out", out, dtype, 2, device)
        if out.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        start = out.data_ptr()
        end = start + out.numel() * out.element_size()
        for source in (packed, scales, tables):
            source_start = source.data_ptr()
            source_end = source_start + source.numel() * source.element_size()
            if start < source_end and source_start < end:
                raise ValueError("out must not overlap any input")

    with torch.cuda.device(device):
        if out is None:
            out = torch.empty((n, k), dtype=dtype, device=device)
        table = tables[0 if dtype == torch.bfloat16 else 1]
        # The production kernel uses 128-bit stores. Preserve offset views for the lesson.
        target = out if out.data_ptr() % 16 == 0 else torch.empty_like(out)
        _launch_dequantize_lookup(
            packed,
            scales,
            table,
            target,
            n,
            k,
            config.tile_n,
            config.tile_k,
            fx.Stream(torch.cuda.current_stream()),
        )
        if target is not out:
            out.copy_(target)
        elif supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def _reference_weights(
    packed, scales, tensor_scale, k, *, dtype=torch.bfloat16, scale_is_divisor=False
):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], k)
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device
    )
    magnitude = levels[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -magnitude, magnitude)
    scale = scales.view(torch.float8_e4m3fn).float()
    multiplier = tensor_scale.reciprocal() if scale_is_divisor else tensor_scale
    return (values * (scale * multiplier).repeat_interleave(GROUP_K, dim=1)).to(dtype)


def _check_bits(actual, expected):
    actual = actual.cpu()
    assert torch.equal(actual.isnan(), expected.isnan())
    non_nan = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[non_nan], expected.view(torch.int16)[non_nan]
    )


def _trace_inputs():
    n, k = 65, 80
    packed = torch.arange(n * k // 2, dtype=torch.uint8).reshape(n, k // 2)
    packed[64, 32:40] = 0x32
    scales = torch.full((n, k // GROUP_K), 0x38, dtype=torch.uint8)
    scales[64, 4] = 0x3C
    return packed, scales, torch.tensor(2.0, dtype=torch.float32)


def solve():
    packed, scales, divisor = _trace_inputs()
    n, half_k = packed.shape
    k = half_k * 2
    prepared_cpu = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
    assert prepared_cpu.packed[1, 1, 0, :8].tolist() == [0x22, 0x33] * 4
    assert prepared_cpu.scales[1, 1, 0, 0].item() == 0x3C
    # Independently build the expected halves from the checkpoint code stream.
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(n, -1, 8)
    split = (codes[..., :4] | (codes[..., 4:] << 4)).reshape_as(packed)
    for tiled, original in (
        (prepared_cpu.packed, split),
        (prepared_cpu.scales, scales),
    ):
        restored = tiled.transpose(1, 2).reshape(tiled.shape[0] * tiled.shape[2], -1)
        assert torch.equal(restored[:n, : original.shape[1]], original)
        assert not restored[n:].any()
        assert not restored[:, original.shape[1] :].any()

    expected = _reference_weights(packed, scales, divisor, k, scale_is_divisor=True)
    prepared = repack_nvfp4_weights(
        packed.cuda(), scales.cuda(), divisor.cuda(), scale_is_divisor=True
    )
    for offset in (0, 1, 2, 4, 8):
        storage = torch.full(
            (n * k + offset + 1,), -99, device="cuda", dtype=torch.bfloat16
        )
        out = storage[offset:-1].view(n, k)
        actual = dequantize_lookup(prepared, out=out)
        assert actual is out
        _check_bits(actual, expected)
        assert torch.all(storage[:offset] == -99).item() and storage[-1].item() == -99
    assert expected[64, 64].item() == 0.75 and expected[64, 65].item() == 1.125

    # Both layouts use 128 lanes but give each channel a different number of lanes.
    for config in (Config(tile_n=32, tile_k=64), Config(tile_n=64, tile_k=32)):
        alternate = repack_nvfp4_weights(
            packed.cuda(),
            scales.cuda(),
            divisor.cuda(),
            scale_is_divisor=True,
            config=config,
        )
        actual = dequantize_lookup(alternate)
        _check_bits(actual, expected)

    # Check signed zero, every code–scale pair, NaNs and FP32 rounding order.
    codes = torch.arange(0, 16, 2, dtype=torch.uint8)
    packed = (codes | ((codes + 1) << 4)).expand(256, -1).contiguous()
    scales = torch.arange(PALETTE_ROWS, dtype=torch.uint8).reshape(256, 1)
    for tensor_scale, is_divisor in (
        (torch.tensor(0.10961173474788666), False),
        (torch.tensor(-1.75), True),
    ):
        prepared = repack_nvfp4_weights(
            packed.cuda(),
            scales.cuda(),
            tensor_scale.cuda(),
            scale_is_divisor=is_divisor,
        )
        assert prepared.tables.shape == (2, PALETTE_ROWS, 4)
        for dtype in (torch.bfloat16, torch.float16):
            expected = _reference_weights(
                packed,
                scales,
                tensor_scale,
                16,
                dtype=dtype,
                scale_is_divisor=is_divisor,
            )
            _check_bits(dequantize_lookup(prepared, dtype=dtype), expected)
    try:
        repack_nvfp4_weights(packed[:, :-1].contiguous(), scales, divisor)
    except ValueError as error:
        assert "complete K16 groups" in str(error)
    else:
        raise AssertionError("An incomplete K16 group was accepted")
    return "W[64,64:66] = [0.75, 1.125]. All 4,096 code–scale pairs match in BF16 and FP16."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
