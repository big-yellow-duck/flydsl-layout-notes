# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Decode repacked NVFP4 panels into dense BF16 or FP16 weights."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
TILE_N, TILE_K = 64, 64
PALETTE_ROWS = 256


@dataclass(frozen=True)
class RepackedWeights:
    packed: torch.Tensor
    scales: torch.Tensor
    channels: int
    k: int
    tables: torch.Tensor


def _tile_groups(rows, width):
    n, columns = rows.shape
    if n % TILE_N or columns % width:
        rows = torch.nn.functional.pad(rows, (0, (-columns) % width, 0, (-n) % TILE_N))
    n_tiles = rows.shape[0] // TILE_N
    k_tiles = rows.shape[1] // width
    channel_first_tiles = rows.reshape(n_tiles, TILE_N, k_tiles, width)  # noqa: F841
    # TODO 2. Move the K-tile axis before the local channel axis.
    tiles = None
    if tiles is None:
        raise NotImplementedError("Fill in tiles.")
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
    """Prepare split-nibble panels and both production lookup tables."""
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
    # TODO 1. Combine the K0 and K4 codes from b0 and b2.
    first_byte = None
    if first_byte is None:
        raise NotImplementedError("Fill in first_byte.")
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

    block_scales = torch.arange(256, device=packed.device, dtype=torch.int32)
    block_scales = block_scales.to(torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], device=packed.device, dtype=torch.float32
    )
    values = (block_scales * multiplier).reshape(256, 1) * levels
    tables = (
        torch.stack(
            (
                values.to(torch.bfloat16).view(torch.uint8),
                values.to(torch.float16).view(torch.uint8),
            )
        )
        .view(2, 256, 8, 2)
        .transpose(2, 3)
        .contiguous()
    )
    return RepackedWeights(
        _tile_groups(split_nibbles, TILE_K // 2),
        _tile_groups(scales, TILE_K // GROUP_K),
        n,
        k,
        tables.view(torch.int32).view(2, 256, 4),
    )


_compiled_decoders: dict[
    tuple[torch.device, torch.dtype, int, int], Callable[..., None]
] = {}


def decode_palette_word(word, lo0, lo1, hi0, hi1, element_type, valid_k=None):
    ev = word & 0x07070707
    od = (word >> 4) & 0x07070707
    even_lo = fx.Uint32(fx.rocdl.perm_b32(lo1, lo0, ev))
    even_hi = fx.Uint32(fx.rocdl.perm_b32(hi1, hi0, ev)) ^ ((word << 4) & 0x80808080)
    odd_lo = fx.Uint32(fx.rocdl.perm_b32(lo1, lo0, od))
    odd_hi = fx.Uint32(fx.rocdl.perm_b32(hi1, hi0, od)) ^ (word & 0x80808080)
    decoded = fx.make_rmem_tensor(8, element_type)
    # Low nibbles encode K[0:4], high nibbles encode K[4:8].
    halves = fx.make_rmem_tensor(4, fx.Uint32)
    for index in fx.range_constexpr(2):
        interleave = fx.Uint32(0x05010400 + 0x02020202 * index)
        first = fx.Uint32(fx.rocdl.perm_b32(fx.Uint32(even_hi), even_lo, interleave))
        second = fx.Uint32(fx.rocdl.perm_b32(fx.Uint32(odd_hi), odd_lo, interleave))
        if valid_k is not None:
            first = valid_k.select(first, fx.Uint32(0))
            second = valid_k.select(second, fx.Uint32(0))
        halves[index] = first
        halves[index + 2] = second
    decoded.store(halves.load().bitcast(element_type))
    return decoded


@flyc.kernel
def _dequantize_nvfp4_tiles(
    weight: fx.Tensor,
    scales: fx.Tensor,
    table: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    # One workgroup per 64 x 64 panel, one K16 scale group per lane.
    tiles_k = fx.get_scalar(fx.ceil_div(k, 64))
    tile_n = fx.block_idx.x // tiles_k
    tile_k = fx.block_idx.x % tiles_k
    row = fx.thread_idx.x // 4
    group = fx.thread_idx.x % 4
    channel = tile_n * 64 + row
    first_k = tile_k * 64 + group * 16
    valid = True if n % 64 == 0 and k % 64 == 0 else (channel < n) & (first_k < k)
    if valid:
        packed = fx.rocdl.make_buffer_tensor(weight, max_size=False)
        scale_view = fx.rocdl.make_buffer_tensor(scales, max_size=False)
        palette = fx.rocdl.make_buffer_tensor(table, max_size=False)
        packed_groups = fx.flat_divide(
            fx.slice(packed, (tile_n, tile_k, row, None)), (8,)
        )
        source = fx.slice(packed_groups, (None, group))
        codes = fx.make_fragment_like(source)
        fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Uint8), source, codes)

        scale = fx.make_rmem_tensor(1, fx.Uint8)
        scale_groups = fx.flat_divide(
            fx.slice(scale_view, (tile_n, tile_k, row, None)), (1,)
        )
        fx.copy(
            fx.make_copy_atom(fx.rocdl.BufferCopy8b(), fx.Uint8),
            fx.slice(scale_groups, (None, group)),
            scale,
        )
        # TODO 3. Convert the scale byte to an unsigned table index.
        index = None
        if index is None:
            raise NotImplementedError("Fill in index.")
        values = fx.make_rmem_tensor(4, fx.Int32)
        fx.copy(
            fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32),
            fx.slice(palette, (index, None)),
            values,
        )

        words = codes.load().bitcast(fx.Uint32)
        lut = values.load().bitcast(fx.Uint32)
        store = fx.make_copy_atom(fx.UniversalCopy128b(), out.element_type)
        output_words = fx.flat_divide(out, (1, 8))
        for slot in fx.range_constexpr(2):
            decoded = decode_palette_word(
                fx.Uint32(words[slot]), lut[0], lut[1], lut[2], lut[3], out.element_type
            )
            dst = fx.slice(output_words, (0, None, channel, first_k // 8 + slot))
            fx.copy(store, decoded, dst)


@flyc.jit
def _launch_dequant(
    weight, scales, table, out, n: fx.Constexpr, k: fx.Constexpr, stream: fx.Stream
):
    _dequantize_nvfp4_tiles(weight, scales, table, out, n, k).launch(
        grid=(fx.ceildiv(n, 64) * fx.ceildiv(k, 64), 1, 1),
        block=(256, 1, 1),
        stream=stream,
    )


def _dequantize(
    weight: torch.Tensor, scales: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> None:
    n, k = out.shape
    key = (out.device, out.dtype, n, k)
    stream = fx.Stream(torch.cuda.current_stream(out.device))
    args = (weight, scales, table, out)
    compiled = _compiled_decoders.get(key)
    if compiled is not None:
        compiled(*args, n, k, stream)
        return

    tensors = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in args]
    compiled = flyc.compile(_launch_dequant, *tensors, n, k, stream)
    if compiled is not None:
        _compiled_decoders[key] = compiled


def dequantize_repacked_weights(prepared, *, dtype=torch.bfloat16, out=None):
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
    tiles = (math.ceil(n / TILE_N), math.ceil(k / TILE_K), TILE_N)
    if packed.shape != (*tiles, TILE_K // 2) or scales.shape != (
        *tiles,
        TILE_K // GROUP_K,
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
        _dequantize(packed, scales, table, target)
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
        restored = tiled.transpose(1, 2).reshape(128, -1)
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
        actual = dequantize_repacked_weights(prepared, out=out)
        assert actual is out
        _check_bits(actual, expected)
        assert torch.all(storage[:offset] == -99).item() and storage[-1].item() == -99
    assert expected[64, 64].item() == 0.75 and expected[64, 65].item() == 1.125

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
        for dtype in (torch.bfloat16, torch.float16):
            expected = _reference_weights(
                packed,
                scales,
                tensor_scale,
                16,
                dtype=dtype,
                scale_is_divisor=is_divisor,
            )
            _check_bits(dequantize_repacked_weights(prepared, dtype=dtype), expected)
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
