"""Prepare split-nibble MXFP4 weights and look up scaled BF16 bytes."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import Vector

BLOCK_THREADS = 32
WEIGHTS_PER_BYTE = 2
WEIGHTS_PER_SCALE = 32
BYTES_PER_WORD = 4
WEIGHTS_PER_WORD = BYTES_PER_WORD * WEIGHTS_PER_BYTE
WORDS_PER_SCALE = WEIGHTS_PER_SCALE // WEIGHTS_PER_WORD
BYTES_PER_SCALE = WEIGHTS_PER_SCALE // WEIGHTS_PER_BYTE
BLOCK_WEIGHTS = BLOCK_THREADS * WEIGHTS_PER_SCALE


@dataclass(frozen=True)
class RepackedWeights:
    words: torch.Tensor
    scales: torch.Tensor


def repack_mxfp4_weights(packed_weights: torch.Tensor, scales: torch.Tensor):
    """Rearrange checkpoint nibbles once and retain the corresponding scales."""
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    for name, tensor in (("packed_weights", packed_weights), ("scales", scales)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
            raise TypeError(f"{name} must be a uint8 tensor")
        if (
            not tensor.is_cuda
            or tensor.ndim != 2
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous 2-D ROCm GPU tensor")
    n, packed_k = packed_weights.shape
    k = packed_k * WEIGHTS_PER_BYTE
    if n <= 0 or k <= 0 or k % WEIGHTS_PER_SCALE:
        raise ValueError("N must be positive and K must be a positive multiple of 32")
    if scales.shape != (n, k // WEIGHTS_PER_SCALE):
        raise ValueError("scales must have shape (N, K/32)")
    if scales.device != packed_weights.device:
        raise ValueError("weights and scales must be on the same device")

    words = packed_weights.view(n, packed_k // BYTES_PER_WORD, BYTES_PER_WORD)
    codes = torch.stack((words & 15, words >> 4), dim=-1).flatten(-2)
    low_codes = codes[..., :4]  # noqa: F841 -- used by TODO 1
    high_codes = codes[..., 4:]  # noqa: F841 -- used by TODO 1
    # TODO 1. Put K0–3 in the low nibbles and K4–7 in the high nibbles.
    split_word = None
    split_word = low_codes | (high_codes << 4)
    if split_word is None:
        raise NotImplementedError("Fill in split_word.")
    return RepackedWeights(split_word.reshape(n, packed_k), scales)


def _load_word(packed_register, word_slot):
    word = fx.Uint32(0)
    for byte_slot in fx.range_constexpr(BYTES_PER_WORD):
        byte = fx.Uint8(packed_register[word_slot * BYTES_PER_WORD + byte_slot])
        word = word | (byte.to(fx.Uint32) << (8 * byte_slot))
    return word


def _bf16_tables(scale_byte):
    # The BF16 exponent field for codes 1..7 is scale plus [-1, 0, 0, 1, 1, 2, 2].
    # Code zero has zero in both byte tables. Codes 3, 5 and 7 set fraction bit 6.
    scale = scale_byte.to(fx.Uint32)
    parity = scale & 1
    high_base = scale >> 1
    odd = parity != 0
    low_first = odd.select(fx.Uint32(0xC0800000), fx.Uint32(0x40008000))
    low_last = odd.select(fx.Uint32(0xC0804000), fx.Uint32(0x4000C080))
    high_first = high_base * 0x01010100 - ((1 - parity) << 8)
    high_last = (high_base + 1) * 0x01010101 - (1 - parity) * 0x00000101
    return low_first, low_last, high_first, high_last


def _lookup_bf16_pairs(codes, low_first, low_last, high_first, high_last):
    selectors = codes & 0x07070707
    low_bytes = fx.Uint32(fx.rocdl.perm_b32(low_last, low_first, selectors))
    high_bytes = fx.Uint32(fx.rocdl.perm_b32(high_last, high_first, selectors))  # noqa: F841 -- used by TODO 2
    # TODO 2. Move each selector's E2M1 sign bit to its BF16 high byte.
    signed_high_bytes = None
    signed_high_bytes = high_bytes | ((codes & 0x08080808) << 4)
    if signed_high_bytes is None:
        raise NotImplementedError("Fill in signed_high_bytes.")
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
    for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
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


@flyc.kernel
def _dequantize_scaled_bf16_lut(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    output_copy_bits: fx.Constexpr,
):
    packed_k = k // WEIGHTS_PER_BYTE
    scale_k = k // WEIGHTS_PER_SCALE
    b_packed_global_view = fx.make_view(
        fx.get_iter(b_packed), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    b_scales_global_view = fx.make_view(
        fx.get_iter(b_scales), fx.make_layout((n, scale_k), (scale_k, 1))
    )
    out_global_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))

    blocks_k = fx.ceildiv(k, BLOCK_WEIGHTS).value
    block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    packed_tiles = fx.flat_divide(
        b_packed_global_view, (1, BLOCK_THREADS * BYTES_PER_SCALE)
    )
    scale_tiles = fx.flat_divide(b_scales_global_view, (1, BLOCK_THREADS))
    output_tiles = fx.flat_divide(out_global_view, (1, BLOCK_WEIGHTS))
    packed_block_view = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block_view = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block_view = fx.slice(output_tiles, (None, None, block_row, block_col))

    # Each lane loads four packed words from one scale group.
    packed_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Uint8)
    packed_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    packed_value_layout = fx.make_layout((1, BYTES_PER_SCALE), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        packed_thread_layout, packed_value_layout
    )
    packed_copy_plan = fx.make_tiled_copy(
        packed_copy_atom, packed_copy_tv, packed_copy_tile
    )

    scale_copy_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    scale_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    scale_value_layout = fx.make_layout((1, 1), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        scale_thread_layout, scale_value_layout
    )
    scale_copy_plan = fx.make_tiled_copy(
        scale_copy_atom, scale_copy_tv, scale_copy_tile
    )

    lane = fx.thread_idx.x
    scale_slot = lane
    thread_packed_copy = packed_copy_plan.get_slice(lane)
    thread_scale_copy = scale_copy_plan.get_slice(scale_slot)
    packed_source = thread_packed_copy.partition_S(packed_block_view)
    scale_source = thread_scale_copy.partition_S(scale_block_view)
    packed_register = fx.make_fragment_like(packed_source)
    scale_register = fx.make_fragment_like(scale_source)

    # A lane owns 32 outputs, with eight BF16 values per aligned copy.
    output_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    output_value_layout = fx.make_layout((1, WEIGHTS_PER_SCALE), (1, 1))
    output_copy_tile, output_copy_tv = fx.make_layout_tv(
        output_thread_layout, output_value_layout
    )
    output_copy_atom = fx.make_copy_atom(
        fx.UniversalCopy(output_copy_bits), fx.BFloat16
    )
    output_copy_plan = fx.make_tiled_copy(
        output_copy_atom, output_copy_tv, output_copy_tile
    )
    thread_output_copy = output_copy_plan.get_slice(lane)
    output_destination = thread_output_copy.partition_D(output_block_view)
    output_register = fx.make_fragment_like(output_destination)

    # A final GPU tile may contain fewer complete scale groups.
    first_weight = block_col * BLOCK_WEIGHTS + lane * WEIGHTS_PER_SCALE
    if first_weight < k:
        fx.copy(scale_copy_atom, scale_source, scale_register)
        fx.copy(packed_copy_atom, packed_source, packed_register)
        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
        normal_scale = (scale_byte >= 2) & (scale_byte <= 252)
        if normal_scale:
            tables = _bf16_tables(scale_byte)
            for word_slot in fx.range_constexpr(WORDS_PER_SCALE):
                split_word = _load_word(packed_register, word_slot)
                first = _lookup_bf16_pairs(split_word, *tables)
                last = _lookup_bf16_pairs(split_word >> 4, *tables)
                values = Vector.from_elements([*first, *last], fx.Uint32).bitcast(
                    fx.BFloat16
                )
                for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
                    output_register[word_slot * WEIGHTS_PER_WORD + slot] = values[slot]
        else:
            for word_slot in fx.range_constexpr(WORDS_PER_SCALE):
                values = _decode_edge_word(
                    _load_word(packed_register, word_slot), scale_byte
                )
                for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
                    output_register[word_slot * WEIGHTS_PER_WORD + slot] = values[slot]

        fx.copy(output_copy_atom, output_register, output_destination)


@flyc.jit
def _launch_dequantize_scaled_bf16_lut(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    output_copy_bits: fx.Constexpr,
    stream: fx.Stream,
):
    assert k > 0 and k % WEIGHTS_PER_SCALE == 0, "MXFP4 requires complete K32 groups"
    _dequantize_scaled_bf16_lut(b_packed, b_scales, out, n, k, output_copy_bits).launch(
        grid=(n * fx.ceildiv(k, BLOCK_WEIGHTS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_scaled_bf16_lut(prepared, *, out=None):
    """Decode split-nibble weights prepared by repack_mxfp4_weights."""
    if not isinstance(prepared, RepackedWeights):
        raise TypeError("prepared must come from repack_mxfp4_weights")
    packed_weights, scales = prepared.words, prepared.scales
    n, packed_k = packed_weights.shape
    k = packed_k * WEIGHTS_PER_BYTE

    supplied_out = out is not None
    if supplied_out:
        if not isinstance(out, torch.Tensor) or out.dtype != torch.bfloat16:
            raise TypeError("out must be a BF16 tensor")
        if (
            out.device != packed_weights.device
            or not out.is_contiguous()
            or out.is_neg()
        ):
            raise ValueError("out must be contiguous on the prepared weight device")
        if out.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        if torch.is_grad_enabled() and out.requires_grad:
            raise RuntimeError("dequantize_scaled_bf16_lut does not support autograd")
        start = out.data_ptr()
        stop = start + out.numel() * out.element_size()
        for source in (packed_weights, scales):
            if start < source.data_ptr() + source.numel() and source.data_ptr() < stop:
                raise ValueError("out must not overlap packed weights or scales")

    with torch.cuda.device(packed_weights.device):
        if out is None:
            out = torch.empty(
                (n, k), dtype=torch.bfloat16, device=packed_weights.device
            )
        output_copy_bits = 128 if out.data_ptr() % 16 == 0 else 16
        _launch_dequantize_scaled_bf16_lut(
            packed_weights,
            scales,
            out,
            n,
            k,
            output_copy_bits,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def _reference_weights(b_packed, b_scales):
    """Look up FP4 codes and expand scales independently on the host."""
    codes = torch.stack((b_packed & 15, b_packed >> 4), dim=-1).flatten(1)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
    magnitudes = levels[(codes & 7).long()]
    values = torch.where((codes & 8) == 0, magnitudes, -magnitudes)
    shifts = b_scales.int().repeat_interleave(WEIGHTS_PER_SCALE, dim=1)
    values = torch.ldexp(values, shifts - 127)
    return torch.where(shifts == 255, torch.nan, values).to(torch.bfloat16)


def solve():
    """Check complete tiles, offset buffers, and all code/scale pairs."""
    n = 3
    for k in (BLOCK_WEIGHTS, BLOCK_WEIGHTS + WEIGHTS_PER_SCALE, BLOCK_WEIGHTS * 2):
        positions = torch.arange(k)
        rows = torch.arange(n)[:, None]
        codes = ((rows * 7 + positions + positions // 7) % 16).byte()
        codes[0, 32:40] = torch.arange(8, dtype=torch.uint8)
        b_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
        groups = torch.arange(k // WEIGHTS_PER_SCALE)
        b_scales = (123 + (rows + groups) % 9).byte()
        b_scales[0, 1] = 126
        expected = _reference_weights(b_packed, b_scales)

        packed_backing = torch.empty(
            b_packed.numel() + 1, dtype=torch.uint8, device="cuda"
        )
        packed_gpu = packed_backing[1:].view_as(b_packed).copy_(b_packed)
        backing = torch.full((n * k + 2,), -99, dtype=torch.bfloat16, device="cuda")
        out = backing[1:-1].view(n, k)
        prepared = repack_mxfp4_weights(packed_gpu, b_scales.cuda())
        assert prepared.words[0, 16:20].tolist() == [0x40, 0x51, 0x62, 0x73]
        result = dequantize_scaled_bf16_lut(prepared, out=out)
        torch.testing.assert_close(
            dequantize_scaled_bf16_lut(prepared).cpu(), expected, rtol=0, atol=0
        )
        assert result is out
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        checkpoint = result[0, 32:40].tolist()
        assert checkpoint == [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
        assert backing[0].item() == backing[-1].item() == -99

    codes = torch.arange(16, dtype=torch.uint8).repeat(256, BLOCK_WEIGHTS // 16)
    b_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    # Adjacent lanes have different scale bytes, including both sides of the branch.
    b_scales = (
        (torch.arange(256)[:, None] + torch.arange(BLOCK_WEIGHTS // WEIGHTS_PER_SCALE))
        % 256
    ).byte()
    expected = _reference_weights(b_packed, b_scales)
    prepared = repack_mxfp4_weights(b_packed.cuda(), b_scales.cuda())
    result = dequantize_scaled_bf16_lut(prepared).cpu()
    torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
    numeric = ~expected.isnan()
    assert torch.equal(
        result.view(torch.int16)[numeric], expected.view(torch.int16)[numeric]
    )
    return f"W[0, 32:40] = {checkpoint}. All 4096 code/scale pairs passed."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
