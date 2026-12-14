"""Prepare split-nibble NVFP4 weights and look up scaled BF16 bytes."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import Vector

GROUP_K = 16
GROUP_BYTES = 8
WORD_K = 8
PALETTE_ROWS = 256
PREP_THREADS = 128
MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class RepackedWeights:
    words: torch.Tensor
    scales: torch.Tensor
    palette: torch.Tensor


@dataclass(frozen=True)
class Config:
    block_threads: int = 128


def _check_tensor(name, tensor, dtype, rank, device):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if (
        not tensor.is_cuda
        or tensor.device != device
        or tensor.ndim != rank
        or not tensor.is_contiguous()
        or tensor.is_neg()
    ):
        raise ValueError(f"{name} must be a contiguous rank-{rank} tensor on {device}")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError("NVFP4 dequantization does not support autograd")


def _scale_shape(words, scales):
    n, packed_k = words.shape
    if n <= 0 or packed_k <= 0 or packed_k % GROUP_BYTES:
        raise ValueError("N must be positive and K must be a positive multiple of 16")
    if scales.shape != (n, packed_k // GROUP_BYTES):
        raise ValueError("scales must have shape (N, K/16)")
    return n, packed_k * 2


def _decode_scale_bits(byte):
    magnitude = byte & 127
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (byte & 128) << 24
    return (
        (magnitude == 127)
        .select(fx.Uint32(0x7FC00000), bits | sign)
        .bitcast(fx.Float32)
    )


def _split_nibbles(word):
    # Swap the middle bytes, then exchange nibble positions 1 and 2, and 5 and 6.
    reordered = fx.Uint32(fx.rocdl.perm_b32(word, word, fx.Uint32(0x03010200)))
    different = ((reordered >> 4) ^ reordered) & 0x00F000F0  # noqa: F841
    # TODO 1. Exchange the two nibble pairs using the precomputed XOR difference.
    split_word = None
    if split_word is None:
        raise NotImplementedError("Fill in split_word.")
    return split_word


def _copy_lane(atom, source, destination, lane_size, copy_size):
    if copy_size == lane_size:
        fx.copy(atom, source, destination)
    else:
        source_spans = fx.flat_divide(source, (copy_size,))
        destination_spans = fx.flat_divide(destination, (copy_size,))
        for slot in fx.range_constexpr(lane_size // copy_size):
            source_span = fx.slice(source_spans, (None, slot))
            destination_span = fx.slice(destination_spans, (None, slot))
            fx.copy(atom, source_span, destination_span)


@flyc.kernel
def _repack_nvfp4_weights(
    packed: fx.Tensor,
    tensor_scale: fx.Tensor,
    words: fx.Tensor,
    palette: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    packed_bits: fx.Constexpr,
    scale_is_divisor: fx.Constexpr,
):
    packed_k = k // 2
    packed_view = fx.make_view(
        fx.get_iter(packed), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    words_view = fx.make_view(
        fx.get_iter(words), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    tensor_scale_view = fx.make_view(fx.get_iter(tensor_scale), fx.make_layout(1, 1))
    palette_view = fx.make_view(
        fx.get_iter(palette), fx.make_layout((PALETTE_ROWS, 4), (4, 1))
    )

    # Each weight block selects one channel and one K tile.
    block_k = PREP_THREADS * GROUP_K
    blocks_k = fx.ceildiv(k, block_k).value
    weight_blocks = n * blocks_k
    block = fx.block_idx.x
    lane = fx.thread_idx.x
    if block < weight_blocks:
        block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
        block_coords = fx.idx2crd(block, block_layout)
        block_row = fx.get_scalar(block_coords[0])
        block_col = fx.get_scalar(block_coords[1])

        packed_tiles = fx.flat_divide(packed_view, (1, block_k // 2))
        word_tiles = fx.flat_divide(words_view, (1, block_k // 2))
        packed_block_view = fx.slice(packed_tiles, (None, None, block_row, block_col))
        word_block_view = fx.slice(word_tiles, (None, None, block_row, block_col))

        first_weight = block_col * block_k + lane * GROUP_K
        lane_valid = True if k % block_k == 0 else first_weight < k
        if lane_valid:
            packed_lane_tiles = fx.flat_divide(packed_block_view, (1, GROUP_BYTES))
            word_lane_tiles = fx.flat_divide(word_block_view, (1, GROUP_BYTES))
            packed_source = fx.slice(packed_lane_tiles, (0, None, 0, lane))
            word_destination = fx.slice(word_lane_tiles, (0, None, 0, lane))

            packed_register = fx.make_fragment_like(packed_source)
            word_register = fx.make_fragment_like(word_destination)
            packed_atom = fx.make_copy_atom(fx.UniversalCopy(packed_bits), fx.Uint8)
            word_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Uint8)
            _copy_lane(
                packed_atom,
                packed_source,
                packed_register,
                GROUP_BYTES,
                packed_bits // 8,
            )
            packed_words = packed_register.load().bitcast(fx.Uint32)
            split_words = Vector.from_elements(
                [_split_nibbles(packed_words[0]), _split_nibbles(packed_words[1])],
                fx.Uint32,
            )
            word_register.store(split_words.bitcast(fx.Uint8))
            fx.copy(word_atom, word_register, word_destination)
    else:
        # The remaining blocks select one palette row per lane.
        scale_byte = ((block - weight_blocks) * PREP_THREADS + lane).to(fx.Uint32)
        palette_destination = fx.slice(palette_view, (scale_byte.to(fx.Int32), None))
        palette_register = fx.make_fragment_like(palette_destination)
        tensor_scale_register = fx.make_fragment_like(tensor_scale_view)
        tensor_scale_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        palette_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        fx.copy(tensor_scale_atom, tensor_scale_view, tensor_scale_register)

        block_scale = _decode_scale_bits(scale_byte)
        multiplier = fx.Float32(tensor_scale_register[0])
        if fx.const_expr(scale_is_divisor):
            multiplier = fx.Float32(1.0) / multiplier

        # Pack each byte plane into the four int32 words of the palette row.
        for chunk in fx.range_constexpr(2):
            low_bytes = fx.Uint32(0)
            high_bytes = fx.Uint32(0)
            for slot in fx.range_constexpr(4):
                magnitude = fx.Float32(MAGNITUDES[4 * chunk + slot])
                value = ((magnitude * block_scale) * multiplier).to(fx.BFloat16)
                bits = value.bitcast(fx.Uint16).to(fx.Uint32)
                low_bytes = low_bytes | ((bits & 255) << (8 * slot))
                high_bytes = high_bytes | ((bits >> 8) << (8 * slot))
            palette_register[chunk] = low_bytes.bitcast(fx.Int32)
            palette_register[chunk + 2] = high_bytes.bitcast(fx.Int32)
        fx.copy(palette_atom, palette_register, palette_destination)


@flyc.jit
def _launch_repack_nvfp4_weights(
    packed,
    tensor_scale,
    words,
    palette,
    n: fx.Constexpr,
    k: fx.Constexpr,
    packed_bits: fx.Constexpr,
    scale_is_divisor: fx.Constexpr,
    stream: fx.Stream,
):
    assert k > 0 and k % GROUP_K == 0, "NVFP4 requires complete K16 groups"
    blocks_k = fx.ceildiv(k, PREP_THREADS * GROUP_K).value
    _repack_nvfp4_weights(
        packed, tensor_scale, words, palette, n, k, packed_bits, scale_is_divisor
    ).launch(
        grid=(
            n * blocks_k + PALETTE_ROWS // PREP_THREADS,
            1,
            1,
        ),
        block=(PREP_THREADS, 1, 1),
        stream=stream,
    )


def repack_nvfp4_weights(packed, scales, tensor_scale, *, scale_is_divisor=False):
    """Repack K16 groups and bind a tensor multiplier. The scale bytes are shared."""
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    if not isinstance(packed, torch.Tensor):
        raise TypeError("packed must be a uint8 tensor")
    device = packed.device
    _check_tensor("packed", packed, torch.uint8, 2, device)
    _check_tensor("scales", scales, torch.uint8, 2, device)
    _check_tensor("tensor_scale", tensor_scale, torch.float32, 1, device)
    n, k = _scale_shape(packed, scales)
    if tensor_scale.shape != (1,):
        raise ValueError("tensor_scale must contain one FP32 value")

    with torch.cuda.device(device):
        words = torch.empty_like(packed)
        palette = torch.empty((PALETTE_ROWS, 4), device=device, dtype=torch.int32)
        _launch_repack_nvfp4_weights(
            packed,
            tensor_scale,
            words,
            palette,
            n,
            k,
            8 * math.gcd(GROUP_BYTES, packed.data_ptr()),
            scale_is_divisor,
            fx.Stream(torch.cuda.current_stream()),
        )
    return RepackedWeights(words, scales, palette)


def _lookup_bf16_pairs(codes, low_first, low_last, high_first, high_last):
    selectors = codes & 0x07070707
    low_bytes = fx.Uint32(fx.rocdl.perm_b32(low_last, low_first, selectors))
    high_bytes = fx.Uint32(fx.rocdl.perm_b32(high_last, high_first, selectors))  # noqa: F841
    # A negative block or tensor scale can already set the sign bit in the palette.
    # TODO 2. Apply the FP4 signs to the BF16 high bytes.
    signed_high_bytes = None
    if signed_high_bytes is None:
        raise NotImplementedError("Fill in signed_high_bytes.")
    return (
        fx.Uint32(
            fx.rocdl.perm_b32(signed_high_bytes, low_bytes, fx.Uint32(0x05010400))
        ),
        fx.Uint32(
            fx.rocdl.perm_b32(signed_high_bytes, low_bytes, fx.Uint32(0x07030602))
        ),
    )


@flyc.kernel
def _dequantize_scaled_bf16_lut(
    words: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    block_threads: fx.Constexpr,
    store_bits: fx.Constexpr,
):
    packed_k = k // 2
    scale_k = k // GROUP_K
    packed_view = fx.make_view(
        fx.get_iter(words), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    scale_view = fx.make_view(
        fx.get_iter(scales), fx.make_layout((n, scale_k), (scale_k, 1))
    )
    output_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    palette_view = fx.make_view(
        fx.get_iter(palette), fx.make_layout((PALETTE_ROWS, 4), (4, 1))
    )

    # A flat block ID selects one channel and one K tile.
    block_k = block_threads * GROUP_K
    blocks_k = fx.ceildiv(k, block_k).value
    block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    packed_tiles = fx.flat_divide(packed_view, (1, block_k // 2))
    scale_tiles = fx.flat_divide(scale_view, (1, block_threads))
    output_tiles = fx.flat_divide(output_view, (1, block_k))
    packed_block_view = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block_view = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block_view = fx.slice(output_tiles, (None, None, block_row, block_col))

    lane = fx.thread_idx.x
    first_weight = block_col * block_k + lane * GROUP_K
    lane_valid = True if k % block_k == 0 else first_weight < k
    if lane_valid:
        # A lane owns both words in one K16 group.
        packed_lane_tiles = fx.flat_divide(packed_block_view, (1, GROUP_BYTES))
        scale_lane_tiles = fx.flat_divide(scale_block_view, (1, 1))
        output_lane_tiles = fx.flat_divide(output_block_view, (1, GROUP_K))
        packed_source = fx.slice(packed_lane_tiles, (0, None, 0, lane))
        scale_source = fx.slice(scale_lane_tiles, (0, None, 0, lane))
        output_destination = fx.slice(output_lane_tiles, (0, None, 0, lane))

        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        output_register = fx.make_fragment_like(output_destination)
        packed_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Uint8)
        scale_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
        palette_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        output_atom = fx.make_copy_atom(fx.UniversalCopy(store_bits), fx.BFloat16)
        fx.copy(packed_atom, packed_source, packed_register)
        fx.copy(scale_atom, scale_source, scale_register)

        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
        palette_source = fx.slice(palette_view, (scale_byte, None))
        palette_register = fx.make_fragment_like(palette_source)
        fx.copy(palette_atom, palette_source, palette_register)
        low_first, low_last = (
            fx.Uint32(palette_register[0]),
            fx.Uint32(palette_register[1]),
        )
        high_first, high_last = (
            fx.Uint32(palette_register[2]),
            fx.Uint32(palette_register[3]),
        )

        packed_words = packed_register.load().bitcast(fx.Uint32)
        for word_slot in fx.range_constexpr(GROUP_K // WORD_K):
            word = fx.Uint32(packed_words[word_slot])
            first = _lookup_bf16_pairs(word, low_first, low_last, high_first, high_last)
            last = _lookup_bf16_pairs(
                word >> 4, low_first, low_last, high_first, high_last
            )
            values = Vector.from_elements([*first, *last], fx.Uint32).bitcast(
                fx.BFloat16
            )
            for slot in fx.range_constexpr(WORD_K):
                output_register[word_slot * WORD_K + slot] = values[slot]

        _copy_lane(
            output_atom, output_register, output_destination, GROUP_K, store_bits // 16
        )


@flyc.jit
def _launch_dequantize_scaled_bf16_lut(
    words,
    scales,
    palette,
    out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    block_threads: fx.Constexpr,
    store_bits: fx.Constexpr,
    stream: fx.Stream,
):
    assert k > 0 and k % GROUP_K == 0, "NVFP4 requires complete K16 groups"
    blocks_k = fx.ceildiv(k, block_threads * GROUP_K).value
    _dequantize_scaled_bf16_lut(
        words, scales, palette, out, n, k, block_threads, store_bits
    ).launch(
        grid=(n * blocks_k, 1, 1),
        block=(block_threads, 1, 1),
        stream=stream,
    )


def dequantize_scaled_bf16_lut(prepared, *, out=None, config=None):
    """Decode reusable split-nibble weights directly to BF16."""
    if not isinstance(prepared, RepackedWeights):
        raise TypeError("prepared must come from repack_nvfp4_weights")
    words, scales, palette = prepared.words, prepared.scales, prepared.palette
    device = words.device
    _check_tensor("words", words, torch.uint8, 2, device)
    _check_tensor("scales", scales, torch.uint8, 2, device)
    _check_tensor("palette", palette, torch.int32, 2, device)
    n, k = _scale_shape(words, scales)
    if (
        words.data_ptr() % 8
        or palette.data_ptr() % 16
        or palette.shape != (PALETTE_ROWS, 4)
    ):
        raise ValueError("expected aligned packed words and a 256 by 4 scale palette")
    config = Config() if config is None else config
    if not isinstance(config, Config) or config.block_threads not in (32, 64, 128, 256):
        raise ValueError("choose 32, 64, 128, or 256 block threads")
    supplied_out = out is not None
    if supplied_out:
        _check_tensor("out", out, torch.bfloat16, 2, device)
        if out.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        start, stop = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
        for source in (words, scales, palette):
            source_start = source.data_ptr()
            source_stop = source_start + source.numel() * source.element_size()
            if start < source_stop and source_start < stop:
                raise ValueError("out must not overlap any input")

    with torch.cuda.device(device):
        if out is None:
            out = torch.empty((n, k), device=device, dtype=torch.bfloat16)
        _launch_dequantize_scaled_bf16_lut(
            words,
            scales,
            palette,
            out,
            n,
            k,
            config.block_threads,
            16 * math.gcd(WORD_K, out.data_ptr() // out.element_size()),
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def _reference_weights(packed, scales, tensor_scale, k, *, scale_is_divisor=False):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)[:, :k]
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device
    )
    magnitude = levels[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -magnitude, magnitude)
    scale = scales.view(torch.float8_e4m3fn).float()
    multiplier = tensor_scale.reciprocal() if scale_is_divisor else tensor_scale
    return (
        (values * scale.repeat_interleave(GROUP_K, dim=1)[:, :k]) * multiplier
    ).bfloat16()


def _check_bits(actual, expected):
    actual = actual.cpu()
    assert torch.equal(actual.isnan(), expected.isnan())
    finite = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[finite], expected.view(torch.int16)[finite]
    )


def solve():
    # Block 0, lane 1 owns K16..31 of channel 0.
    n, k = 3, 48
    packed = torch.arange(n * k // 2, dtype=torch.uint8).reshape(n, k // 2)
    packed[0, 8:12] = torch.tensor([0x10, 0x32, 0x54, 0x76], dtype=torch.uint8)
    scales = torch.tensor(
        [[0x38, 0x3C, 0x30], [0x42, 0x44, 0x48], [0x01, 0x28, 0x45]],
        dtype=torch.uint8,
    )
    divisor = torch.tensor([2.0])
    expected = _reference_weights(packed, scales, divisor, k, scale_is_divisor=True)
    packed_storage = torch.empty(packed.numel() + 1, dtype=torch.uint8, device="cuda")
    packed_gpu = packed_storage[1:].view_as(packed)
    packed_gpu.copy_(packed)
    divisor_gpu = divisor.cuda()
    prepared = repack_nvfp4_weights(
        packed_gpu, scales.cuda(), divisor_gpu, scale_is_divisor=True
    )
    assert prepared.words[0, 8:12].tolist() == [0x40, 0x51, 0x62, 0x73]
    divisor_gpu.fill_(1)
    backing = torch.full((n * k + 2,), -99, dtype=torch.bfloat16, device="cuda")
    out = backing[1:-1].view(n, k)
    assert dequantize_scaled_bf16_lut(prepared, out=out) is out
    _check_bits(out, expected)
    _check_bits(dequantize_scaled_bf16_lut(prepared), expected)
    assert backing[0].item() == backing[-1].item() == -99
    checkpoint = out[0, 16:24].tolist()
    assert checkpoint == [0.0, 0.375, 0.75, 1.125, 1.5, 2.25, 3.0, 4.5]

    # Each row has one full workgroup and a final tile with one active lane.
    n, k = 3, (PREP_THREADS + 1) * GROUP_K
    packed = torch.arange(n * k // 2).byte().reshape(n, k // 2)
    scales = (torch.arange(n * (k // GROUP_K)) % 127).byte().reshape(n, k // GROUP_K)
    expected = _reference_weights(packed, scales, divisor, k)
    prepared = repack_nvfp4_weights(packed.cuda(), scales.cuda(), divisor.cuda())
    backing = torch.full((n * k + 3,), -99, dtype=torch.bfloat16, device="cuda")
    out = backing[2:-1].view(n, k)
    assert dequantize_scaled_bf16_lut(prepared, out=out) is out
    _check_bits(out, expected)
    assert torch.all(backing[:2] == -99).item() and backing[-1].item() == -99

    codes = torch.arange(GROUP_K, dtype=torch.uint8)
    packed = (codes[::2] | (codes[1::2] << 4)).repeat(256, 1)
    scales = torch.arange(256).byte().reshape(256, 1)
    for value, is_divisor in (
        (0.10961173474788666, False),
        (-1.75, True),
        (1e-40, False),
        (3e38, False),
        (0.0, True),
        (float("nan"), False),
    ):
        scale = torch.tensor([value], dtype=torch.float32)
        expected = _reference_weights(
            packed, scales, scale, GROUP_K, scale_is_divisor=is_divisor
        )
        prepared = repack_nvfp4_weights(
            packed.cuda(), scales.cuda(), scale.cuda(), scale_is_divisor=is_divisor
        )
        _check_bits(dequantize_scaled_bf16_lut(prepared), expected)
    return f"W[0,16:24] = {checkpoint}. All 4096 code/scale pairs passed."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
