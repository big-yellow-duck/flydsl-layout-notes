"""Reuse one decoded E4M3FN scale across two packed words."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
BLOCK_THREADS = 32
WORD_K = 8
BYTES_PER_WORD = 4


def _lookup(word):
    # The selected byte supplies FP32 bits 29:22 of the magnitude.
    low, high = fx.Uint32(0xFFFEFC00), fx.Uint32(0x03020100)
    even_codes = word & 0x07070707
    odd_codes = (word >> 4) & 0x07070707
    return (
        fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes)),
        fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes)),
    )


def _lookup_value(word, magnitudes, slot):
    code = (word >> (4 * slot)) & 15
    byte = (magnitudes[slot % 2] >> (8 * (slot // 2))) & 255
    return ((byte << 22) | ((code & 12) << 28)).bitcast(fx.Float32)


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


@flyc.kernel
def _dequantize_scale_group(
    packed: fx.Tensor,
    scales: fx.Tensor,
    tensor_scale: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    packed_bits: fx.Constexpr,
    store_bits: fx.Constexpr,
):
    packed_k = fx.ceildiv(k, 2).value
    scale_k = fx.ceildiv(k, GROUP_K).value
    packed_view = fx.make_view(
        fx.get_iter(packed), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    scale_view = fx.make_view(
        fx.get_iter(scales), fx.make_layout((n, scale_k), (scale_k, 1))
    )
    output_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    tensor_scale_view = fx.make_view(fx.get_iter(tensor_scale), fx.make_layout(1, 1))

    # A flat block ID selects one channel and one K tile.
    block_k = BLOCK_THREADS * weights_per_lane
    blocks_k = fx.ceildiv(k, block_k).value
    block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
    flat_block_idx = fx.block_idx.x
    block_coords = fx.idx2crd(flat_block_idx, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    # Each operand measures the same K tile in its own storage units.
    packed_tiles = fx.flat_divide(packed_view, (1, block_k // 2))
    scale_tiles = fx.flat_divide(scale_view, (1, block_k // GROUP_K))
    output_tiles = fx.flat_divide(output_view, (1, block_k))

    packed_block_view = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block_view = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block_view = fx.slice(output_tiles, (None, None, block_row, block_col))

    lane = fx.thread_idx.x
    lane_weight = lane * weights_per_lane
    first_weight = block_col * block_k + lane_weight
    lane_valid = True if k % block_k == 0 else first_weight < k
    if lane_valid:
        bytes_per_lane = fx.ceildiv(weights_per_lane, 2).value
        # TODO 1. Select the scale group for this lane within the block.
        scale_slot = None
        if scale_slot is None:
            raise NotImplementedError("Fill in scale_slot.")

        # Select the lane's packed bytes, scale byte, and BF16 output span.
        packed_lane_tiles = fx.flat_divide(packed_block_view, (1, bytes_per_lane))
        scale_group_tiles = fx.flat_divide(scale_block_view, (1, 1))
        output_lane_tiles = fx.flat_divide(output_block_view, (1, weights_per_lane))

        packed_source = fx.slice(packed_lane_tiles, (0, None, 0, lane))
        scale_source = fx.slice(scale_group_tiles, (0, None, 0, scale_slot))
        output_destination = fx.slice(output_lane_tiles, (0, None, 0, lane))

        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        tensor_scale_register = fx.make_fragment_like(tensor_scale_view)
        output_register = fx.make_fragment_like(output_destination)

        packed_atom = fx.make_copy_atom(fx.UniversalCopy(packed_bits), fx.Uint8)
        scale_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
        tensor_scale_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        if k % weights_per_lane:
            source_bytes = fx.flat_divide(packed_source, (1,))
            register_bytes = fx.flat_divide(packed_register, (1,))
            for byte_slot in fx.range_constexpr(bytes_per_lane):
                packed_register[byte_slot] = fx.Uint8(0)
                if first_weight + 2 * byte_slot < k:
                    source_byte = fx.slice(source_bytes, (None, byte_slot))
                    register_byte = fx.slice(register_bytes, (None, byte_slot))
                    fx.copy(packed_atom, source_byte, register_byte)
        else:
            # A wide atom copies the whole lane span when the address allows it.
            bytes_per_copy = packed_bits // 8
            if bytes_per_copy == bytes_per_lane:
                fx.copy(packed_atom, packed_source, packed_register)
            else:
                packed_source_spans = fx.flat_divide(packed_source, (bytes_per_copy,))
                packed_register_spans = fx.flat_divide(
                    packed_register, (bytes_per_copy,)
                )
                for copy_slot in fx.range_constexpr(bytes_per_lane // bytes_per_copy):
                    source_span = fx.slice(packed_source_spans, (None, copy_slot))
                    register_span = fx.slice(packed_register_spans, (None, copy_slot))
                    fx.copy(packed_atom, source_span, register_span)
        fx.copy(scale_atom, scale_source, scale_register)
        fx.copy(tensor_scale_atom, tensor_scale_view, tensor_scale_register)

        byte = fx.Uint8(scale_register[0]).to(fx.Uint32)
        block_scale = _decode_scale_bits(byte)
        multiplier = fx.Float32(tensor_scale_register[0])

        for word_slot in fx.range_constexpr(weights_per_lane // WORD_K):
            # TODO 2. Select the first byte of this word within the lane.
            first_byte = None
            if first_byte is None:
                raise NotImplementedError("Fill in first_byte.")
            word = fx.Uint32(0)
            for offset in fx.range_constexpr(BYTES_PER_WORD):
                packed_byte = fx.Uint8(packed_register[first_byte + offset]).to(
                    fx.Uint32
                )
                word |= packed_byte << (8 * offset)
            magnitudes = _lookup(word)
            for slot in fx.range_constexpr(WORD_K):
                value = _lookup_value(word, magnitudes, slot)
                output_register[word_slot * WORD_K + slot] = (
                    (value * block_scale) * multiplier
                ).to(fx.BFloat16)

        output_atom = fx.make_copy_atom(fx.UniversalCopy(store_bits), fx.BFloat16)
        if k % weights_per_lane:
            output_slots = fx.flat_divide(output_register, (1,))
            destinations = fx.flat_divide(output_destination, (1,))
            for slot in fx.range_constexpr(weights_per_lane):
                if first_weight + slot < k:
                    register_slot = fx.slice(output_slots, (None, slot))
                    destination_slot = fx.slice(destinations, (None, slot))
                    fx.copy(output_atom, register_slot, destination_slot)
        else:
            # An output copy spans one or more adjacent BF16 values.
            weights_per_copy = store_bits // 16
            if weights_per_copy == weights_per_lane:
                fx.copy(output_atom, output_register, output_destination)
            else:
                output_register_spans = fx.flat_divide(
                    output_register, (weights_per_copy,)
                )
                output_destination_spans = fx.flat_divide(
                    output_destination, (weights_per_copy,)
                )
                for copy_slot in fx.range_constexpr(
                    weights_per_lane // weights_per_copy
                ):
                    register_span = fx.slice(output_register_spans, (None, copy_slot))
                    destination_span = fx.slice(
                        output_destination_spans, (None, copy_slot)
                    )
                    fx.copy(output_atom, register_span, destination_span)


@flyc.jit
def _launch_dequantize_scale_group(
    packed,
    scales,
    tensor_scale,
    out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    packed_bits: fx.Constexpr,
    store_bits: fx.Constexpr,
    stream: fx.Stream,
):
    blocks_k = fx.ceildiv(k, BLOCK_THREADS * weights_per_lane).value
    _dequantize_scale_group(
        packed,
        scales,
        tensor_scale,
        out,
        n,
        k,
        weights_per_lane,
        packed_bits,
        store_bits,
    ).launch(
        grid=(n * blocks_k, 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_scale_group(
    packed, scales, tensor_scale, k, *, weights_per_lane=GROUP_K, out=None
):
    """Reuse one decoded E4M3FN scale across two packed words."""
    if type(k) is not int or k <= 0:
        raise ValueError("K must be a positive integer")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    if weights_per_lane not in (WORD_K, GROUP_K):
        raise ValueError("Unsupported number of weights per lane")
    for name, tensor, dtype, rank in (
        ("packed", packed, torch.uint8, 2),
        ("scales", scales, torch.uint8, 2),
        ("tensor_scale", tensor_scale, torch.float32, 1),
        ("out", out, torch.bfloat16, 2),
    ):
        if name == "out" and tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if (
            tensor.ndim != rank
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous rank-{rank} GPU tensor")
        if tensor.device != packed.device:
            raise ValueError("All tensors must be on the same GPU")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("NVFP4 dequantization does not support autograd")
    n = packed.shape[0]
    packed_k = math.ceil(k / 2)
    if (
        n <= 0
        or packed.shape != (n, packed_k)
        or scales.shape != (n, math.ceil(k / GROUP_K))
    ):
        raise ValueError("Packed weights and scales must match the logical (N, K)")
    if tensor_scale.shape != (1,):
        raise ValueError("tensor_scale must contain one FP32 value")
    if out is not None:
        if out.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        start = out.data_ptr()
        end = start + out.numel() * out.element_size()
        for source in (packed, scales, tensor_scale):
            source_start = source.data_ptr()
            source_end = source_start + source.numel() * source.element_size()
            if start < source_end and source_start < end:
                raise ValueError("out must not overlap any input")

    with torch.cuda.device(packed.device):
        supplied_out = out is not None
        if out is None:
            out = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
        packed_bytes = weights_per_lane // 2
        packed_bits = 8
        if k % weights_per_lane == 0 and packed.data_ptr() % packed_bytes == 0:
            packed_bits = packed_bytes * 8
        store_bits = 16
        if k % weights_per_lane == 0 and out.data_ptr() % 16 == 0:
            store_bits = 128
        _launch_dequantize_scale_group(
            packed,
            scales,
            tensor_scale,
            out,
            n,
            k,
            weights_per_lane,
            packed_bits,
            store_bits,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def _reference_weights(packed, scales, tensor_scale, k):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)[:, :k]
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device
    )
    magnitude = levels[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -magnitude, magnitude)
    scale = scales.view(torch.float8_e4m3fn).float()
    return (
        (values * scale.repeat_interleave(GROUP_K, dim=1)[:, :k]) * tensor_scale
    ).bfloat16()


def _check_bits(actual, expected):
    actual = actual.cpu()
    assert torch.equal(actual.isnan(), expected.isnan())
    finite = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[finite], expected.view(torch.int16)[finite]
    )


def solve():
    tensor_scale = torch.tensor([0.5], dtype=torch.float32)
    for k in (17, 512, 513):
        byte_count = math.ceil(k / 2)
        group_count = math.ceil(k / GROUP_K)
        packed = torch.tensor(
            [[0x32] * byte_count, [0x54] * byte_count], dtype=torch.uint8
        )
        scales = torch.tensor(
            [[0x38] + [0x3C] * (group_count - 1), [0x38] + [0x01] * (group_count - 1)],
            dtype=torch.uint8,
        )
        expected = _reference_weights(packed, scales, tensor_scale, k)
        assert expected[0, 16].item() == 0.75
        assert expected[1, 16].item() == 2**-9
        for options in ({"weights_per_lane": 8}, {}):
            storage = torch.full((2 * k + 2,), -99, device="cuda", dtype=torch.bfloat16)
            offset_out = storage[1:-1].view(2, k)
            actual = dequantize_scale_group(
                packed.cuda(), scales.cuda(), tensor_scale.cuda(), k, **options
            )
            _check_bits(actual, expected)
            assert (
                dequantize_scale_group(
                    packed.cuda(),
                    scales.cuda(),
                    tensor_scale.cuda(),
                    k,
                    out=offset_out,
                    **options,
                )
                is offset_out
            )
            _check_bits(offset_out, expected)
            assert storage[0].item() == storage[-1].item() == -99

    # Each output channel pairs one E4M3FN byte with all 16 FP4 codes.
    pairs = torch.arange(0, 16, 2, dtype=torch.uint8)
    packed = (pairs | ((pairs + 1) << 4)).expand(256, -1).contiguous()
    scales = torch.arange(256, dtype=torch.uint8).reshape(256, 1)
    expected = _reference_weights(packed, scales, tensor_scale, 16)
    for options in ({"weights_per_lane": 8}, {}):
        actual = dequantize_scale_group(
            packed.cuda(), scales.cuda(), tensor_scale.cuda(), 16, **options
        )
        _check_bits(actual, expected)
    return "W[0, 16] = 0.75, W[1, 16] = 0.001953125."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
