"""Tune lane ownership and arithmetic for checkpoint-native NVFP4 decoding."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
WORD_K = 8
BYTES_PER_WORD = 4


@dataclass(frozen=True)
class Config:
    weights_per_lane: int = 8
    block_threads: int = 128
    use_lut: bool = True
    use_bit_scale: bool = True
    wide_store: bool = True
    wide_load: bool = True
    packed_multiply: bool = False


GFX1151_CONFIGS = {
    (2, 32): Config(2, 256, use_lut=False, use_bit_scale=False, wide_store=False),
    (256, 3072): Config(16, 32),
    (1025, 8208): Config(16, 64),
    (5120, 17408): Config(8, 128, use_lut=False, use_bit_scale=False, wide_store=False),
    (17408, 5120): Config(8, 128, use_lut=False, use_bit_scale=False, wide_store=False),
    # Preserve the archived selections for compact K-tail inputs.
    (2, 17): Config(1, 64, use_lut=False, use_bit_scale=False, wide_store=False),
    (1025, 8193): Config(16, 128, packed_multiply=True),
}


def _decode_fp4(code):
    exponent = (code >> 1) & 3
    half = (code & 1).to(fx.Float32) * 0.5
    normal = (1.0 + half) * fx.exp2(exponent.to(fx.Float32) - 1.0)
    magnitude = (exponent == 0).select(half, normal)
    return ((code & 8) != 0).select(-magnitude, magnitude)


def _decode_scale_arithmetic(byte):
    exponent = (byte >> 3) & 15
    mantissa = (byte & 7).to(fx.Float32)
    normal = (1.0 + mantissa * 0.125) * fx.exp2(exponent.to(fx.Float32) - 7.0)
    magnitude = (exponent == 0).select(mantissa * (2.0**-9), normal)
    signed = ((byte & 128) != 0).select(-magnitude, magnitude)
    return ((byte & 127) == 127).select(fx.Float32(float("nan")), signed)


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


@flyc.kernel
def _dequantize_tuned(
    packed: fx.Tensor,
    scales: fx.Tensor,
    tensor_scale: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    block_threads: fx.Constexpr,
    use_lut: fx.Constexpr,
    use_bit_scale: fx.Constexpr,
    packed_multiply: fx.Constexpr,
    packed_bits: fx.Constexpr,
    store_bits: fx.Constexpr,
    scale_is_divisor: fx.Constexpr,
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
    block_k = block_threads * weights_per_lane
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
    complete_lane = (
        True if k % weights_per_lane == 0 else first_weight + weights_per_lane <= k
    )
    if lane_valid:
        bytes_per_lane = fx.ceildiv(weights_per_lane, 2).value
        scale_slot = lane_weight // GROUP_K
        packed_tile = lane if weights_per_lane > 1 else lane_weight // 2

        # Select the lane's packed bytes, scale byte, and BF16 output span.
        packed_lane_tiles = fx.flat_divide(packed_block_view, (1, bytes_per_lane))
        scale_group_tiles = fx.flat_divide(scale_block_view, (1, 1))
        output_lane_tiles = fx.flat_divide(output_block_view, (1, weights_per_lane))

        packed_source = fx.slice(packed_lane_tiles, (0, None, 0, packed_tile))
        scale_source = fx.slice(scale_group_tiles, (0, None, 0, scale_slot))
        output_destination = fx.slice(output_lane_tiles, (0, None, 0, lane))

        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        tensor_scale_register = fx.make_fragment_like(tensor_scale_view)
        output_register = fx.make_fragment_like(output_destination)

        packed_atom = fx.make_copy_atom(fx.UniversalCopy(packed_bits), fx.Uint8)
        scale_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
        tensor_scale_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        if complete_lane:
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
        else:
            source_bytes = fx.flat_divide(packed_source, (1,))
            register_bytes = fx.flat_divide(packed_register, (1,))
            for byte_slot in fx.range_constexpr(bytes_per_lane):
                packed_register[byte_slot] = fx.Uint8(0)
                if first_weight + 2 * byte_slot < k:
                    source_byte = fx.slice(source_bytes, (None, byte_slot))
                    register_byte = fx.slice(register_bytes, (None, byte_slot))
                    fx.copy(packed_atom, source_byte, register_byte)
        fx.copy(scale_atom, scale_source, scale_register)
        fx.copy(tensor_scale_atom, tensor_scale_view, tensor_scale_register)

        byte = fx.Uint8(scale_register[0]).to(fx.Uint32)
        block_scale = (
            _decode_scale_bits(byte)
            if use_bit_scale
            else _decode_scale_arithmetic(byte)
        )
        multiplier = fx.Float32(tensor_scale_register[0])
        if scale_is_divisor:
            multiplier = fx.Float32(1.0) / multiplier

        if use_lut:
            # Both weights in each FP16 pair use this lane's block scale.
            half_scale = (  # noqa: F841 -- consumed by TODO 1
                fx.Vector.from_elements(
                    (block_scale.to(fx.Float16), block_scale.to(fx.Float16)),
                    fx.Float16,
                )
                if packed_multiply
                else None
            )
            for word_slot in fx.range_constexpr(weights_per_lane // WORD_K):
                first_byte = word_slot * BYTES_PER_WORD
                word = fx.Uint32(0)
                for offset in fx.range_constexpr(BYTES_PER_WORD):
                    packed_byte = fx.Uint8(packed_register[first_byte + offset]).to(
                        fx.Uint32
                    )
                    word |= packed_byte << (8 * offset)
                magnitudes = _lookup(word)
                if packed_multiply:
                    for pair in fx.range_constexpr(WORD_K // 2):
                        even = _lookup_value(word, magnitudes, 2 * pair)
                        odd = _lookup_value(word, magnitudes, 2 * pair + 1)
                        values = fx.Vector.from_elements(  # noqa: F841 -- consumed by TODO 1
                            (even.to(fx.Float16), odd.to(fx.Float16)), fx.Float16
                        )
                        # TODO 1. Multiply the two FP16 weights by the shared FP16 scale.
                        products = None
                        if products is None:
                            raise NotImplementedError("Fill in products.")
                        for slot in fx.range_constexpr(2):
                            product = fx.Float16(products[slot]).to(fx.Float32)
                            output_register[word_slot * WORD_K + 2 * pair + slot] = (
                                product * multiplier
                            ).to(fx.BFloat16)
                else:
                    for slot in fx.range_constexpr(WORD_K):
                        value = _lookup_value(word, magnitudes, slot)
                        output_register[word_slot * WORD_K + slot] = (
                            (value * block_scale) * multiplier
                        ).to(fx.BFloat16)
        else:
            for slot in fx.range_constexpr(weights_per_lane):
                packed_byte = fx.Uint8(packed_register[slot // 2]).to(fx.Uint32)
                nibble = lane_weight % 2 if weights_per_lane == 1 else slot % 2
                code = (packed_byte >> (4 * nibble)) & 15
                value = _decode_fp4(code)
                output_register[slot] = ((value * block_scale) * multiplier).to(
                    fx.BFloat16
                )

        output_atom = fx.make_copy_atom(fx.UniversalCopy(store_bits), fx.BFloat16)
        if complete_lane:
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
        else:
            output_slots = fx.flat_divide(output_register, (1,))
            destinations = fx.flat_divide(output_destination, (1,))
            for slot in fx.range_constexpr(weights_per_lane):
                if first_weight + slot < k:
                    register_slot = fx.slice(output_slots, (None, slot))
                    destination_slot = fx.slice(destinations, (None, slot))
                    fx.copy(output_atom, register_slot, destination_slot)


@flyc.jit
def _launch_dequantize_tuned(
    packed,
    scales,
    tensor_scale,
    out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    block_threads: fx.Constexpr,
    use_lut: fx.Constexpr,
    use_bit_scale: fx.Constexpr,
    packed_multiply: fx.Constexpr,
    packed_bits: fx.Constexpr,
    store_bits: fx.Constexpr,
    scale_is_divisor: fx.Constexpr,
    stream: fx.Stream,
):
    blocks_k = fx.ceildiv(k, block_threads * weights_per_lane).value
    _dequantize_tuned(
        packed,
        scales,
        tensor_scale,
        out,
        n,
        k,
        weights_per_lane,
        block_threads,
        use_lut,
        use_bit_scale,
        packed_multiply,
        packed_bits,
        store_bits,
        scale_is_divisor,
    ).launch(
        grid=(n * blocks_k, 1, 1),
        block=(block_threads, 1, 1),
        stream=stream,
    )


def dequantize_tuned(
    packed, scales, tensor_scale, k, *, config=None, out=None, scale_is_divisor=False
):
    """Decode checkpoint rows to BF16. A checkpoint divisor can be passed directly."""
    if type(k) is not int or k <= 0:
        raise ValueError("K must be a positive integer")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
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
    if config is None:
        arch = torch.cuda.get_device_properties(packed.device).gcnArchName.split(":")[0]
        config = (
            GFX1151_CONFIGS.get((n, k), Config()) if arch == "gfx1151" else Config()
        )
    if config.weights_per_lane not in (1, 2, 8, 16) or config.block_threads not in (
        32,
        64,
        128,
        256,
    ):
        raise ValueError(
            "Choose 1, 2, 8, or 16 weights per lane and 32 to 256 block threads"
        )
    if config.use_lut and config.weights_per_lane < WORD_K:
        raise ValueError("The LUT needs at least one complete word per lane")
    if config.packed_multiply and not config.use_lut:
        raise ValueError("Packed multiply uses the word LUT")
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
        weights_per_lane = config.weights_per_lane
        full_lanes = k % weights_per_lane == 0
        packed_bytes = max(1, weights_per_lane // 2)
        aligned_input = packed_k % packed_bytes == packed.data_ptr() % packed_bytes == 0
        packed_bits = (
            packed_bytes * 8 if config.wide_load and full_lanes and aligned_input else 8
        )
        aligned_output = k % 8 == 0 and out.data_ptr() % 16 == 0
        store_bits = (
            128
            if config.wide_store
            and weights_per_lane >= WORD_K
            and full_lanes
            and aligned_output
            else 16
        )
        _launch_dequantize_tuned(
            packed,
            scales,
            tensor_scale,
            out,
            n,
            k,
            weights_per_lane,
            config.block_threads,
            config.use_lut,
            config.use_bit_scale,
            config.packed_multiply,
            packed_bits,
            store_bits,
            scale_is_divisor,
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
    packed = torch.tensor([[0x32] * 16, [0x54] * 16], dtype=torch.uint8)
    scales = torch.tensor([[0x38, 0x3C], [0x38, 0x01]], dtype=torch.uint8)
    multiplier = torch.tensor([0.5], dtype=torch.float32)
    for config in (
        None,
        Config(1, 32, False),
        Config(),
        Config(16, packed_multiply=True),
    ):
        expected = _reference_weights(packed, scales, multiplier, 32)
        storage = torch.full((66,), -99, device="cuda", dtype=torch.bfloat16)
        out = storage[1:-1].view(2, 32)
        actual = dequantize_tuned(
            packed.cuda(), scales.cuda(), multiplier.cuda(), 32, config=config, out=out
        )
        _check_bits(actual, expected)
        assert storage[0].item() == storage[-1].item() == -99
    assert expected[0, 16].item() == 0.75

    # Use every code and scale byte and a midpoint-sensitive FP32 multiplier.
    packed = torch.arange(0, 16, 2, dtype=torch.uint8)
    packed = (packed | ((packed + 1) << 4)).expand(256, -1).contiguous()
    scales = torch.arange(256, dtype=torch.uint8).reshape(256, 1)
    for tensor_scale, divisor in (
        (torch.tensor([0.10961173474788666]), False),
        (torch.tensor([2.0]), True),
    ):
        expected = _reference_weights(
            packed, scales, tensor_scale, 16, scale_is_divisor=divisor
        )
        for config in (
            Config(8, use_bit_scale=False),
            Config(),
            Config(16, packed_multiply=True),
        ):
            actual = dequantize_tuned(
                packed.cuda(),
                scales.cuda(),
                tensor_scale.cuda(),
                16,
                config=config,
                scale_is_divisor=divisor,
            )
            _check_bits(actual, expected)
    return "W[0, 16] = 0.75. All 4,096 code–scale pairs match."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
