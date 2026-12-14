"""Reuse the decoded scale across two packed words and tune lane ownership."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
WORD_K = 8


@dataclass(frozen=True)
class Config:
    weights_per_lane: int = 8
    block_threads: int = 128


GFX1151_CONFIGS = {
    (2, 32): Config(8, 32),
    (256, 3072): Config(16, 64),
    (1025, 8208): Config(16, 32),
    (5120, 17408): Config(8, 256),
    (17408, 5120): Config(8, 256),
}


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
def _dequantize_scale_group(
    packed: fx.Tensor,
    scales: fx.Tensor,
    tensor_scale: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    block_threads: fx.Constexpr,
    packed_bits: fx.Constexpr,
    store_bits: fx.Constexpr,
    scale_is_divisor: fx.Constexpr,
):
    packed_k = k // 2
    scale_k = k // GROUP_K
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
    if lane_valid:
        bytes_per_lane = weights_per_lane // 2
        # TODO 1. Select the scale group that contains this lane's first weight.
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
        _copy_lane(
            packed_atom,
            packed_source,
            packed_register,
            bytes_per_lane,
            packed_bits // 8,
        )
        fx.copy(scale_atom, scale_source, scale_register)
        fx.copy(tensor_scale_atom, tensor_scale_view, tensor_scale_register)

        byte = fx.Uint8(scale_register[0]).to(fx.Uint32)
        block_scale = _decode_scale_bits(byte)
        multiplier = fx.Float32(tensor_scale_register[0])
        if scale_is_divisor:
            multiplier = fx.Float32(1.0) / multiplier

        words = packed_register.load().bitcast(fx.Uint32)
        # TODO 2. Count how many packed words this lane owns.
        words_per_lane = None
        if words_per_lane is None:
            raise NotImplementedError("Fill in words_per_lane.")
        for word_slot in fx.range_constexpr(words_per_lane):
            word = fx.Uint32(words[word_slot])
            magnitudes = _lookup(word)
            for slot in fx.range_constexpr(WORD_K):
                value = _lookup_value(word, magnitudes, slot)
                output_register[word_slot * WORD_K + slot] = (
                    (value * block_scale) * multiplier
                ).to(fx.BFloat16)

        output_atom = fx.make_copy_atom(fx.UniversalCopy(store_bits), fx.BFloat16)
        _copy_lane(
            output_atom,
            output_register,
            output_destination,
            weights_per_lane,
            store_bits // 16,
        )


@flyc.jit
def _launch_dequantize_scale_group(
    packed,
    scales,
    tensor_scale,
    out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    block_threads: fx.Constexpr,
    packed_bits: fx.Constexpr,
    store_bits: fx.Constexpr,
    scale_is_divisor: fx.Constexpr,
    stream: fx.Stream,
):
    assert k > 0 and k % GROUP_K == 0, "NVFP4 requires complete K16 groups"
    blocks_k = fx.ceildiv(k, block_threads * weights_per_lane).value
    _dequantize_scale_group(
        packed,
        scales,
        tensor_scale,
        out,
        n,
        k,
        weights_per_lane,
        block_threads,
        packed_bits,
        store_bits,
        scale_is_divisor,
    ).launch(
        grid=(n * blocks_k, 1, 1),
        block=(block_threads, 1, 1),
        stream=stream,
    )


def dequantize_scale_group(
    packed,
    scales,
    tensor_scale,
    k,
    *,
    config=None,
    weights_per_lane=None,
    out=None,
    scale_is_divisor=False,
):
    """Decode checkpoint rows to BF16. A checkpoint divisor can be passed directly."""
    if type(k) is not int or k <= 0 or k % GROUP_K:
        raise ValueError("K must be a positive multiple of 16")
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
    packed_k = k // 2
    if n <= 0 or packed.shape != (n, packed_k) or scales.shape != (n, k // GROUP_K):
        raise ValueError("Packed weights and scales must match the logical (N, K)")
    if tensor_scale.shape != (1,):
        raise ValueError("tensor_scale must contain one FP32 value")
    if weights_per_lane is not None and config is not None:
        raise ValueError("Pass either config or weights_per_lane")
    if weights_per_lane is not None:
        config = Config(weights_per_lane=weights_per_lane, block_threads=32)
    if config is None:
        arch = torch.cuda.get_device_properties(packed.device).gcnArchName.split(":")[0]
        config = (
            GFX1151_CONFIGS.get((n, k), Config()) if arch == "gfx1151" else Config()
        )
    if not isinstance(config, Config):
        raise TypeError("config must be a Config")
    if config.weights_per_lane not in (8, 16) or config.block_threads not in (
        32,
        64,
        128,
        256,
    ):
        raise ValueError("Choose 8 or 16 weights per lane and 32 to 256 block threads")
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
        packed_bits = 8 * math.gcd(weights_per_lane // 2, packed.data_ptr())
        store_bits = 16 * math.gcd(WORD_K, out.data_ptr() // out.element_size())
        _launch_dequantize_scale_group(
            packed,
            scales,
            tensor_scale,
            out,
            n,
            k,
            weights_per_lane,
            config.block_threads,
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
    for options in ({}, {"weights_per_lane": 8}, {"config": Config(16, 32)}):
        expected = _reference_weights(packed, scales, multiplier, 32)
        storage = torch.full((66,), -99, device="cuda", dtype=torch.bfloat16)
        out = storage[1:-1].view(2, 32)
        actual = dequantize_scale_group(
            packed.cuda(), scales.cuda(), multiplier.cuda(), 32, out=out, **options
        )
        _check_bits(actual, expected)
        assert storage[0].item() == storage[-1].item() == -99
    assert expected[0, 16].item() == 0.75
    assert expected[1, 16].item() == 2**-9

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
        for config in (Config(), Config(16)):
            actual = dequantize_scale_group(
                packed.cuda(),
                scales.cuda(),
                tensor_scale.cuda(),
                16,
                config=config,
                scale_is_divisor=divisor,
            )
            _check_bits(actual, expected)
    # Offset buffers exercise each copy width on complete groups.
    for k in (16, 528):
        packed_k = k // 2
        packed = torch.arange(3 * packed_k, dtype=torch.uint8).reshape(3, packed_k)
        scales = torch.full((3, k // GROUP_K), 0x3C, dtype=torch.uint8)
        expected = _reference_weights(packed, scales, multiplier, k)
        for offset in (0, 1, 2, 4):
            source = torch.empty(
                packed.numel() + offset, dtype=torch.uint8, device="cuda"
            )
            packed_gpu = source[offset:].view_as(packed)
            packed_gpu.copy_(packed)
            storage = torch.full(
                (3 * k + offset + 1,), -99, device="cuda", dtype=torch.bfloat16
            )
            out = storage[offset:-1].view(3, k)
            for width in (8, 16):
                actual = dequantize_scale_group(
                    packed_gpu,
                    scales.cuda(),
                    multiplier.cuda(),
                    k,
                    config=Config(width, 32),
                    out=out,
                )
                assert actual is out
                _check_bits(actual, expected)
                assert torch.all(storage[:offset] == -99).item()
                assert storage[-1].item() == -99
    try:
        dequantize_scale_group(packed_gpu, scales.cuda(), multiplier.cuda(), k - 1)
    except ValueError as error:
        assert "positive multiple of 16" in str(error)
    else:
        raise AssertionError("An incomplete K16 group was accepted")
    return "W[0, 16] = 0.75. All 4,096 code–scale pairs match."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
