"""Decode a vector with one NVFP4 weight per thread."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
BLOCK_THREADS = 32


@flyc.kernel
def _dequantize_vector(
    packed: fx.Tensor,
    scales: fx.Tensor,
    tensor_scale: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
):
    packed_view = fx.make_view(fx.get_iter(packed), fx.make_layout(k // 2, 1))
    scale_view = fx.make_view(fx.get_iter(scales), fx.make_layout(k // GROUP_K, 1))
    tensor_scale_view = fx.make_view(fx.get_iter(tensor_scale), fx.make_layout(1, 1))
    output_view = fx.make_view(fx.get_iter(out), fx.make_layout(k, 1))

    # A block spans 32 weights, 16 packed bytes, and two scale groups.
    packed_tiles = fx.flat_divide(packed_view, (BLOCK_THREADS // 2,))
    scale_tiles = fx.flat_divide(scale_view, (BLOCK_THREADS // GROUP_K,))
    output_tiles = fx.flat_divide(output_view, (BLOCK_THREADS,))
    block = fx.block_idx.x
    packed_block_view = fx.slice(packed_tiles, (None, block))
    scale_block_view = fx.slice(scale_tiles, (None, block))
    output_block_view = fx.slice(output_tiles, (None, block))

    lane = fx.thread_idx.x
    weight = block * BLOCK_THREADS + lane
    if weight < k:
        # Neighboring lanes share a packed byte and choose different nibbles.
        packed_index = lane // 2
        # TODO 1. Select the low or high nibble.
        nibble_shift = None
        if nibble_shift is None:
            raise NotImplementedError("Fill in nibble_shift.")
        # TODO 2. Select the 16-weight scale group.
        scale_slot = None
        if scale_slot is None:
            raise NotImplementedError("Fill in scale_slot.")

        packed_byte_tiles = fx.flat_divide(packed_block_view, (1,))
        scale_group_tiles = fx.flat_divide(scale_block_view, (1,))
        output_lane_tiles = fx.flat_divide(output_block_view, (1,))
        packed_source = fx.slice(packed_byte_tiles, (None, packed_index))
        scale_source = fx.slice(scale_group_tiles, (None, scale_slot))
        output_destination = fx.slice(output_lane_tiles, (None, lane))

        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        tensor_scale_register = fx.make_fragment_like(tensor_scale_view)
        output_register = fx.make_fragment_like(output_destination)

        packed_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
        scale_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
        tensor_scale_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        fx.copy(packed_atom, packed_source, packed_register)
        fx.copy(scale_atom, scale_source, scale_register)
        fx.copy(tensor_scale_atom, tensor_scale_view, tensor_scale_register)

        byte = fx.Uint8(packed_register[0]).to(fx.Uint32)
        code = (byte >> nibble_shift) & 15
        exponent = (code >> 1) & 3
        half = (code & 1).to(fx.Float32) * 0.5
        normal = (1.0 + half) * fx.exp2(exponent.to(fx.Float32) - 1.0)
        magnitude = (exponent == 0).select(half, normal)
        value = ((code & 8) != 0).select(-magnitude, magnitude)

        scale_byte = fx.Uint8(scale_register[0]).to(fx.Uint32)
        scale_exp = (scale_byte >> 3) & 15
        mantissa = (scale_byte & 7).to(fx.Float32)
        normal_scale = (1.0 + mantissa * 0.125) * fx.exp2(
            scale_exp.to(fx.Float32) - 7.0
        )
        scale = (scale_exp == 0).select(mantissa * (2.0**-9), normal_scale)
        signed_scale = ((scale_byte & 128) != 0).select(-scale, scale)
        block_scale = ((scale_byte & 127) == 127).select(
            fx.Float32(float("nan")), signed_scale
        )
        multiplier = fx.Float32(tensor_scale_register[0])
        output_register[0] = ((value * block_scale) * multiplier).to(fx.BFloat16)

        output_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
        fx.copy(output_atom, output_register, output_destination)


@flyc.jit
def _launch_dequantize_vector(
    packed, scales, tensor_scale, out, k: fx.Constexpr, stream: fx.Stream
):
    assert k > 0 and k % GROUP_K == 0, "NVFP4 requires complete K16 groups"
    _dequantize_vector(packed, scales, tensor_scale, out, k).launch(
        grid=(fx.ceildiv(k, BLOCK_THREADS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_vector(packed, scales, tensor_scale, k):
    """Decode K weights from one row of packed FP4 and E4M3FN scale bytes."""
    if type(k) is not int or k <= 0 or k % GROUP_K:
        raise ValueError("K must be a positive multiple of 16")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    for tensor, dtype, length in (
        (packed, torch.uint8, k // 2),
        (scales, torch.uint8, k // GROUP_K),
        (tensor_scale, torch.float32, 1),
    ):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"Expected a {dtype} tensor")
        if not tensor.is_cuda or not tensor.is_contiguous() or tensor.is_neg():
            raise ValueError("Inputs must be contiguous GPU tensors")
        if tensor.device != packed.device or tensor.shape != (length,):
            raise ValueError("Input length or device does not match")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("NVFP4 dequantization does not support autograd")
    with torch.cuda.device(packed.device):
        out = torch.empty(k, device=packed.device, dtype=torch.bfloat16)
        _launch_dequantize_vector(
            packed, scales, tensor_scale, out, k, fx.Stream(torch.cuda.current_stream())
        )
    return out


def solve():
    packed = torch.tensor([0x32] * 8 + [0xF2] * 8, dtype=torch.uint8, device="cuda")
    scales = torch.tensor([0x38, 0x3C], dtype=torch.uint8, device="cuda")
    tensor_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    for k in (16, 32):
        actual = dequantize_vector(
            packed[: k // 2],
            scales[: k // GROUP_K],
            tensor_scale,
            k,
        )
        expected = torch.tensor(
            ([0.5, 0.75] * 8 + [0.75, -4.5] * 8)[:k], dtype=torch.bfloat16
        )
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    return "w[0] = 0.5, w[1] = 0.75, w[16] = 0.75."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
