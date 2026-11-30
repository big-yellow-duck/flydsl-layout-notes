"""Check the packed byte count, scale count, and output shape of 1D MXFP4."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

BLOCK_THREADS = 64


@flyc.kernel
def _dequantize_vector(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    weight_count: fx.Constexpr,
):
    # One thread decodes one logical weight.
    weight = fx.block_idx.x * BLOCK_THREADS + fx.thread_idx.x
    if weight < weight_count:
        b_packed_byte = fx.Uint8(b_packed[weight // 2]).to(fx.Int32)
        nibble = (b_packed_byte >> (4 * (weight % 2))) & 0xF

        # E2M1 uses one sign bit, two exponent bits and one mantissa bit.
        exponent = (nibble >> 1) & 3
        half = (nibble & 1).to(fx.Float32) * 0.5
        normal = (1.0 + half) * fx.exp2(exponent.to(fx.Float32) - 1.0)
        magnitude = (exponent == 0).select(half, normal)
        value = ((nibble & 8) != 0).select(-magnitude, magnitude)

        b_scale_byte = fx.Uint8(b_scales[weight // 32]).to(fx.Int32)
        power = b_scale_byte - 127
        # ldexp computes value * 2**power as one operation.
        scaled = fx.Float32(
            llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
        )
        scaled = (b_scale_byte == 255).select(fx.Float32(float("nan")), scaled)
        out[weight] = scaled.to(fx.BFloat16)


@flyc.jit
def _launch_dequantize_vector(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    weight_count: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_vector(b_packed, b_scales, out, weight_count).launch(
        grid=(fx.ceildiv(weight_count, BLOCK_THREADS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_vector(b_packed, b_scales, weight_count):
    """Decode a packed vector using its logical length and one scale per 32 weights."""
    if type(weight_count) is not int or weight_count <= 0:
        raise ValueError("weight_count must be a positive integer")

    # TODO 1. Count the bytes needed for weight_count FP4 codes.
    packed_count = None
    packed_count = math.ceil(weight_count / 2)
    if packed_count is None:
        raise NotImplementedError("Fill in packed_count.")

    # TODO 2. Count the scales, including a scale for any partial block.
    scale_count = None
    scale_count = math.ceil(weight_count / 32)
    if scale_count is None:
        raise NotImplementedError("Fill in scale_count.")

    # TODO 3. Set the decoded 1D shape using the logical weight count.
    output_shape = None
    output_shape = (weight_count,)
    if output_shape is None:
        raise NotImplementedError("Fill in output_shape.")

    if b_packed.shape != (packed_count,):
        raise ValueError(f"b_packed must have shape ({packed_count},)")
    if b_scales.shape != (scale_count,):
        raise ValueError(f"b_scales must have shape ({scale_count},)")

    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    for tensor in (b_packed, b_scales):
        if (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.dtype != torch.uint8
        ):
            raise TypeError("Packed weights and scales must be uint8 tensors")
        if (
            not tensor.is_cuda
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError("Packed weights and scales must be contiguous GPU tensors")
    if b_packed.device != b_scales.device:
        raise ValueError("Packed weights and scales must be on the same GPU")

    with torch.cuda.device(b_packed.device):
        out = torch.empty(output_shape, dtype=torch.bfloat16, device=b_packed.device)
        _launch_dequantize_vector(
            b_packed,
            b_scales,
            out,
            weight_count,
            fx.Stream(torch.cuda.current_stream()),
        )
    return out


def solve():
    """Check every output value, including the transition into a partial block."""
    for weight_count, packed_count, scale_bytes in (
        (32, 16, [126]),
        (24, 12, [126]),
        (23, 12, [126]),
        (56, 28, [126, 128]),
    ):
        # Low code 0x2 decodes to 1.0. High code 0x3 decodes to 1.5.
        b_packed = torch.full((packed_count,), 0x32, dtype=torch.uint8, device="cuda")
        b_scales = torch.tensor(scale_bytes, dtype=torch.uint8, device="cuda")
        actual = dequantize_vector(b_packed, b_scales, weight_count)
        # Scale 126 halves the values. Scale 128 doubles the values in the tail.
        expected = ([0.5, 0.75] * 16 + [2.0, 3.0] * 12)[:weight_count]
        torch.testing.assert_close(
            actual.cpu(), torch.tensor(expected, dtype=torch.bfloat16), rtol=0, atol=0
        )

    return "32, 24, 23, and 56 weights decoded. Weight 32 of the last vector is 2.0."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
