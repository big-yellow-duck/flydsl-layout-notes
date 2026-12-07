"""Check the packed byte count, scale count, and output shape of 1D MXFP4."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

BLOCK_THREADS = 64
WEIGHTS_PER_SCALE = 32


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

        b_scale_byte = fx.Uint8(b_scales[weight // WEIGHTS_PER_SCALE]).to(fx.Int32)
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
    assert weight_count > 0 and weight_count % WEIGHTS_PER_SCALE == 0, (
        "MXFP4 requires complete K32 groups"
    )
    _dequantize_vector(b_packed, b_scales, out, weight_count).launch(
        grid=(fx.ceildiv(weight_count, BLOCK_THREADS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_vector(b_packed, b_scales, weight_count):
    """Decode a packed vector using its logical length and one scale per 32 weights."""
    if (
        type(weight_count) is not int
        or weight_count <= 0
        or weight_count % WEIGHTS_PER_SCALE
    ):
        raise ValueError("weight_count must be a positive multiple of 32")

    # TODO 1. Count the bytes needed for weight_count FP4 codes.
    packed_count = None
    packed_count = weight_count // 2
    if packed_count is None:
        raise NotImplementedError("Fill in packed_count.")

    # TODO 2. Count one scale for each complete group of 32 weights.
    scale_count = None
    scale_count = weight_count // WEIGHTS_PER_SCALE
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
    """Check complete groups on both sides of a GPU tile boundary."""
    for scale_bytes in ([126], [126, 128], [126, 128, 127]):
        weight_count = len(scale_bytes) * WEIGHTS_PER_SCALE
        b_packed = torch.full(
            (weight_count // 2,), 0x32, dtype=torch.uint8, device="cuda"
        )
        b_scales = torch.tensor(scale_bytes, dtype=torch.uint8, device="cuda")
        actual = dequantize_vector(b_packed, b_scales, weight_count)
        expected = [
            value * 2.0 ** (scale - 127)
            for scale in scale_bytes
            for value in [1.0, 1.5] * 16
        ]
        torch.testing.assert_close(
            actual.cpu(), torch.tensor(expected, dtype=torch.bfloat16), rtol=0, atol=0
        )

    return "Decoded 32, 64, and 96 weights. Weight 64 of the last vector is 1.0."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
