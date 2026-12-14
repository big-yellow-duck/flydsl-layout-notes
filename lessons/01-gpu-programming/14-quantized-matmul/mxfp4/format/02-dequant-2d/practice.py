"""Decode 2D MXFP4 weights packed along the input-feature dimension."""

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

    packed_count = weight_count // 2
    scale_count = weight_count // WEIGHTS_PER_SCALE
    output_shape = (weight_count,)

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


def dequantize_weights(b_packed, b_scales, k):
    """Decode an (N, K) matrix with independent MXFP4 blocks in each row."""
    if type(k) is not int or k <= 0 or k % WEIGHTS_PER_SCALE:
        raise ValueError("k must be a positive multiple of 32")
    if b_packed.ndim != 2 or b_packed.shape[0] == 0:
        raise ValueError("b_packed must be 2D with at least one output channel")

    n = b_packed.shape[0]
    # TODO 1. Derive the two input shapes for N output channels and K weights.
    packed_shape = None
    packed_shape = (n, k // 2)
    scale_shape = None
    scale_shape = (n, k // WEIGHTS_PER_SCALE)
    if packed_shape is None or scale_shape is None:
        raise NotImplementedError("Fill in packed_shape and scale_shape.")

    if b_packed.shape != packed_shape:
        raise ValueError(f"b_packed must have shape {packed_shape}")
    if b_scales.shape != scale_shape:
        raise ValueError(f"b_scales must have shape {scale_shape}")

    rows = []
    for channel in range(n):
        # TODO 2. Select the packed weights and scales for this output channel.
        packed_row = None
        packed_row = b_packed[channel]

        scale_row = None
        scale_row = b_scales[channel]
        if packed_row is None or scale_row is None:
            raise NotImplementedError("Fill in packed_row and scale_row.")
        rows.append(dequantize_vector(packed_row, scale_row, k))
    return torch.stack(rows)


def solve():
    """Check independent scales for two output channels with complete groups."""
    b_packed = torch.tensor(
        [[0x32] * 32, [0x54] * 32], dtype=torch.uint8, device="cuda"
    )
    b_scales = torch.tensor([[126, 128], [127, 125]], dtype=torch.uint8, device="cuda")
    actual = dequantize_weights(b_packed, b_scales, k=64)
    expected = torch.tensor(
        [[0.5, 0.75] * 16 + [2.0, 3.0] * 16, [2.0, 3.0] * 16 + [0.5, 0.75] * 16],
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    return "Decoded shape (2, 64). Column 32 is [2.0, 0.5]."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
