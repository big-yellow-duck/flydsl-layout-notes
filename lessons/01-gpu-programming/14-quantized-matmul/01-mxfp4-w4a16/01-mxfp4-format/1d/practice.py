"""Check the packed byte count, scale count, and output shape of 1D MXFP4."""

import runpy
from pathlib import Path

import torch

from lesson_arithmetic import ceildiv

_decode_matrix = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "02-scalar-dequant/solution.py")
)["dequantize_mxfp4"]


def dequantize_vector(b_packed, b_scales, weight_count):
    """Decode a packed vector using its logical length and one scale per 32 weights."""
    if type(weight_count) is not int or weight_count <= 0:
        raise ValueError("weight_count must be a positive integer")

    # TODO 1. Count the bytes needed for weight_count FP4 codes.
    packed_count = None
    packed_count = ceildiv(weight_count, 2)
    if packed_count is None:
        raise NotImplementedError("Fill in packed_count.")

    # TODO 2. Count the scales, including a scale for any partial block.
    scale_count = None
    scale_count = ceildiv(weight_count, 32)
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

    # A single B column groups every 32 consecutive vector positions.
    b = _decode_matrix(b_packed, b_scales[:, None], weight_count)
    return b.view(output_shape)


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
