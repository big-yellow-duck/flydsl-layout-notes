"""Decode 2D MXFP4 weights packed along the input-feature dimension."""

import math
import runpy
from pathlib import Path

import torch

_decode_vector = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "1d/solution.py")
)["dequantize_vector"]


def dequantize_weights(b_packed, b_scales, k):
    """Decode an (N, K) matrix with independent MXFP4 blocks in each row."""
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    if b_packed.ndim != 2 or b_packed.shape[0] == 0:
        raise ValueError("b_packed must be 2D with at least one output channel")

    n = b_packed.shape[0]
    # TODO 1. Derive the two input shapes for N output channels and K weights.
    packed_shape = None
    packed_shape = (n, math.ceil(k / 2))
    scale_shape = None
    scale_shape = (n, math.ceil(k / 32))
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
        rows.append(_decode_vector(packed_row, scale_row, k))
    return torch.stack(rows)


def solve():
    """Check two output channels with distinct codes and scales at the K tail."""
    b_packed = torch.tensor(
        [[0x32] * 17, [0x54] * 17], dtype=torch.uint8, device="cuda"
    )
    b_scales = torch.tensor([[126, 128], [127, 125]], dtype=torch.uint8, device="cuda")
    actual = dequantize_weights(b_packed, b_scales, k=33)
    expected = torch.tensor(
        [[0.5, 0.75] * 16 + [2.0], [2.0, 3.0] * 16 + [0.5]],
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    return "Decoded shape (2, 33). The final column is [2.0, 0.5]."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
