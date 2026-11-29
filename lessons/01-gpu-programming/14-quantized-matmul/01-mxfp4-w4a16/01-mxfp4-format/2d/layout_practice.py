"""Trace MXFP4 packed byte offsets, bit shifts, and scale byte offsets."""

from operator import floordiv

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

BLOCK_THREADS = 32


@flyc.kernel
def _map_weights(out: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr):
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((n, k))
    )
    coordinate_tiles = fx.flat_divide(coordinates, (1, BLOCK_THREADS))
    block_coordinates = fx.slice(
        coordinate_tiles, (0, None, fx.block_idx.y, fx.block_idx.x)
    )
    packed_layout = fx.make_layout(
        (n, fx.ceildiv(k, 2).value), (fx.ceildiv(k, 2).value, 1)
    )
    scale_layout = fx.make_layout(
        (n, fx.ceildiv(k, 32).value), (fx.ceildiv(k, 32).value, 1)
    )

    if fx.block_idx.x * BLOCK_THREADS + fx.thread_idx.x < k:
        coordinate = block_coordinates[fx.thread_idx.x]
        channel = fx.get_scalar(coordinate[0])
        weight = fx.get_scalar(coordinate[1])
        # TODO 1. Select the packed byte coordinate and nibble shift.
        packed_coordinate = None
        shift = None
        if packed_coordinate is None or shift is None:
            raise NotImplementedError("Fill in packed_coordinate and shift.")

        # TODO 2. Select the scale coordinate for this logical weight.
        scale_coordinate = None
        if scale_coordinate is None:
            raise NotImplementedError("Fill in scale_coordinate.")

        out[channel, weight, 0] = fx.Int64(fx.get_scalar(fx.crd2idx(packed_coordinate, packed_layout)))
        out[channel, weight, 1] = fx.Int64(shift)
        out[channel, weight, 2] = fx.Int64(fx.get_scalar(fx.crd2idx(scale_coordinate, scale_layout)))


@flyc.jit
def _launch_map_weights(out: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr, stream: fx.Stream):
    _map_weights(out, n, k).launch(
        grid=(fx.ceildiv(k, BLOCK_THREADS), n, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def map_weights(n, k):
    """Return (packed byte offset, nibble shift, scale byte offset) per weight."""
    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer")
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    out = torch.empty((n, k, 3), dtype=torch.int64, device="cuda")
    _launch_map_weights(out, n, k, fx.Stream(torch.cuda.current_stream()))
    return out


def solve():
    actual = map_weights(2, 33).cpu().tolist()
    expected = [
        [
            [n * 17 + floordiv(k, 2), 4 * (k % 2), n * 2 + floordiv(k, 32)]
            for k in range(33)
        ]
        for n in range(2)
    ]
    assert actual == expected
    return f"(channel=1, k=32) maps to {actual[1][32]}."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
