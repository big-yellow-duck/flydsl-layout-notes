"""Trace MXFP4 packed byte offsets, bit shifts, and scale byte offsets."""

from operator import floordiv

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

BLOCK_THREADS = 32


@flyc.kernel
def _map_weights(out: fx.Tensor, k: fx.Constexpr):
    coordinates = fx.make_view(
        fx.make_int_tuple((0,)), fx.make_identity_layout((k,))
    )
    coordinate_tiles = fx.flat_divide(coordinates, (BLOCK_THREADS,))
    block_coordinates = fx.slice(coordinate_tiles, (None, fx.block_idx.x))
    packed_layout = fx.make_layout((fx.ceildiv(k, 2).value,), (1,))
    scale_layout = fx.make_layout((fx.ceildiv(k, 32).value,), (1,))

    if fx.block_idx.x * BLOCK_THREADS + fx.thread_idx.x < k:
        coordinate = block_coordinates[fx.thread_idx.x]
        weight = fx.get_scalar(coordinate)
        # TODO 1. Select the packed byte coordinate and nibble shift.
        packed_coordinate = None
        shift = None
        if packed_coordinate is None or shift is None:
            raise NotImplementedError("Fill in packed_coordinate and shift.")

        # TODO 2. Select the scale coordinate for this logical weight.
        scale_coordinate = None
        if scale_coordinate is None:
            raise NotImplementedError("Fill in scale_coordinate.")

        out[weight, 0] = fx.Int64(fx.get_scalar(fx.crd2idx(packed_coordinate, packed_layout)))
        out[weight, 1] = fx.Int64(shift)
        out[weight, 2] = fx.Int64(fx.get_scalar(fx.crd2idx(scale_coordinate, scale_layout)))


@flyc.jit
def _launch_map_weights(out: fx.Tensor, k: fx.Constexpr, stream: fx.Stream):
    _map_weights(out, k).launch(
        grid=(fx.ceildiv(k, BLOCK_THREADS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def map_weights(k):
    """Return (packed byte offset, nibble shift, scale byte offset) per weight."""
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    out = torch.empty((k, 3), dtype=torch.int64, device="cuda")
    _launch_map_weights(out, k, fx.Stream(torch.cuda.current_stream()))
    return out


def solve():
    for k in (23, 24, 32, 56):
        actual = map_weights(k).cpu().tolist()
        expected = [[floordiv(i, 2), 4 * (i % 2), floordiv(i, 32)] for i in range(k)]
        assert actual == expected
    return f"Weight 32 of the 56-weight vector maps to {actual[32]}."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
