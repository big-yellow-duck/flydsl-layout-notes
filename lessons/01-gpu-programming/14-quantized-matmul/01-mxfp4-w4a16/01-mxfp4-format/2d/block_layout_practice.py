"""Map each packed byte to its shared MXFP4 scale with a zero-stride layout."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from lesson_arithmetic import ceildiv

BYTES_PER_BLOCK = 16
WEIGHTS_PER_BLOCK = 32


@flyc.kernel
def _map_blocks(out: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr):
    packed_width = fx.ceildiv(k, 2).value
    groups = fx.ceildiv(k, WEIGHTS_PER_BLOCK).value

    # Both layouts accept (channel, (byte within block, block)).
    block_shape = (n, (BYTES_PER_BLOCK, groups))
    packed_layout = fx.make_layout(block_shape, (packed_width, (1, BYTES_PER_BLOCK)))
    # TODO. Set the scale layout so every byte in a block uses the same scale.
    scale_layout = None
    if scale_layout is None:
        raise NotImplementedError("Fill in scale_layout.")

    channel = fx.block_idx.y
    block = fx.block_idx.x
    local_byte = fx.thread_idx.x
    byte_in_row = block * BYTES_PER_BLOCK + local_byte
    if byte_in_row < packed_width:
        coordinate = fx.make_coord(channel, (local_byte, block))
        out[channel, byte_in_row, 0] = fx.Int64(fx.get_scalar(
            fx.crd2idx(coordinate, packed_layout)
        ))
        out[channel, byte_in_row, 1] = fx.Int64(fx.get_scalar(
            fx.crd2idx(coordinate, scale_layout)
        ))


@flyc.jit
def _launch_map_blocks(
    out: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr, stream: fx.Stream
):
    _map_blocks(out, n, k).launch(
        grid=(fx.ceildiv(k, WEIGHTS_PER_BLOCK), n, 1),
        block=(BYTES_PER_BLOCK, 1, 1),
        stream=stream,
    )


def map_blocks(n, k):
    """Return (packed byte offset, scale byte offset) for each valid packed byte."""
    if type(n) is not int or type(k) is not int or min(n, k) <= 0:
        raise ValueError("n and k must be positive integers")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    out = torch.empty((n, ceildiv(k, 2), 2), dtype=torch.int64, device="cuda")
    _launch_map_blocks(out, n, k, fx.Stream(torch.cuda.current_stream()))
    return out


def solve():
    vector = map_blocks(1, 56).cpu().tolist()
    assert vector == [
        [[byte, 0] for byte in range(16)] + [[byte, 1] for byte in range(16, 28)]
    ]

    matrix = map_blocks(2, 33).cpu().tolist()
    assert matrix == [
        [[byte, 0] for byte in range(16)] + [[16, 1]],
        [[byte, 2] for byte in range(17, 33)] + [[33, 3]],
    ]
    return f"Channel 1's final packed byte maps to {matrix[1][-1]}."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
