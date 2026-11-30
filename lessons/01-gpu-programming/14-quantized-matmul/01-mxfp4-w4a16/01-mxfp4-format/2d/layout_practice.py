"""Decode MXFP4 from the logical coordinate each lane owns."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

BLOCK_THREADS = 32


@flyc.kernel
def _dequantize_layout(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    # One block owns 32 weights from one output channel. The tile modes
    # are (nibble within byte, byte within block).
    b_packed_global_view = fx.make_view(fx.get_iter(b_packed), fx.make_layout((k,n), (k,1)))
    b_scales_global_view = fx.make_view(fx.get_iter(b_scales), fx.make_layout())
    block = fx.block_idx.x
    channel = fx.block_idx.y
    lane = fx.thread_idx.x
    tile_shape = (2, BLOCK_THREADS // 2)

    packed_tiles = fx.flat_divide(b_packed, (1, BLOCK_THREADS // 2))
    scale_tiles = fx.flat_divide(b_scales, (1, 1))
    output_tiles = fx.flat_divide(out, (1, BLOCK_THREADS))
    packed_block = fx.slice(packed_tiles, (0, None, channel, block))
    scale_block = fx.slice(scale_tiles, (0, None, channel, block))
    output_block = fx.slice(output_tiles, (0, None, channel, block))

    # TODO 1. Map the two nibbles to each byte and the whole block to one scale.
    packed_layout = None
    scale_layout = None
    if packed_layout is None or scale_layout is None:
        raise NotImplementedError("Fill in packed_layout and scale_layout.")
    output_layout = fx.make_layout(tile_shape, (1, 2))
    packed_tile = fx.make_view(fx.get_iter(packed_block), packed_layout)
    scale_tile = fx.make_view(fx.get_iter(scale_block), scale_layout)
    output_tile = fx.make_view(fx.get_iter(output_block), output_layout)

    # Give each lane one logical weight in all three views.
    thread_layout = fx.make_layout(tile_shape, (1, 2))
    value_layout = fx.make_layout((1, 1), (1, 1))
    copy_tile, thread_value_layout = fx.make_layout_tv(thread_layout, value_layout)
    byte_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    weight_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    load_plan = fx.make_tiled_copy(byte_atom, thread_value_layout, copy_tile)
    store_plan = fx.make_tiled_copy(weight_atom, thread_value_layout, copy_tile)

    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((n, k))
    )
    coordinate_tiles = fx.flat_divide(coordinates, (1, BLOCK_THREADS))
    block_coordinates = fx.slice(coordinate_tiles, (0, None, channel, block))

    if block * BLOCK_THREADS + lane < k:
        coordinate = block_coordinates[lane]
        weight = fx.get_scalar(coordinate[1])  # noqa: F841 -- used in TODO 2
        # TODO 2. Select the low or high nibble for this logical weight.
        shift = None
        if shift is None:
            raise NotImplementedError("Fill in shift.")

        thread_load = load_plan.get_slice(lane)
        thread_store = store_plan.get_slice(lane)
        packed_source = thread_load.partition_S(packed_tile)
        scale_source = thread_load.partition_S(scale_tile)
        destination = thread_store.partition_D(output_tile)

        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        output_register = fx.make_fragment_like(destination)
        fx.copy(byte_atom, packed_source, packed_register)
        fx.copy(byte_atom, scale_source, scale_register)

        packed_byte = fx.Uint8(packed_register[0]).to(fx.Int32)
        code = (packed_byte >> shift) & 0xF
        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)

        exponent = (code >> 1) & 3
        half = (code & 1).to(fx.Float32) * 0.5
        normal = (1.0 + half) * fx.exp2(exponent.to(fx.Float32) - 1.0)
        magnitude = (exponent == 0).select(half, normal)
        value = ((code & 8) != 0).select(-magnitude, magnitude)
        scaled = fx.Float32(
            llvm.intr_ldexp(
                fx.Float32.ir_type, value.ir_value(), (scale_byte - 127).ir_value()
            )
        )
        scaled = (scale_byte == 255).select(fx.Float32(float("nan")), scaled)
        output_register[0] = scaled.to(fx.BFloat16)
        fx.copy(weight_atom, output_register, destination)


@flyc.jit
def _launch_dequantize_layout(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    # launch a 1d grid then arange using layouts
    _dequantize_layout(b_packed, b_scales, out, n, k).launch(
        grid=(fx.ceildiv(n * k, BLOCK_THREADS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_layout(b_packed, b_scales, k):
    """Decode weights using an identity coordinate view for lane ownership."""
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    for tensor in (b_packed, b_scales):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
            raise TypeError("Packed weights and scales must be uint8 tensors")
        if not tensor.is_cuda or not tensor.is_contiguous() or tensor.is_neg():
            raise ValueError("Packed weights and scales must be contiguous GPU tensors")
    if b_packed.device != b_scales.device:
        raise ValueError("Packed weights and scales must be on the same GPU")
    if b_packed.ndim != 2 or b_packed.shape[0] == 0:
        raise ValueError("b_packed must be 2D with at least one output channel")
    n = b_packed.shape[0]
    if b_packed.shape != (n, math.ceil(k / 2)) or b_scales.shape != (
        n,
        math.ceil(k / 32),
    ):
        raise ValueError("Packed weights and scales must match the logical shape")

    with torch.cuda.device(b_packed.device):
        out = torch.empty((n, k), dtype=torch.bfloat16, device=b_packed.device)
        _launch_dequantize_layout(
            b_packed, b_scales, out, n, k, fx.Stream(torch.cuda.current_stream())
        )
    return out


def solve():
    """Check two output channels with distinct codes and scales at the K tail."""
    b_packed = torch.tensor(
        [[0x32] * 17, [0x54] * 17], dtype=torch.uint8, device="cuda"
    )
    b_scales = torch.tensor(
        [[126, 128], [127, 125]], dtype=torch.uint8, device="cuda"
    )
    actual = dequantize_layout(b_packed, b_scales, k=33)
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
