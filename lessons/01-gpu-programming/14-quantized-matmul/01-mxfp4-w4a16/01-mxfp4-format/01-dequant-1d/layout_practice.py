"""Decode two MXFP4 weights per lane from one packed byte."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

BLOCK_THREADS = 32
WEIGHTS_PER_BYTE = 2
WEIGHTS_PER_SCALE = 32
PACKED_ELEMENTS_PER_SCALE = WEIGHTS_PER_SCALE // WEIGHTS_PER_BYTE
BLOCK_WEIGHTS = BLOCK_THREADS * WEIGHTS_PER_BYTE
BLOCK_SCALES = BLOCK_WEIGHTS // WEIGHTS_PER_SCALE


@flyc.kernel
def _dequantize_layout(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
):
    # View each input vector as a single row for the tiled copies.
    packed_width = fx.ceildiv(k, WEIGHTS_PER_BYTE).value
    scale_groups = fx.ceildiv(k, WEIGHTS_PER_SCALE).value
    b_packed_global_view = fx.make_view(
        fx.get_iter(b_packed), fx.make_layout((1, packed_width), (packed_width, 1))
    )
    b_scales_global_view = fx.make_view(
        fx.get_iter(b_scales), fx.make_layout((1, scale_groups), (scale_groups, 1))
    )
    out_global_view = fx.make_view(fx.get_iter(out), fx.make_layout((1, k), (k, 1)))

    block = fx.block_idx.x
    packed_tiles = fx.flat_divide(b_packed_global_view, (1, BLOCK_THREADS))
    scale_tiles = fx.flat_divide(b_scales_global_view, (1, BLOCK_SCALES))
    output_tiles = fx.flat_divide(out_global_view, (1, BLOCK_WEIGHTS))
    packed_block = fx.slice(packed_tiles, (None, None, 0, block))
    scale_block = fx.slice(scale_tiles, (None, None, 0, block))
    output_block = fx.slice(output_tiles, (None, None, 0, block))

    byte_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    load_value_layout = fx.make_layout((1, 1), (1, 1))

    # The packed copy covers 32 bytes, with one slot per lane.
    # TODO 1. Assign one packed byte to each lane.
    packed_thread_layout = None
    if packed_thread_layout is None:
        raise NotImplementedError("Fill in packed_thread_layout.")
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        packed_thread_layout, load_value_layout
    )
    packed_copy_plan = fx.make_tiled_copy(byte_atom, packed_copy_tv, packed_copy_tile)

    # The scale copy covers two scales, with one slot per group.
    scale_thread_layout = fx.make_layout((1, BLOCK_SCALES), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        scale_thread_layout, load_value_layout
    )
    scale_copy_plan = fx.make_tiled_copy(byte_atom, scale_copy_tv, scale_copy_tile)

    # Reuse the packed thread layout and give each lane two adjacent outputs.
    weight_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    output_value_layout = fx.make_layout((1, WEIGHTS_PER_BYTE), (1, 1))
    output_copy_tile, output_copy_tv = fx.make_layout_tv(
        packed_thread_layout, output_value_layout
    )
    output_copy_plan = fx.make_tiled_copy(weight_atom, output_copy_tv, output_copy_tile)

    lane = fx.thread_idx.x
    # TODO 2. Select the scale group that owns this lane's packed byte.
    scale_slot = None
    if scale_slot is None:
        raise NotImplementedError("Fill in scale_slot.")
    thread_packed_copy = packed_copy_plan.get_slice(lane)
    thread_scale_copy = scale_copy_plan.get_slice(scale_slot)

    thread_output_copy = output_copy_plan.get_slice(lane)
    packed_source = thread_packed_copy.partition_S(packed_block)
    scale_source = thread_scale_copy.partition_S(scale_block)
    output_destination = thread_output_copy.partition_D(output_block)

    # A valid low-nibble weight implies that both source bytes exist.
    first_weight = block * BLOCK_WEIGHTS + lane * WEIGHTS_PER_BYTE
    if first_weight < k:
        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        output_register = fx.make_fragment_like(output_destination)
        store_valid = fx.make_fragment_like(output_destination, dtype=fx.Boolean)
        fx.copy(byte_atom, packed_source, packed_register)
        fx.copy(byte_atom, scale_source, scale_register)

        packed_byte = fx.Uint8(packed_register[0]).to(fx.Int32)
        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
        scale_exponent = scale_byte - 127
        for nibble in fx.range_constexpr(WEIGHTS_PER_BYTE):
            code = (packed_byte >> (4 * nibble)) & 0xF
            exponent = (code >> 1) & 3
            half = (code & 1).to(fx.Float32) * 0.5
            normal = (1.0 + half) * fx.exp2(exponent.to(fx.Float32) - 1.0)
            magnitude = (exponent == 0).select(half, normal)
            value = ((code & 8) != 0).select(-magnitude, magnitude)
            scaled = fx.Float32(
                llvm.intr_ldexp(
                    fx.Float32.ir_type, value.ir_value(), scale_exponent.ir_value()
                )
            )
            scaled = (scale_byte == 255).select(fx.Float32(float("nan")), scaled)
            output_register[nibble] = scaled.to(fx.BFloat16)
            # For an odd K, only the low nibble of the last byte is valid.
            store_valid[nibble] = first_weight + nibble < k

        fx.copy(weight_atom, output_register, output_destination, pred=store_valid)


@flyc.jit
def _launch_dequantize_layout(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_layout(b_packed, b_scales, out, k).launch(
        grid=(fx.ceildiv(k, BLOCK_WEIGHTS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_layout(b_packed, b_scales, weight_count):
    """Decode a BF16 vector with one packed byte per lane."""
    k = weight_count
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
    if b_packed.shape != (math.ceil(k / 2),) or b_scales.shape != (math.ceil(k / 32),):
        raise ValueError("Packed weights and scales must match the logical shape")

    with torch.cuda.device(b_packed.device):
        out = torch.empty((k,), dtype=torch.bfloat16, device=b_packed.device)
        _launch_dequantize_layout(
            b_packed, b_scales, out, k, fx.Stream(torch.cuda.current_stream())
        )
    return out


def solve():
    """Check every output value, including the transition into a partial block."""
    for weight_count, packed_count, scale_bytes in (
        (32, 16, [126]),
        (24, 12, [126]),
        (23, 12, [126]),
        (56, 28, [126, 128]),
        (65, 33, [126, 128, 127]),
    ):
        # Low code 0x2 decodes to 1.0. High code 0x3 decodes to 1.5.
        b_packed = torch.full((packed_count,), 0x32, dtype=torch.uint8, device="cuda")
        b_scales = torch.tensor(scale_bytes, dtype=torch.uint8, device="cuda")
        actual = dequantize_layout(b_packed, b_scales, weight_count)
        # The three scale groups use factors of 0.5, 2.0, and 1.0.
        expected = ([0.5, 0.75] * 16 + [2.0, 3.0] * 16 + [1.0])[:weight_count]
        torch.testing.assert_close(
            actual.cpu(), torch.tensor(expected, dtype=torch.bfloat16), rtol=0, atol=0
        )

    return "Decoded 32, 24, 23, 56, and 65 weights. Weights 32 and 64 of the last vector are 2.0 and 1.0."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
