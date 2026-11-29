"""Decode MXFP4 from the logical coordinate each lane owns."""

import math
import runpy
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

_check_decode = runpy.run_path(str(Path(__file__).with_name("solution.py")))["solve"]

BLOCK_THREADS = 32


@flyc.kernel
def _dequantize_layout(
    b_packed: fx.Tensor, b_scales: fx.Tensor, out: fx.Tensor, k: fx.Constexpr
):
    coordinates = fx.make_view(fx.make_int_tuple((0,)), fx.make_identity_layout((k,)))
    coordinate_tiles = fx.flat_divide(coordinates, (BLOCK_THREADS,))
    block_coordinates = fx.slice(coordinate_tiles, (None, fx.block_idx.x))
    packed_bytes = fx.flat_divide(b_packed, (1,))
    scale_bytes = fx.flat_divide(b_scales, (1,))
    output_weights = fx.flat_divide(out, (1,))
    copy_int8 = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    copy_bf16 = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)

    if fx.block_idx.x * BLOCK_THREADS + fx.thread_idx.x < k:
        thread_coordinate = block_coordinates[fx.thread_idx.x]
        weight = fx.get_scalar(thread_coordinate)
        # TODO 1. Select the packed byte coordinate and nibble shift.
        packed_coordinate = None
        packed_coordinate = fx.make_coord(weight // 2)
        shift = None
        shift = 4 * (weight % 2)
        if packed_coordinate is None or shift is None:
            raise NotImplementedError("Fill in packed_coordinate and shift.")

        if weight < 4:
            fx.printf(
                "weight={} packed_byte={} shift={}",
                weight,
                fx.get_scalar(packed_coordinate),
                shift,
            )

        # TODO 2. Select the scale coordinate for this logical weight.
        scale_coordinate = None
        scale_coordinate = fx.make_coord(weight // 32)
        if scale_coordinate is None:
            raise NotImplementedError("Fill in scale_coordinate.")

        # Select one source byte from each input and one output slot for the lane.
        packed_source = fx.slice(packed_bytes, (None, fx.get_scalar(packed_coordinate)))
        scale_source = fx.slice(scale_bytes, (None, fx.get_scalar(scale_coordinate)))
        destination = fx.slice(output_weights, (None, weight))

        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        output_register = fx.make_fragment_like(destination)
        fx.copy(copy_int8, packed_source, packed_register)
        fx.copy(copy_int8, scale_source, scale_register)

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
        fx.copy(copy_bf16, output_register, destination)


@flyc.jit
def _launch_dequantize_layout(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_layout(b_packed, b_scales, out, k).launch(
        grid=(fx.ceildiv(k, BLOCK_THREADS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_layout(b_packed, b_scales, weight_count):
    """Decode weights using an identity coordinate view for lane ownership."""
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
    return _check_decode(dequantize_layout)


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
