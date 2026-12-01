"""Decode flat (K, N) MXFP4 for the native BF16 benchmark controls."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import Vector as Vec

MX_BLOCK_K = 32
WEIGHTS_PER_BYTE = 2
BLOCK_THREADS = 32
BLOCK_WEIGHTS = BLOCK_THREADS * WEIGHTS_PER_BYTE
CONTROL_BLOCK_THREADS = 256


@flyc.kernel
def _dequantize_mxfp4(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    b: fx.Tensor,
    k: fx.Constexpr,
    n: fx.Constexpr,
):
    # Packed bytes and output slots follow the flattened (K, N) matrix.
    weight_count = k * n
    packed_width = fx.ceildiv(weight_count, WEIGHTS_PER_BYTE).value
    packed_view = fx.make_view(
        fx.get_iter(b_packed), fx.make_layout((1, packed_width), (packed_width, 1))
    )
    output_view = fx.make_view(
        fx.get_iter(b), fx.make_layout((1, weight_count), (weight_count, 1))
    )
    dense_layout = fx.make_layout((k, n), (n, 1))

    block = fx.block_idx.x
    packed_tiles = fx.flat_divide(packed_view, (1, BLOCK_THREADS))
    output_tiles = fx.flat_divide(output_view, (1, BLOCK_WEIGHTS))
    packed_block = fx.slice(packed_tiles, (None, None, 0, block))
    output_block = fx.slice(output_tiles, (None, None, 0, block))
    scale_tiles = fx.flat_divide(b_scales, (1, 1))

    byte_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    weight_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    packed_value_layout = fx.make_layout((1, 1), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        thread_layout, packed_value_layout
    )
    packed_copy_plan = fx.make_tiled_copy(byte_atom, packed_copy_tv, packed_copy_tile)
    output_value_layout = fx.make_layout((1, WEIGHTS_PER_BYTE), (1, 1))
    output_copy_tile, output_copy_tv = fx.make_layout_tv(
        thread_layout, output_value_layout
    )
    output_copy_plan = fx.make_tiled_copy(weight_atom, output_copy_tv, output_copy_tile)

    lane = fx.thread_idx.x
    thread_packed_copy = packed_copy_plan.get_slice(lane)
    thread_output_copy = output_copy_plan.get_slice(lane)
    packed_source = thread_packed_copy.partition_S(packed_block)
    output_destination = thread_output_copy.partition_D(output_block)

    first_weight = block * BLOCK_WEIGHTS + lane * WEIGHTS_PER_BYTE
    if first_weight < weight_count:
        packed_register = fx.make_fragment_like(packed_source)
        output_register = fx.make_fragment_like(output_destination)
        store_valid = fx.make_fragment_like(output_destination, dtype=fx.Boolean)
        fx.copy(byte_atom, packed_source, packed_register)
        packed_byte = fx.Uint8(packed_register[0]).to(fx.Int32)

        for nibble_index in fx.range_constexpr(WEIGHTS_PER_BYTE):
            flat_weight = first_weight + nibble_index
            valid = flat_weight < weight_count
            store_valid[nibble_index] = valid
            if valid:
                # Each nibble has its own (row, column) and therefore its own scale lookup.
                coordinate = fx.idx2crd(flat_weight, dense_layout)
                row = fx.get_scalar(coordinate[0])
                column = fx.get_scalar(coordinate[1])
                b_scale_row = row // MX_BLOCK_K
                scale_source = fx.slice(scale_tiles, (None, None, b_scale_row, column))
                scale_register = fx.make_fragment_like(scale_source)
                fx.copy(byte_atom, scale_source, scale_register)

                nibble = (packed_byte >> (4 * nibble_index)) & 0xF
                exponent = (nibble >> 1) & 3
                half = (nibble & 1).to(fx.Float32) * 0.5
                normal = (1.0 + half) * fx.exp2(exponent.to(fx.Float32) - 1.0)
                magnitude = (exponent == 0).select(half, normal)
                value = ((nibble & 8) != 0).select(-magnitude, magnitude)

                b_scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
                power = b_scale_byte - 127
                scaled = fx.Float32(
                    llvm.intr_ldexp(
                        fx.Float32.ir_type, value.ir_value(), power.ir_value()
                    )
                )
                scaled = (b_scale_byte == 255).select(fx.Float32(float("nan")), scaled)
                output_register[nibble_index] = scaled.to(fx.BFloat16)
            else:
                output_register[nibble_index] = fx.BFloat16(0.0)

        fx.copy(weight_atom, output_register, output_destination, pred=store_valid)


@flyc.jit
def _launch_dequantize_mxfp4(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    b: fx.Tensor,
    k: fx.Constexpr,
    n: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_mxfp4(b_packed, b_scales, b, k, n).launch(
        grid=(fx.ceildiv(k * n, BLOCK_WEIGHTS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_mxfp4(packed_weights, scales, k, *, out=None):
    """Expand flat uint8 nibbles and (ceil(K/32), N) scales into BF16 B."""
    b_packed = packed_weights
    b_scales = scales
    b = out
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    for name, tensor, ndim, dtype in (
        ("packed_weights", b_packed, 1, torch.uint8),
        ("scales", b_scales, 2, torch.uint8),
        ("out", b, 2, torch.bfloat16),
    ):
        if name == "out" and tensor is None:
            continue
        if (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.dtype != dtype
        ):
            raise TypeError(f"{name} must be a {dtype} tensor")
        if (
            not tensor.is_cuda
            or tensor.ndim != ndim
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous {ndim}-D ROCm GPU tensor")
        if tensor.device != b_packed.device:
            raise ValueError(f"{name} must be on the packed_weights device")
    n = b_scales.shape[1]
    if n <= 0 or b_scales.shape[0] != math.ceil(k / MX_BLOCK_K):
        raise ValueError("scales must have shape (ceil(K/32), N) with positive N")
    if b_packed.numel() != math.ceil(k * n / 2):
        raise ValueError("packed_weights must contain ceil(K*N/2) bytes")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")

    supplied_out = b is not None
    if supplied_out:
        if b.shape != (k, n):
            raise ValueError("out must have shape (K, N)")
        if torch.is_grad_enabled() and b.requires_grad:
            raise RuntimeError("dequantize_mxfp4 does not support autograd")
        start = b.data_ptr()
        stop = start + b.numel() * b.element_size()
        for source in (b_packed, b_scales):
            if start < source.data_ptr() + source.numel() and source.data_ptr() < stop:
                raise ValueError("out must not overlap packed weights or scales")

    with torch.cuda.device(b_packed.device):
        if b is None:
            b = torch.empty((k, n), dtype=torch.bfloat16, device=b_packed.device)
        _launch_dequantize_mxfp4(
            b_packed,
            b_scales,
            b,
            k,
            n,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(b)
    return b


@flyc.kernel
def _dequantize_register_control(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    b: fx.Tensor,
    K: fx.Constexpr,
    N: fx.Constexpr,
):
    b_packed_count = K * N // 2
    # PR #1374 expands four packed bytes with perm_b32 lookups. This path
    # converts those eight E2M1 values directly to scaled BF16 bit patterns.
    b_packed_words = fx.make_view(
        fx.recast_iter(fx.Uint32, fx.get_iter(b_packed)),
        fx.make_layout(b_packed_count // 4, 1),
    )
    b_packed_words = fx.rocdl.make_buffer_tensor(
        b_packed_words, num_records_bytes=b_packed_count
    )
    b_scale_words = fx.make_view(
        fx.recast_iter(fx.Uint64, fx.get_iter(b_scales)),
        fx.make_layout((K // 32) * (N // 8), 1),
    )
    b_scale_words = fx.rocdl.make_buffer_tensor(
        b_scale_words, num_records_bytes=(K // 32) * N
    )
    word_id = fx.block_idx.x * CONTROL_BLOCK_THREADS + fx.thread_idx.x
    b_packed_word = fx.Uint32(fx.get_scalar(b_packed_words[word_id]))
    even_nibbles = b_packed_word & 0x0F0F0F0F
    odd_nibbles = b_packed_word.shrui(fx.Uint32(4)) & 0x0F0F0F0F
    table_low = fx.Uint32(0x3E3C3800)
    table_high = fx.Uint32(0x46444240)
    even_values = fx.Uint32(
        fx.rocdl.perm_b32(table_high, table_low, even_nibbles & 0x07070707)
    ) | ((even_nibbles & 0x08080808) << 4)
    odd_values = fx.Uint32(
        fx.rocdl.perm_b32(table_high, table_low, odd_nibbles & 0x07070707)
    ) | ((odd_nibbles & 0x08080808) << 4)
    value_words = Vec.from_elements(
        [
            fx.Uint32(
                fx.rocdl.perm_b32(odd_values, even_values, fx.Uint32(0x05010400))
            ),
            fx.Uint32(
                fx.rocdl.perm_b32(odd_values, even_values, fx.Uint32(0x07030602))
            ),
        ],
        fx.Uint32,
    )
    e5m2_codes = fx.make_rmem_tensor(8, fx.Uint8)
    e5m2_codes.store(value_words.bitcast(fx.Uint8))

    first_index = word_id * 8
    row = first_index // N
    col = first_index % N
    b_scale_id = (row // 32) * (N // 8) + col // 8
    b_scale_word = fx.Uint64(fx.get_scalar(b_scale_words[b_scale_id]))
    output = fx.make_rmem_tensor(8, fx.BFloat16)
    for value_id in fx.range_constexpr(8):
        code = fx.Uint32(e5m2_codes[value_id])
        b_scale_byte = ((b_scale_word >> fx.Uint64(value_id * 8)) & fx.Uint64(255)).to(
            fx.Int32
        )
        exponent = ((code >> 2) & 31).to(fx.Int32) + b_scale_byte - 15
        is_zero = (code & 127) == 0
        is_subnormal = exponent <= 0
        is_overflow = exponent >= 255
        sign = ((code >> 7) & 1) << 15
        significand = 128 + ((code & 3) << 5)
        subnormal_shift = is_subnormal.select(1 - exponent, 1).to(fx.Uint32)
        subnormal_fraction = significand >> subnormal_shift
        normal_fraction = (code & 3) << 5
        fraction = is_subnormal.select(subnormal_fraction, normal_fraction)
        fraction = is_overflow.select(0, fraction)
        fraction = is_zero.select(0, fraction)
        exponent_bits = is_subnormal.select(0, exponent).to(fx.Uint32)
        exponent_bits = is_overflow.select(255, exponent_bits)
        exponent_bits = is_zero.select(0, exponent_bits)
        bf16_bits = (sign | (exponent_bits << 7) | fraction).to(fx.Uint16)
        output[value_id] = bf16_bits.bitcast(fx.BFloat16)
    output_view = fx.make_view(fx.get_iter(b) + first_index, fx.make_layout(8, 1))
    fx.copy(
        fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16),
        output,
        output_view,
    )


@flyc.jit
def _launch_dequantize_register_control(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    b: fx.Tensor,
    K: fx.Constexpr,
    N: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_register_control(b_packed, b_scales, b, K, N).launch(
        grid=(K * N // 8 // CONTROL_BLOCK_THREADS, 1, 1),
        block=(CONTROL_BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def _decode_e2m1(code):
    sign = (code & 8) != 0
    exponent = (code >> 1) & 3
    mantissa = code & 1
    subnormal = mantissa.to(fx.Float32) * 0.5
    normal = (1.0 + mantissa.to(fx.Float32) * 0.5) * fx.exp2(
        exponent.to(fx.Float32) - 1.0
    )
    magnitude = (exponent == 0).select(subnormal, normal)
    return sign.select(-magnitude, magnitude)


@flyc.kernel
def _dequantize_scalar_control(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    b: fx.Tensor,
    K: fx.Constexpr,
    N: fx.Constexpr,
):
    element_count = K * N
    b_packed_count = element_count // 2
    dense_view = fx.make_view(fx.get_iter(b), fx.make_layout(element_count, 1))
    b_packed_view = fx.make_view(
        fx.recast_iter(fx.Uint8, fx.get_iter(b_packed)),
        fx.make_layout(b_packed_count, 1),
    )
    b_scale_view = fx.make_view(
        fx.recast_iter(fx.Uint8, fx.get_iter(b_scales)),
        fx.make_layout((K // 32) * N, 1),
    )
    pair_coordinates = fx.make_view(
        fx.make_int_tuple(0), fx.make_layout(b_packed_count, 1)
    )
    pair_tiles = fx.logical_divide(
        pair_coordinates, fx.make_layout(CONTROL_BLOCK_THREADS, 1)
    )
    block_pairs = fx.slice(pair_tiles, (None, fx.block_idx.x))
    pair_id = fx.get_scalar(block_pairs[fx.thread_idx.x])
    b_packed_byte = fx.get_scalar(b_packed_view[pair_id]).to(fx.Int32)

    low_code = b_packed_byte & 15
    high_code = b_packed_byte >> 4
    low_index = pair_id * 2
    high_index = low_index + 1

    low_row = low_index // N
    low_col = low_index % N
    high_row = high_index // N
    high_col = high_index % N
    low_scale_id = (low_row // 32) * N + low_col
    high_scale_id = (high_row // 32) * N + high_col
    low_scale_byte = fx.get_scalar(b_scale_view[low_scale_id]).to(fx.Int32)
    high_scale_byte = fx.get_scalar(b_scale_view[high_scale_id]).to(fx.Int32)

    # Decode the two nibbles and apply each value's shared K-block scale.
    low_decoded = _decode_e2m1(low_code)
    high_decoded = _decode_e2m1(high_code)
    low_value = low_decoded * fx.exp2(low_scale_byte.to(fx.Float32) - 127.0)
    high_value = high_decoded * fx.exp2(high_scale_byte.to(fx.Float32) - 127.0)
    dense_view[low_index] = low_value.to(fx.BFloat16)
    dense_view[high_index] = high_value.to(fx.BFloat16)


@flyc.jit
def _launch_dequantize_scalar_control(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    b: fx.Tensor,
    K: fx.Constexpr,
    N: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_scalar_control(b_packed, b_scales, b, K, N).launch(
        grid=(K * N // 2 // CONTROL_BLOCK_THREADS, 1, 1),
        block=(CONTROL_BLOCK_THREADS, 1, 1),
        stream=stream,
    )
