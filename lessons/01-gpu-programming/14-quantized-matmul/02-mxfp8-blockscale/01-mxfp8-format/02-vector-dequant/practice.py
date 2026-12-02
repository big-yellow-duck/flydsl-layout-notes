"""Decode row-major MXFP8 with vector copies and register scale reuse."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

MX_BLOCK_K = 32


def _copy_chunk(atoms, source, destination, count):
    # Use one vector for a full chunk and smaller atoms for the suffix.
    offset = 0
    for width, atom in zip((8, 4, 2, 1), atoms):
        if count & width:
            layout = fx.make_layout(width, 1)
            source_piece = fx.make_view(fx.get_iter(source) + offset, layout)
            destination_piece = fx.make_view(fx.get_iter(destination) + offset, layout)
            fx.copy(atom, source_piece, destination_piece)
            offset += width


def _decode_scaled_e4m3(code, scale_byte):
    # Keep the raw E4M3 exponent in FP16. This makes the value 2^-8 of
    # its actual magnitude, including subnormals, before applying E8M0.
    magnitude = (code & 127).to(fx.Int32)
    sign = (code & 128).to(fx.Int32) << 8  # noqa: F841
    # TODO 1. Fill in half_bits. See the lesson README.
    half_bits = None
    if half_bits is None:
        raise NotImplementedError("Fill in half_bits.")
    value = half_bits.to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32)
    # TODO 2. Fill in power. See the lesson README.
    power = None
    if power is None:
        raise NotImplementedError("Fill in power.")
    scaled = fx.Float32(
        llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
    )
    is_nan = (magnitude == 127) | (scale_byte == 255)
    return is_nan.select(fx.Float32(float("nan")), scaled).to(fx.BFloat16)


@flyc.kernel
def _dequantize_mxfp8(
    values: fx.Tensor,
    scales: fx.Tensor,
    out: fx.Tensor,
    rows: fx.Constexpr,
    columns: fx.Constexpr,
    SCALE_AXIS: fx.Constexpr,
    ROWS_PER_LANE: fx.Constexpr,
    WIDTH: fx.Constexpr,
    THREADS: fx.Constexpr,
):
    SCALE_COLUMNS = (
        fx.ceildiv(columns, MX_BLOCK_K).value if SCALE_AXIS == 1 else columns
    )
    SCALE_ROWS = rows if SCALE_AXIS == 1 else fx.ceildiv(rows, MX_BLOCK_K).value
    values_global_view = fx.rocdl.make_buffer_tensor(
        values, num_records_bytes=rows * columns
    )
    scales_global_view = fx.rocdl.make_buffer_tensor(
        scales, num_records_bytes=SCALE_ROWS * SCALE_COLUMNS
    )
    out_global_view = fx.rocdl.make_buffer_tensor(
        out, num_records_bytes=2 * rows * columns
    )

    TILE_COLUMNS = THREADS * WIDTH
    blocks_n = fx.ceildiv(columns, TILE_COLUMNS).value
    block_row, block_col = fx.block_idx.x // blocks_n, fx.block_idx.x % blocks_n
    first_row = block_row * ROWS_PER_LANE
    values_tiles = fx.flat_divide(values_global_view, (1, TILE_COLUMNS))
    output_tiles = fx.flat_divide(out_global_view, (1, TILE_COLUMNS))

    load_atoms = tuple(
        fx.make_copy_atom(atom(), fx.Uint8)
        for atom in (
            fx.rocdl.BufferCopy64b,
            fx.rocdl.BufferCopy32b,
            fx.rocdl.BufferCopy16b,
            fx.rocdl.BufferCopy8b,
        )
    )
    store_atoms = tuple(
        fx.make_copy_atom(atom(), fx.BFloat16)
        for atom in (
            fx.rocdl.BufferCopy128b,
            fx.rocdl.BufferCopy64b,
            fx.rocdl.BufferCopy32b,
            fx.rocdl.BufferCopy16b,
        )
    )
    thread_layout = fx.make_layout((1, THREADS), (0, 1))
    value_layout = fx.make_layout((1, WIDTH), (0, 1))
    copy_tile, copy_tv = fx.make_layout_tv(thread_layout, value_layout)
    atom_index = (8, 4, 2, 1).index(WIDTH)
    load_plan = fx.make_tiled_copy(load_atoms[atom_index], copy_tv, copy_tile)
    store_plan = fx.make_tiled_copy(store_atoms[atom_index], copy_tv, copy_tile)
    lane = fx.thread_idx.x
    thread_load = load_plan.get_slice(lane)
    thread_store = store_plan.get_slice(lane)
    first_column = block_col * TILE_COLUMNS + lane * WIDTH

    def decode_rows(count):
        # Across K (A), a lane's byte chunk shares one scale. Across N (B),
        # the lane owns a scale per column and reuses them across K rows.
        scale_values = 1 if SCALE_AXIS == 1 else count
        if fx.const_expr(SCALE_AXIS == 1):
            scale_offset = first_row * SCALE_COLUMNS + first_column // MX_BLOCK_K
        else:
            scale_offset = (first_row // MX_BLOCK_K) * SCALE_COLUMNS + first_column
        scale_source = fx.make_view(
            fx.get_iter(scales_global_view) + scale_offset,
            fx.make_layout(scale_values, 1),
        )
        scale_register = fx.make_fragment_like(scale_source)
        _copy_chunk(load_atoms, scale_source, scale_register, scale_values)

        def decode_row(row):
            values_tile = fx.slice(values_tiles, (None, None, row, block_col))
            output_tile = fx.slice(output_tiles, (None, None, row, block_col))
            values_source = thread_load.partition_S(values_tile)
            output_destination = thread_store.partition_D(output_tile)
            values_register = fx.make_rmem_tensor(count, fx.Uint8)
            output_register = fx.make_rmem_tensor(count, fx.BFloat16)
            _copy_chunk(load_atoms, values_source, values_register, count)
            for slot in fx.range_constexpr(count):
                # TODO 3. Fill in scale_slot. See the lesson README.
                scale_slot = None
                if scale_slot is None:
                    raise NotImplementedError("Fill in scale_slot.")
                code = fx.Uint8(values_register[slot])
                scale_byte = fx.Uint8(scale_register[scale_slot]).to(fx.Int32)
                output_register[slot] = _decode_scaled_e4m3(code, scale_byte)
            _copy_chunk(store_atoms, output_register, output_destination, count)

        for row_slot in fx.range_constexpr(ROWS_PER_LANE):
            row = first_row + row_slot
            if fx.const_expr(rows % ROWS_PER_LANE):
                if row < rows:
                    decode_row(row)
            else:
                decode_row(row)

    def decode_columns():
        if fx.const_expr(columns % WIDTH):
            if first_column + WIDTH <= columns:
                decode_rows(WIDTH)
            else:
                decode_rows(columns % WIDTH)
        else:
            decode_rows(WIDTH)

    if fx.const_expr(columns % TILE_COLUMNS):
        if first_column < columns:
            decode_columns()
    else:
        decode_columns()


@flyc.jit
def _launch_dequantize_mxfp8(
    values: fx.Tensor,
    scales: fx.Tensor,
    out: fx.Tensor,
    rows: fx.Constexpr,
    columns: fx.Constexpr,
    scale_axis: fx.Constexpr,
    rows_per_lane: fx.Constexpr,
    width: fx.Constexpr,
    threads: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_mxfp8(
        values, scales, out, rows, columns, scale_axis, rows_per_lane, width, threads
    ).launch(
        grid=(
            fx.ceildiv(rows, rows_per_lane) * fx.ceildiv(columns, threads * width),
            1,
            1,
        ),
        block=(threads, 1, 1),
        stream=stream,
    )


def _copy_geometry(rows, columns, scale_axis):
    if scale_axis == 1:
        return 1, 8, 64
    if columns < 32:
        return 8, 1, 32
    return (8 if rows >= 1024 else 2), 4, 128


def dequantize_mxfp8(values, scales, *, scale_axis=1, out=None):
    """Expand a contiguous MXFP8 matrix to BF16 in the input's axis order."""
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    if type(scale_axis) is not int or scale_axis not in (0, 1):
        raise ValueError("scale_axis must be 0 or 1")
    for name, tensor, dtype in (
        ("values", values, torch.uint8),
        ("scales", scales, torch.uint8),
        ("out", out, torch.bfloat16),
    ):
        if name == "out" and tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if (
            not tensor.is_cuda
            or tensor.layout != torch.strided
            or tensor.ndim != 2
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous ROCm GPU matrix")
        if tensor.device != values.device:
            raise ValueError(f"{name} must be on the values device")
    shape = values.shape
    if min(shape) <= 0:
        raise ValueError("Both input dimensions must be positive")
    scale_shape = list(shape)
    scale_shape[scale_axis] = math.ceil(shape[scale_axis] / MX_BLOCK_K)
    if tuple(scales.shape) != tuple(scale_shape):
        raise ValueError(f"scales must have shape {tuple(scale_shape)}")
    if out is not None:
        if out.shape != shape:
            raise ValueError("out must match the values shape")
        if torch.is_grad_enabled() and out.requires_grad:
            raise RuntimeError("dequantize_mxfp8 does not support autograd")
        start = out.data_ptr()
        for tensor in (values, scales):
            address = tensor.data_ptr()
            if start < address + tensor.nbytes and address < start + out.nbytes:
                raise ValueError("out must not overlap values or scales")
    with torch.cuda.device(values.device):
        output = (
            out if out is not None else torch.empty_like(values, dtype=torch.bfloat16)
        )
        rows_per_lane, width, threads = _copy_geometry(*shape, scale_axis)
        _launch_dequantize_mxfp8(
            values,
            scales,
            output,
            *shape,
            scale_axis,
            rows_per_lane,
            width,
            threads,
            fx.Stream(torch.cuda.current_stream(values.device)),
        )
        if out is not None:
            torch.autograd.graph.increment_version(out)
    return output


def _reference(values, scales, scale_axis):
    base = values.view(torch.float8_e4m3fn).float()
    scale = torch.exp2(scales.float() - 127)
    scale = torch.where(scales == 255, torch.nan, scale)
    by_value = scale.repeat_interleave(MX_BLOCK_K, dim=scale_axis)
    by_value = by_value.narrow(scale_axis, 0, values.shape[scale_axis])
    return (base * by_value).bfloat16()


def _check(values, scales, scale_axis):
    expected = _reference(values, scales, scale_axis)
    # Shift both pointers and poison the buffer suffix as well as the output.
    data = torch.full((values.numel() + 2,), 255, dtype=torch.uint8, device="cuda")
    data[1:-1].view_as(values).copy_(values)
    storage = torch.full(
        (values.numel() + 2,), -99, dtype=torch.bfloat16, device="cuda"
    )
    out = storage[1:-1].view_as(values)
    assert (
        dequantize_mxfp8(
            data[1:-1].view_as(values), scales.cuda(), scale_axis=scale_axis, out=out
        )
        is out
    )
    actual = out.cpu()
    finite = ~expected.isnan()
    assert torch.equal(actual.isnan(), expected.isnan())
    # Compare bits for signed zeros, subnormals and infinities as well.
    assert torch.equal(
        actual[finite].view(torch.int16), expected[finite].view(torch.int16)
    )
    assert storage[[0, -1]].tolist() == [-99, -99]
    return actual


def solve():
    a = torch.full((17, 46), 0x38, dtype=torch.uint8)
    a[16, 44] = 0x7E
    a_scales = torch.full((17, 2), 127, dtype=torch.uint8)
    a_scales[16, 1] = 119
    b = torch.full((46, 77), 0x38, dtype=torch.uint8)
    b[44, 76] = 0x66
    b_scales = torch.full((2, 77), 127, dtype=torch.uint8)
    b_scales[1, 76] = 120
    actual_a = _check(a, a_scales, 1)
    actual_b = _check(b, b_scales, 0)

    # Every E4M3FN code and E8M0 byte, on each scale axis.
    codes = torch.arange(256, dtype=torch.uint8).expand(256, 256).contiguous()
    scales = torch.arange(256, dtype=torch.uint8).unsqueeze(1).repeat(1, 8)
    _check(codes, scales, 1)
    _check(codes.T.contiguous(), scales.T.contiguous(), 0)
    return {"A[16,44]": actual_a[16, 44].item(), "B[44,76]": actual_b[44, 76].item()}


def main():
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None


if __name__ == "__main__":
    main()
