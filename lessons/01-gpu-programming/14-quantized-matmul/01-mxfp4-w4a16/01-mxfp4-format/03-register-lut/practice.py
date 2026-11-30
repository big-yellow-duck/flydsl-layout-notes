"""Decode checkpoint-style MXFP4 with eight weights per lane."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

BLOCK_THREADS = 32
WEIGHTS_PER_BYTE = 2
WEIGHTS_PER_SCALE = 32
BYTES_PER_WORD = 4
WEIGHTS_PER_WORD = BYTES_PER_WORD * WEIGHTS_PER_BYTE
WORDS_PER_SCALE = WEIGHTS_PER_SCALE // WEIGHTS_PER_WORD
BLOCK_BYTES = BLOCK_THREADS * BYTES_PER_WORD
BLOCK_WEIGHTS = BLOCK_THREADS * WEIGHTS_PER_WORD
BLOCK_SCALES = BLOCK_WEIGHTS // WEIGHTS_PER_SCALE


@flyc.kernel
def _dequantize_lut(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    use_lut: fx.Constexpr,
):
    # Packed bytes and scale groups both advance along K within one channel.
    packed_width = fx.ceildiv(k, WEIGHTS_PER_BYTE).value
    scale_groups = fx.ceildiv(k, WEIGHTS_PER_SCALE).value
    b_packed_global_view = fx.make_view(
        fx.get_iter(b_packed), fx.make_layout((n, packed_width), (packed_width, 1))
    )
    b_scales_global_view = fx.make_view(
        fx.get_iter(b_scales), fx.make_layout((n, scale_groups), (scale_groups, 1))
    )
    out_global_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))

    blocks_k = fx.ceildiv(k, BLOCK_WEIGHTS).value
    block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
    flat_block_idx = fx.block_idx.x
    block_coords = fx.idx2crd(flat_block_idx, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    packed_tiles = fx.flat_divide(b_packed_global_view, (1, BLOCK_BYTES))
    scale_tiles = fx.flat_divide(b_scales_global_view, (1, BLOCK_SCALES))
    output_tiles = fx.flat_divide(out_global_view, (1, BLOCK_WEIGHTS))
    packed_block = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block = fx.slice(output_tiles, (None, None, block_row, block_col))

    byte_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    scale_value_layout = fx.make_layout((1, 1), (1, 1))

    # Each lane owns four contiguous bytes in the packed tile.
    packed_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    packed_value_layout = fx.make_layout((1, BYTES_PER_WORD), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        packed_thread_layout, packed_value_layout
    )
    packed_copy_plan = fx.make_tiled_copy(byte_atom, packed_copy_tv, packed_copy_tile)

    # Four neighboring lanes use the same scale slot.
    scale_thread_layout = fx.make_layout((1, BLOCK_SCALES), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        scale_thread_layout, scale_value_layout
    )
    scale_copy_plan = fx.make_tiled_copy(byte_atom, scale_copy_tv, scale_copy_tile)

    # Reuse the packed thread layout and give each lane eight adjacent outputs.
    weight_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    output_value_layout = fx.make_layout((1, WEIGHTS_PER_WORD), (1, 1))
    output_copy_tile, output_copy_tv = fx.make_layout_tv(
        packed_thread_layout, output_value_layout
    )
    output_copy_plan = fx.make_tiled_copy(weight_atom, output_copy_tv, output_copy_tile)

    lane = fx.thread_idx.x
    # TODO 1. Select the E8M0 scale for the lane's eight-weight word.
    scale_slot = None
    if scale_slot is None:
        raise NotImplementedError("Fill in scale_slot.")
    thread_packed_copy = packed_copy_plan.get_slice(lane)
    thread_scale_copy = scale_copy_plan.get_slice(scale_slot)

    thread_output_copy = output_copy_plan.get_slice(lane)
    packed_source = thread_packed_copy.partition_S(packed_block)
    scale_source = thread_scale_copy.partition_S(scale_block)
    output_destination = thread_output_copy.partition_D(output_block)

    first_weight = block_col * BLOCK_WEIGHTS + lane * WEIGHTS_PER_WORD
    if first_weight < k:
        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        output_register = fx.make_fragment_like(output_destination)
        load_valid = fx.make_fragment_like(packed_source, dtype=fx.Boolean)
        store_valid = fx.make_fragment_like(output_destination, dtype=fx.Boolean)

        # The last word may contain fewer than four bytes. Seed missing slots
        # with zero so the register word can always be assembled.
        for byte_slot in fx.range_constexpr(BYTES_PER_WORD):
            packed_register[byte_slot] = fx.Uint8(0)
            # TODO 2. Predicate each byte load using the first weight in that byte.
            load_byte_is_valid = None
            if load_byte_is_valid is None:
                raise NotImplementedError("Fill in load_byte_is_valid.")
            load_valid[byte_slot] = load_byte_is_valid
        fx.copy(byte_atom, packed_source, packed_register, pred=load_valid)
        fx.copy(byte_atom, scale_source, scale_register)

        packed_word = fx.Uint32(0)
        for byte_slot in fx.range_constexpr(BYTES_PER_WORD):
            byte = fx.Uint8(packed_register[byte_slot]).to(fx.Uint32)
            packed_word = packed_word | (byte << (8 * byte_slot))

        even_magnitudes = fx.Uint32(0)
        odd_magnitudes = fx.Uint32(0)
        if use_lut:
            low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
            # TODO 3. Keep the low three bits of each low nibble.
            even_codes = None
            if even_codes is None:
                raise NotImplementedError("Fill in even_codes.")
            odd_codes = (packed_word >> 4) & 0x07070707
            even_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes))
            odd_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes))

        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
        power = scale_byte - 128
        for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
            code = (packed_word >> (4 * slot)) & 15
            doubled = fx.Float32(0.0)
            if use_lut:
                magnitudes = even_magnitudes if slot % 2 == 0 else odd_magnitudes
                doubled = ((magnitudes >> (8 * (slot // 2))) & 255).to(fx.Float32)
            else:
                exponent = (code >> 1) & 3
                mantissa = (code & 1).to(fx.Float32)
                normal = (2.0 + mantissa) * fx.exp2(exponent.to(fx.Float32) - 1.0)
                doubled = (exponent == 0).select(mantissa, normal)

            value = ((code & 8) != 0).select(-doubled, doubled)
            scaled = fx.Float32(
                llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
            )
            scaled = (scale_byte == 255).select(fx.Float32(float("nan")), scaled)
            output_register[slot] = scaled.to(fx.BFloat16)
            store_valid[slot] = first_weight + slot < k

        fx.copy(weight_atom, output_register, output_destination, pred=store_valid)


@flyc.jit
def _launch_dequantize_lut(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    use_lut: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_lut(b_packed, b_scales, out, n, k, use_lut).launch(
        grid=(n * fx.ceildiv(k, BLOCK_WEIGHTS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_lut(packed_weights, scales, k, *, out=None, use_lut=True):
    """Expand row-packed MXFP4 and its (N, ceil(K/32)) scales into BF16 W[N, K]."""
    if type(use_lut) is not bool:
        raise TypeError("use_lut must be a boolean")
    b_packed = packed_weights
    b_scales = scales
    b = out
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    for name, tensor, ndim, dtype in (
        ("packed_weights", b_packed, 2, torch.uint8),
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
    n = b_packed.shape[0]
    if n <= 0 or b_packed.shape[1] != math.ceil(k / WEIGHTS_PER_BYTE):
        raise ValueError(
            "packed_weights must have shape (N, ceil(K/2)) with positive N"
        )
    if b_scales.shape != (n, math.ceil(k / WEIGHTS_PER_SCALE)):
        raise ValueError("scales must have shape (N, ceil(K/32))")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")

    supplied_out = b is not None
    if supplied_out:
        if b.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        if torch.is_grad_enabled() and b.requires_grad:
            raise RuntimeError("dequantize_lut does not support autograd")
        start = b.data_ptr()
        stop = start + b.numel() * b.element_size()
        for source in (b_packed, b_scales):
            if start < source.data_ptr() + source.numel() and source.data_ptr() < stop:
                raise ValueError("out must not overlap packed weights or scales")

    with torch.cuda.device(b_packed.device):
        if b is None:
            b = torch.empty((n, k), dtype=torch.bfloat16, device=b_packed.device)
        _launch_dequantize_lut(
            b_packed,
            b_scales,
            b,
            n,
            k,
            use_lut,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(b)
    return b


def _reference_weights(b_packed, b_scales, k):
    """Unpack each channel and apply its scales along K."""
    codes = torch.stack((b_packed & 15, b_packed >> 4), dim=-1).flatten(1)[:, :k]
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=b_packed.device,
    )
    magnitudes = levels[(codes & 7).long()]
    values = torch.where((codes & 8) == 0, magnitudes, -magnitudes)
    scale = torch.exp2(b_scales.float() - 127)
    scale = torch.where(b_scales == 255, torch.nan, scale)
    scale_by_weight = scale.repeat_interleave(WEIGHTS_PER_SCALE, dim=1)[:, :k]
    return (values * scale_by_weight).to(torch.bfloat16)


def solve():
    """Check both decoders, including an incomplete word and a second K tile."""
    n = 3
    for k in (5, 33, 257, 2880):
        positions = torch.arange(2 * math.ceil(k / WEIGHTS_PER_BYTE))
        codes = (
            (torch.arange(n)[:, None] * 7 + positions + positions // 7) % 16
        ).byte()
        b_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
        groups = torch.arange(math.ceil(k / WEIGHTS_PER_SCALE))
        b_scales = (123 + (torch.arange(n)[:, None] + groups) % 9).byte()
        expected = _reference_weights(b_packed, b_scales, k)
        packed_gpu, scales_gpu = b_packed.cuda(), b_scales.cuda()
        backing = torch.full((n * k + 2,), -99, dtype=torch.bfloat16, device="cuda")
        out = backing[1:-1].view(n, k)
        for use_lut in (True, False):
            result = dequantize_lut(packed_gpu, scales_gpu, k, out=out, use_lut=use_lut)
            assert result is out
            torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
            assert backing[0].item() == backing[-1].item() == -99

    # Each row uses a different scale and decodes all 16 codes, including -0.
    codes = torch.arange(16, dtype=torch.uint8).expand(256, -1)
    b_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    b_scales = torch.arange(256, dtype=torch.uint8).reshape(-1, 1)
    expected = _reference_weights(b_packed, b_scales, 16)
    packed_gpu, scales_gpu = b_packed.cuda(), b_scales.cuda()
    for use_lut in (True, False):
        result = dequantize_lut(packed_gpu, scales_gpu, 16, use_lut=use_lut).cpu()
        torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
        numeric = ~expected.isnan()
        assert torch.equal(
            result.view(torch.int16)[numeric], expected.view(torch.int16)[numeric]
        )

    return "Arithmetic and LUT match the reference for K = 5, 33, 257, and 2880 and all 4096 code/scale pairs."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
