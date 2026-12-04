"""Decode MXFP4 with a register LUT, then run a separate BF16 linear call."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.nn.functional as F  # noqa: F401 -- used in TODO 1
from flydsl._mlir.dialects import llvm

BLOCK_THREADS = 32
WEIGHTS_PER_BYTE = 2
WEIGHTS_PER_SCALE = 32
BYTES_PER_WORD = 4
WEIGHTS_PER_WORD = BYTES_PER_WORD * WEIGHTS_PER_BYTE
WORDS_PER_SCALE = WEIGHTS_PER_SCALE // WEIGHTS_PER_WORD
BLOCK_WEIGHTS = BLOCK_THREADS * WEIGHTS_PER_WORD
BLOCK_SCALES = BLOCK_WEIGHTS // WEIGHTS_PER_SCALE


@flyc.kernel
def _dequantize_mxfp4(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
    n: fx.Constexpr,
    packed_copy_bits: fx.Constexpr,
    output_copy_bits: fx.Constexpr,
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

    packed_tiles = fx.flat_divide(
        b_packed_global_view, (1, BLOCK_THREADS * BYTES_PER_WORD)
    )
    scale_tiles = fx.flat_divide(b_scales_global_view, (1, BLOCK_SCALES))
    output_tiles = fx.flat_divide(out_global_view, (1, BLOCK_WEIGHTS))
    packed_block = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block = fx.slice(output_tiles, (None, None, block_row, block_col))

    packed_copy_atom = fx.make_copy_atom(fx.UniversalCopy(packed_copy_bits), fx.Uint8)
    packed_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    packed_value_layout = fx.make_layout((1, BYTES_PER_WORD), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        packed_thread_layout, packed_value_layout
    )
    packed_copy_plan = fx.make_tiled_copy(
        packed_copy_atom, packed_copy_tv, packed_copy_tile
    )

    scale_copy_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    scale_thread_layout = fx.make_layout((1, BLOCK_SCALES), (1, 1))
    scale_value_layout = fx.make_layout((1, 1), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        scale_thread_layout, scale_value_layout
    )
    scale_copy_plan = fx.make_tiled_copy(
        scale_copy_atom, scale_copy_tv, scale_copy_tile
    )

    output_copy_atom = fx.make_copy_atom(
        fx.UniversalCopy(output_copy_bits), fx.BFloat16
    )
    output_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    output_value_layout = fx.make_layout((1, WEIGHTS_PER_WORD), (1, 1))
    output_copy_tile, output_copy_tv = fx.make_layout_tv(
        output_thread_layout, output_value_layout
    )
    output_copy_plan = fx.make_tiled_copy(
        output_copy_atom, output_copy_tv, output_copy_tile
    )

    lane = fx.thread_idx.x
    first_weight = block_col * BLOCK_WEIGHTS + lane * WEIGHTS_PER_WORD
    thread_packed_copy = packed_copy_plan.get_slice(lane)
    thread_scale_copy = scale_copy_plan.get_slice(lane // WORDS_PER_SCALE)
    thread_output_copy = output_copy_plan.get_slice(lane)
    packed_source = thread_packed_copy.partition_S(packed_block)
    scale_source = thread_scale_copy.partition_S(scale_block)
    output_destination = thread_output_copy.partition_D(output_block)

    # Only a partial K tile needs to check whether the lane owns a word.
    lane_is_valid = True
    if fx.const_expr(k % BLOCK_WEIGHTS):
        lane_is_valid = first_weight < k

    if lane_is_valid:
        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        output_register = fx.make_fragment_like(output_destination)

        has_word_tail = k % WEIGHTS_PER_WORD != 0
        load_valid = None
        if fx.const_expr(has_word_tail):
            # Seed any missing bytes before the predicated load.
            packed_register.fill(0)
            load_valid = fx.make_fragment_like(packed_source, dtype=fx.Boolean)
            for byte_slot in fx.range_constexpr(BYTES_PER_WORD):
                load_valid[byte_slot] = first_weight + byte_slot * WEIGHTS_PER_BYTE < k
        fx.copy(packed_copy_atom, packed_source, packed_register, pred=load_valid)
        fx.copy(scale_copy_atom, scale_source, scale_register)

        packed_word = fx.Uint32(0)
        for byte_slot in fx.range_constexpr(BYTES_PER_WORD):
            byte = fx.Uint8(packed_register[byte_slot]).to(fx.Uint32)
            packed_word = packed_word | (byte << (8 * byte_slot))

        low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
        even_codes = packed_word & 0x07070707
        odd_codes = (packed_word >> 4) & 0x07070707
        even_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes))
        odd_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes))

        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
        power = scale_byte - 128
        for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
            code = (packed_word >> (4 * slot)) & 15
            magnitudes = even_magnitudes if slot % 2 == 0 else odd_magnitudes
            doubled = ((magnitudes >> (8 * (slot // 2))) & 255).to(fx.Float32)
            value = ((code & 8) != 0).select(-doubled, doubled)
            scaled = fx.Float32(
                llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
            )
            scaled = (scale_byte == 255).select(fx.Float32(float("nan")), scaled)
            output_register[slot] = scaled.to(fx.BFloat16)

        store_valid = None
        if fx.const_expr(has_word_tail):
            store_valid = fx.make_fragment_like(output_destination, dtype=fx.Boolean)
            for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
                store_valid[slot] = first_weight + slot < k
        fx.copy(output_copy_atom, output_register, output_destination, pred=store_valid)


@flyc.jit
def _launch_dequantize_mxfp4(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
    n: fx.Constexpr,
    packed_copy_bits: fx.Constexpr,
    output_copy_bits: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_mxfp4(
        b_packed, b_scales, out, k, n, packed_copy_bits, output_copy_bits
    ).launch(
        grid=(n * fx.ceildiv(k, BLOCK_WEIGHTS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_mxfp4(packed_weights, scales, k, *, out=None):
    """Expand row-packed MXFP4 and its (N, ceil(K/32)) scales into BF16 W[N, K]."""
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
            raise RuntimeError("dequantize_mxfp4 does not support autograd")
        start = b.data_ptr()
        stop = start + b.numel() * b.element_size()
        for source in (b_packed, b_scales):
            if start < source.data_ptr() + source.numel() and source.data_ptr() < stop:
                raise ValueError("out must not overlap packed weights or scales")

    with torch.cuda.device(b_packed.device):
        if b is None:
            b = torch.empty((n, k), dtype=torch.bfloat16, device=b_packed.device)
        # Whole words keep every row aligned when the base is aligned.
        whole_words = k % WEIGHTS_PER_WORD == 0
        packed_copy_bits = 32 if whole_words and b_packed.data_ptr() % 4 == 0 else 8
        output_copy_bits = 128 if whole_words and b.data_ptr() % 16 == 0 else 16
        _launch_dequantize_mxfp4(
            b_packed,
            b_scales,
            b,
            k,
            n,
            packed_copy_bits,
            output_copy_bits,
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
    """Check the expanded weights and the BF16 linear output."""
    k = 33
    # One row per output channel. The high nibble of each final byte is unused.
    b_packed = torch.tensor([[0x32] * 17, [0x54] * 17], dtype=torch.uint8)
    b_scales = torch.tensor([[126, 128], [127, 125]], dtype=torch.uint8)
    a = torch.zeros((2, k), dtype=torch.bfloat16)
    a[0, 32] = 1
    a[1, 31:33] = 1

    w_bf16 = dequantize_mxfp4(b_packed.cuda(), b_scales.cuda(), k)
    a_gpu = a.cuda()  # noqa: F841 -- used in TODO 1
    # TODO 1. Feed the dense channel-first weights to BF16 linear.
    c = None
    if c is None:
        raise NotImplementedError("Compute c with F.linear.")
    expected_weights = _reference_weights(b_packed, b_scales, k)
    torch.testing.assert_close(w_bf16.cpu(), expected_weights, rtol=0, atol=0)
    torch.testing.assert_close(
        c.cpu(), (a.float() @ expected_weights.float().T).bfloat16(), rtol=0, atol=0
    )

    # Exercise the wide copies and the guarded first word of a second tile.
    for width, prefix in ((BLOCK_WEIGHTS, 8), (BLOCK_WEIGHTS + 1, 1)):
        packed_width = math.ceil(width / WEIGHTS_PER_BYTE)
        b_packed = torch.arange(2 * packed_width).byte().reshape(2, packed_width)
        groups = torch.arange(math.ceil(width / WEIGHTS_PER_SCALE))
        b_scales = (123 + torch.arange(2)[:, None] + groups).byte()
        expected = _reference_weights(b_packed, b_scales, width)
        backing = torch.full(
            (prefix + 2 * width + 1,), -99, dtype=torch.bfloat16, device="cuda"
        )
        out = backing[prefix:-1].view(2, width)
        actual = dequantize_mxfp4(b_packed.cuda(), b_scales.cuda(), width, out=out)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        assert (backing[:prefix] == -99).all().item() and backing[-1].item() == -99

    # One channel per (code, scale) pair, including signed zero and NaN scales.
    codes = torch.arange(16, dtype=torch.uint8).repeat(256).reshape(-1, 1)
    b_packed = codes | 0xF0
    b_scales = torch.arange(256, dtype=torch.uint8).repeat_interleave(16).reshape(-1, 1)
    actual = dequantize_mxfp4(b_packed.cuda(), b_scales.cuda(), 1).cpu()
    expected = _reference_weights(b_packed, b_scales, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    finite_scale = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[finite_scale], expected.view(torch.int16)[finite_scale]
    ), "Decoded BF16 bits differ from the reference"

    return f"W[:, 32] = {w_bf16[:, 32].tolist()}, C = {c.tolist()}"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
