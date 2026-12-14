"""Decode one 32-weight MXFP4 scale group per lane."""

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
BYTES_PER_SCALE = WEIGHTS_PER_SCALE // WEIGHTS_PER_BYTE
BLOCK_WEIGHTS = BLOCK_THREADS * WEIGHTS_PER_SCALE


@flyc.kernel
def _dequantize_scale_reuse(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    output_copy_bits: fx.Constexpr,
):
    packed_k = k // WEIGHTS_PER_BYTE
    scale_k = k // WEIGHTS_PER_SCALE
    b_packed_global_view = fx.make_view(
        fx.get_iter(b_packed), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    b_scales_global_view = fx.make_view(
        fx.get_iter(b_scales), fx.make_layout((n, scale_k), (scale_k, 1))
    )
    out_global_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))

    blocks_k = fx.ceildiv(k, BLOCK_WEIGHTS).value
    block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    packed_tiles = fx.flat_divide(
        b_packed_global_view, (1, BLOCK_THREADS * BYTES_PER_SCALE)
    )
    scale_tiles = fx.flat_divide(b_scales_global_view, (1, BLOCK_THREADS))
    output_tiles = fx.flat_divide(out_global_view, (1, BLOCK_WEIGHTS))
    packed_block_view = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block_view = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block_view = fx.slice(output_tiles, (None, None, block_row, block_col))

    # Each lane loads four packed words from one scale group.
    packed_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Uint8)
    packed_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    packed_value_layout = fx.make_layout((1, BYTES_PER_SCALE), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        packed_thread_layout, packed_value_layout
    )
    packed_copy_plan = fx.make_tiled_copy(
        packed_copy_atom, packed_copy_tv, packed_copy_tile
    )

    scale_copy_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
    scale_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    scale_value_layout = fx.make_layout((1, 1), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        scale_thread_layout, scale_value_layout
    )
    scale_copy_plan = fx.make_tiled_copy(
        scale_copy_atom, scale_copy_tv, scale_copy_tile
    )

    lane = fx.thread_idx.x
    # TODO 1. Select the lane's scale slot within this block.
    scale_slot = None
    if scale_slot is None:
        raise NotImplementedError("Fill in scale_slot.")
    thread_packed_copy = packed_copy_plan.get_slice(lane)
    thread_scale_copy = scale_copy_plan.get_slice(scale_slot)
    packed_source = thread_packed_copy.partition_S(packed_block_view)
    scale_source = thread_scale_copy.partition_S(scale_block_view)
    packed_register = fx.make_fragment_like(packed_source)
    scale_register = fx.make_fragment_like(scale_source)

    # A lane owns 32 outputs, with eight BF16 values per aligned copy.
    output_thread_layout = fx.make_layout((1, BLOCK_THREADS), (1, 1))
    output_value_layout = fx.make_layout((1, WEIGHTS_PER_SCALE), (1, 1))
    output_copy_tile, output_copy_tv = fx.make_layout_tv(
        output_thread_layout, output_value_layout
    )
    output_copy_atom = fx.make_copy_atom(
        fx.UniversalCopy(output_copy_bits), fx.BFloat16
    )
    output_copy_plan = fx.make_tiled_copy(
        output_copy_atom, output_copy_tv, output_copy_tile
    )
    thread_output_copy = output_copy_plan.get_slice(lane)
    output_destination = thread_output_copy.partition_D(output_block_view)
    output_register = fx.make_fragment_like(output_destination)

    # A final GPU tile may contain fewer complete scale groups.
    first_weight = block_col * BLOCK_WEIGHTS + lane * WEIGHTS_PER_SCALE
    if first_weight < k:
        # One scale byte and exponent feed all four LUT decodes in this lane.
        fx.copy(scale_copy_atom, scale_source, scale_register)
        fx.copy(packed_copy_atom, packed_source, packed_register)
        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
        power = scale_byte - 128
        nan_scale = scale_byte == 255
        low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)

        for word_slot in fx.range_constexpr(WORDS_PER_SCALE):
            # TODO 2. Find the first packed byte of this word in the lane's fragment.
            first_byte = None
            if first_byte is None:
                raise NotImplementedError("Fill in first_byte.")
            packed_word = fx.Uint32(0)
            for byte_slot in fx.range_constexpr(BYTES_PER_WORD):
                byte = fx.Uint8(packed_register[first_byte + byte_slot]).to(fx.Uint32)
                packed_word = packed_word | (byte << (8 * byte_slot))

            even_codes = packed_word & 0x07070707
            odd_codes = (packed_word >> 4) & 0x07070707
            even_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes))
            odd_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes))

            first_weight = word_slot * WEIGHTS_PER_WORD
            for slot in fx.range_constexpr(WEIGHTS_PER_WORD):
                code = (packed_word >> (4 * slot)) & 15
                magnitudes = even_magnitudes if slot % 2 == 0 else odd_magnitudes
                doubled = ((magnitudes >> (8 * (slot // 2))) & 255).to(fx.Float32)
                value = ((code & 8) != 0).select(-doubled, doubled)
                scaled = fx.Float32(
                    llvm.intr_ldexp(
                        fx.Float32.ir_type, value.ir_value(), power.ir_value()
                    )
                )
                scaled = nan_scale.select(fx.Float32(float("nan")), scaled)
                output_register[first_weight + slot] = scaled.to(fx.BFloat16)

        fx.copy(output_copy_atom, output_register, output_destination)


@flyc.jit
def _launch_dequantize_scale_reuse(
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    output_copy_bits: fx.Constexpr,
    stream: fx.Stream,
):
    assert k > 0 and k % WEIGHTS_PER_SCALE == 0, "MXFP4 requires complete K32 groups"
    _dequantize_scale_reuse(b_packed, b_scales, out, n, k, output_copy_bits).launch(
        grid=(n * fx.ceildiv(k, BLOCK_WEIGHTS), 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_scale_reuse(packed_weights, scales, *, out=None):
    """Decode row-packed MXFP4 with complete 32-weight groups along K."""
    for name, tensor, dtype in (
        ("packed_weights", packed_weights, torch.uint8),
        ("scales", scales, torch.uint8),
        ("out", out, torch.bfloat16),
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
            or tensor.ndim != 2
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous 2-D ROCm GPU tensor")
        if tensor.device != packed_weights.device:
            raise ValueError(f"{name} must be on the packed_weights device")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")

    n, packed_k = packed_weights.shape
    k = packed_k * WEIGHTS_PER_BYTE
    if n <= 0 or k <= 0 or k % WEIGHTS_PER_SCALE:
        raise ValueError("N must be positive and K must be a positive multiple of 32")
    if scales.shape != (n, k // WEIGHTS_PER_SCALE):
        raise ValueError("scales must have shape (N, K/32)")

    supplied_out = out is not None
    if supplied_out:
        if out.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        if torch.is_grad_enabled() and out.requires_grad:
            raise RuntimeError("dequantize_scale_reuse does not support autograd")
        start = out.data_ptr()
        stop = start + out.numel() * out.element_size()
        for source in (packed_weights, scales):
            if start < source.data_ptr() + source.numel() and source.data_ptr() < stop:
                raise ValueError("out must not overlap packed weights or scales")

    with torch.cuda.device(packed_weights.device):
        if out is None:
            out = torch.empty(
                (n, k), dtype=torch.bfloat16, device=packed_weights.device
            )
        if packed_weights.data_ptr() % BYTES_PER_WORD:
            packed_weights = packed_weights.clone()
        output_copy_bits = 128 if out.data_ptr() % 16 == 0 else 16
        _launch_dequantize_scale_reuse(
            packed_weights,
            scales,
            out,
            n,
            k,
            output_copy_bits,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def _reference_weights(b_packed, b_scales):
    """Look up FP4 codes and expand scales independently on the host."""
    codes = torch.stack((b_packed & 15, b_packed >> 4), dim=-1).flatten(1)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    magnitudes = levels[(codes & 7).long()]
    values = torch.where((codes & 8) == 0, magnitudes, -magnitudes)
    scale = torch.exp2(b_scales.float() - 127)
    scale = torch.where(b_scales == 255, torch.nan, scale)
    return (values * scale.repeat_interleave(WEIGHTS_PER_SCALE, dim=1)).to(
        torch.bfloat16
    )


def solve():
    """Check complete tiles, offset buffers, and all code/scale pairs."""
    n = 3
    for k in (BLOCK_WEIGHTS, BLOCK_WEIGHTS + WEIGHTS_PER_SCALE, BLOCK_WEIGHTS * 2):
        positions = torch.arange(k)
        rows = torch.arange(n)[:, None]
        codes = ((rows * 7 + positions + positions // 7) % 16).byte()
        b_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
        groups = torch.arange(k // WEIGHTS_PER_SCALE)
        b_scales = (123 + (rows + groups) % 9).byte()
        expected = _reference_weights(b_packed, b_scales)

        packed_backing = torch.empty(
            b_packed.numel() + 1, dtype=torch.uint8, device="cuda"
        )
        packed_gpu = packed_backing[1:].view_as(b_packed).copy_(b_packed)
        backing = torch.full((n * k + 2,), -99, dtype=torch.bfloat16, device="cuda")
        out = backing[1:-1].view(n, k)
        result = dequantize_scale_reuse(packed_gpu, b_scales.cuda(), out=out)
        assert result is out
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        assert backing[0].item() == backing[-1].item() == -99

    codes = torch.arange(16, dtype=torch.uint8).repeat(256, BLOCK_WEIGHTS // 16)
    b_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    b_scales = torch.arange(256, dtype=torch.uint8)[:, None].repeat(
        1, BLOCK_WEIGHTS // WEIGHTS_PER_SCALE
    )
    expected = _reference_weights(b_packed, b_scales)
    result = dequantize_scale_reuse(b_packed.cuda(), b_scales.cuda()).cpu()
    torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
    numeric = ~expected.isnan()
    assert torch.equal(
        result.view(torch.int16)[numeric], expected.view(torch.int16)[numeric]
    )
    return "Scale reuse matches the reference for K = 1024, 1056 and 2048 and all 4096 code/scale pairs."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
