"""Decode eight NVFP4 weights from one packed word per lane."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_SCALE_WIDTH = 16
BLOCK_THREADS = 32
WEIGHT_PER_THREAD = 8
BYTES_PER_WORD = 4
BLOCK_K = BLOCK_THREADS * WEIGHT_PER_THREAD


def _lookup(word):
    # The selected byte supplies FP32 bits 29:22 of the magnitude.
    low, high = fx.Uint32(0xFFFEFC00), fx.Uint32(0x03020100)
    # TODO 1. Extract the four magnitude selectors from the low nibbles.
    even_codes = None
    if even_codes is None:
        raise NotImplementedError("Fill in even_codes.")
    odd_codes = (word >> 4) & 0x07070707
    return (
        fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes)),
        fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes)),
    )


def _lookup_value(word, magnitudes, slot):
    code = (word >> (4 * slot)) & 15
    byte = (magnitudes[slot % 2] >> (8 * (slot // 2))) & 255
    return ((byte << 22) | ((code & 12) << 28)).bitcast(fx.Float32)


def _decode_scale_arithmetic(byte):
    exponent = (byte >> 3) & 15
    mantissa = (byte & 7).to(fx.Float32)
    normal = (1.0 + mantissa * 0.125) * fx.exp2(exponent.to(fx.Float32) - 7.0)
    magnitude = (exponent == 0).select(mantissa * (2.0**-9), normal)
    signed = ((byte & 128) != 0).select(-magnitude, magnitude)
    return ((byte & 127) == 127).select(fx.Float32(float("nan")), signed)


@flyc.kernel
def _dequantize_words(
    packed: fx.Tensor,
    scales: fx.Tensor,
    tensor_scale: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    packed_k = k // 2
    scale_k = k // GROUP_SCALE_WIDTH
    packed_view = fx.make_view(
        fx.get_iter(packed), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    scale_view = fx.make_view(
        fx.get_iter(scales), fx.make_layout((n, scale_k), (scale_k, 1))
    )
    output_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    tensor_scale_view = fx.make_view(fx.get_iter(tensor_scale), fx.make_layout(1, 1))

    # Block columns advance through K tiles within each channel.
    blocks_k = fx.ceildiv(k, BLOCK_K).value
    block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
    flat_block_idx = fx.block_idx.x
    block_coords = fx.idx2crd(flat_block_idx, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    # Tile the channel rows in packed bytes, scale groups, and BF16 values.
    packed_tiles = fx.flat_divide(packed_view, (1, BLOCK_THREADS * BYTES_PER_WORD))
    scale_tiles = fx.flat_divide(scale_view, (1, BLOCK_K // GROUP_SCALE_WIDTH))
    output_tiles = fx.flat_divide(output_view, (1, BLOCK_K))

    packed_block_view = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block_view = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block_view = fx.slice(output_tiles, (None, None, block_row, block_col))

    lane = fx.thread_idx.x
    lane_weight = lane * WEIGHT_PER_THREAD
    first_weight = block_col * BLOCK_K + lane_weight
    lane_valid = True if k % BLOCK_K == 0 else first_weight < k
    if lane_valid:
        scale_slot = lane_weight // GROUP_SCALE_WIDTH

        # Within the block, each lane gets one packed word and eight outputs.
        packed_lane_tiles = fx.flat_divide(packed_block_view, (1, BYTES_PER_WORD))
        scale_group_tiles = fx.flat_divide(scale_block_view, (1, 1))
        output_lane_tiles = fx.flat_divide(output_block_view, (1, WEIGHT_PER_THREAD))

        packed_source = fx.slice(packed_lane_tiles, (0, None, 0, lane))
        scale_source = fx.slice(scale_group_tiles, (0, None, 0, scale_slot))
        output_destination = fx.slice(output_lane_tiles, (0, None, 0, lane))

        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        tensor_scale_register = fx.make_fragment_like(tensor_scale_view)
        output_register = fx.make_fragment_like(output_destination)

        # Two lanes read the two four-byte words in one scale group.
        packed_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Uint8)
        scale_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
        tensor_scale_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        fx.copy(packed_atom, packed_source, packed_register)
        fx.copy(scale_atom, scale_source, scale_register)
        fx.copy(tensor_scale_atom, tensor_scale_view, tensor_scale_register)

        byte = fx.Uint8(scale_register[0]).to(fx.Uint32)
        block_scale = _decode_scale_arithmetic(byte)
        multiplier = fx.Float32(tensor_scale_register[0])

        word = fx.Uint32(0)
        for offset in fx.range_constexpr(BYTES_PER_WORD):
            packed_byte = fx.Uint8(packed_register[offset]).to(fx.Uint32)
            word |= packed_byte << (8 * offset)
        magnitudes = _lookup(word)
        for slot in fx.range_constexpr(WEIGHT_PER_THREAD):
            value = _lookup_value(word, magnitudes, slot)
            output_register[slot] = ((value * block_scale) * multiplier).to(fx.BFloat16)

        # Eight adjacent BF16 values occupy one 16-byte output span.
        output_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        fx.copy(output_atom, output_register, output_destination)


@flyc.jit
def _launch_dequantize_words(
    packed,
    scales,
    tensor_scale,
    out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    assert k > 0 and k % GROUP_SCALE_WIDTH == 0, "NVFP4 requires complete K16 groups"
    blocks_k = fx.ceildiv(k, BLOCK_K).value
    _dequantize_words(packed, scales, tensor_scale, out, n, k).launch(
        grid=(n * blocks_k, 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


def dequantize_words(packed, scales, tensor_scale, k, *, out=None):
    """Decode complete 16-weight checkpoint groups into aligned BF16 rows."""
    if type(k) is not int or k <= 0 or k % GROUP_SCALE_WIDTH:
        raise ValueError("K must be a positive multiple of 16")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    for name, tensor, dtypes, ranks in (
        ("packed", packed, (torch.uint8,), (2,)),
        ("scales", scales, (torch.float8_e4m3fn, torch.uint8), (2,)),
        ("tensor_scale", tensor_scale, (torch.float32,), (0, 1)),
        ("out", out, (torch.bfloat16,), (2,)),
    ):
        if name == "out" and tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.dtype not in dtypes:
            allowed = " or ".join(str(dtype) for dtype in dtypes)
            raise TypeError(f"{name} must use {allowed}")
        if (
            tensor.ndim not in ranks
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(
                f"{name} must be a contiguous GPU tensor with rank in {ranks}"
            )
        if tensor.device != packed.device:
            raise ValueError("All tensors must be on the same GPU")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("NVFP4 dequantization does not support autograd")
    n = packed.shape[0]
    if (
        n <= 0
        or packed.shape != (n, k // 2)
        or scales.shape != (n, k // GROUP_SCALE_WIDTH)
    ):
        raise ValueError("Packed weights and scales must match the logical (N, K)")
    if tensor_scale.numel() != 1:
        raise ValueError("tensor_scale must contain one FP32 value")
    if packed.data_ptr() % BYTES_PER_WORD:
        raise ValueError("packed must be aligned to four bytes")
    if out is not None:
        if out.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        if out.data_ptr() % 16:
            raise ValueError("out must be aligned to 16 bytes")
        start = out.data_ptr()
        end = start + out.numel() * out.element_size()
        for source in (packed, scales, tensor_scale):
            source_start = source.data_ptr()
            source_end = source_start + source.numel() * source.element_size()
            if start < source_end and source_start < end:
                raise ValueError("out must not overlap any input")

    with torch.cuda.device(packed.device):
        supplied_out = out is not None
        if out is None:
            out = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
        # Reinterpret the checkpoint's E4M3FN payload as bytes for bit decoding.
        scale_bytes = scales.view(torch.uint8)
        _launch_dequantize_words(
            packed,
            scale_bytes,
            tensor_scale.view(1),
            out,
            n,
            k,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def _reference_weights(packed, scales, tensor_scale, k):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)[:, :k]
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device
    )
    magnitude = levels[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -magnitude, magnitude)
    scale = scales.view(torch.float8_e4m3fn).float()
    return (
        (values * scale.repeat_interleave(GROUP_SCALE_WIDTH, dim=1)[:, :k])
        * tensor_scale
    ).bfloat16()


def _check_bits(actual, expected):
    actual = actual.cpu()
    assert torch.equal(actual.isnan(), expected.isnan())
    finite = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[finite], expected.view(torch.int16)[finite]
    )


def solve():
    tensor_scale = torch.tensor(0.5, dtype=torch.float32)
    for k in (32, 272, 512):
        byte_count = k // 2
        group_count = k // GROUP_SCALE_WIDTH
        packed = torch.tensor(
            [[0x32] * byte_count, [0x54] * byte_count], dtype=torch.uint8
        )
        scales = torch.tensor(
            [[0x38] + [0x3C] * (group_count - 1), [0x38] + [0x01] * (group_count - 1)],
            dtype=torch.uint8,
        ).view(torch.float8_e4m3fn)
        expected = _reference_weights(packed, scales, tensor_scale, k)
        assert expected[0, 16].item() == 0.75
        assert expected[1, 16].item() == 2**-9
        storage = torch.full((2 * k + 16,), -99, device="cuda", dtype=torch.bfloat16)
        offset_out = storage[8:-8].view(2, k)
        actual = dequantize_words(packed.cuda(), scales.cuda(), tensor_scale.cuda(), k)
        _check_bits(actual, expected)
        assert (
            dequantize_words(
                packed.cuda(),
                scales.cuda(),
                tensor_scale.cuda(),
                k,
                out=offset_out,
            )
            is offset_out
        )
        _check_bits(offset_out, expected)
        assert torch.all(storage[:8] == -99) and torch.all(storage[-8:] == -99)

    # Each output channel pairs one E4M3FN byte with all 16 FP4 codes.
    pairs = torch.arange(0, 16, 2, dtype=torch.uint8)
    packed = (pairs | ((pairs + 1) << 4)).expand(256, -1).contiguous()
    scales = torch.arange(256, dtype=torch.uint8).reshape(256, 1)
    expected = _reference_weights(packed, scales, tensor_scale, 16)
    actual = dequantize_words(packed.cuda(), scales.cuda(), tensor_scale.cuda(), 16)
    _check_bits(actual, expected)
    return "W[0, 16] = 0.75, W[1, 16] = 0.001953125."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
