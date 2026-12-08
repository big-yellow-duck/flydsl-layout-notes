"""Decode tiled NVFP4 weights using a BF16 table built at preparation time."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
WORD_K = 8
TILE_N, TILE_K = 64, 64
PALETTE_ROWS = 256


@dataclass(frozen=True)
class Config:
    weights_per_lane: int = 16
    block_threads: int = 256


@dataclass(frozen=True)
class RepackedWeights:
    packed: torch.Tensor
    scales: torch.Tensor
    channels: int
    k: int
    palette: torch.Tensor


def _tile_groups(rows, width):
    n, columns = rows.shape
    if n % TILE_N or columns % width:
        rows = torch.nn.functional.pad(rows, (0, (-columns) % width, 0, (-n) % TILE_N))
    n_tiles = rows.shape[0] // TILE_N
    k_tiles = rows.shape[1] // width
    channel_first_tiles = rows.reshape(n_tiles, TILE_N, k_tiles, width)  # noqa: F841 -- used by TODO 1
    # TODO 1. Move the K-tile axis before the local channel axis.
    tiles = None
    if tiles is None:
        raise NotImplementedError("Fill in tiles.")
    return tiles.clone(memory_format=torch.contiguous_format)


def _scale_palette(tensor_scale, scale_is_divisor):
    # Row i contains the low bytes of eight BF16 magnitudes, then the high bytes.
    device = tensor_scale.device
    block = (
        torch.arange(PALETTE_ROWS, device=device)
        .byte()
        .view(torch.float8_e4m3fn)
        .float()
    )
    code = torch.arange(8, device=device, dtype=torch.int32)
    levels = torch.where(
        code < 2, code * 0.5, torch.ldexp(1 + (code % 2) * 0.5, code // 2 - 1)
    )
    multiplier = tensor_scale.reciprocal() if scale_is_divisor else tensor_scale
    scaled = ((block[:, None] * levels) * multiplier).bfloat16()
    return (
        scaled.view(torch.uint8)
        .reshape(PALETTE_ROWS, 8, 2)
        .transpose(1, 2)
        .contiguous()
        .view(torch.int32)
        .reshape(PALETTE_ROWS, 4)
    )


def _check_tensor(name, tensor, dtype, rank, device):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if (
        tensor.ndim != rank
        or tensor.device != device
        or tensor.layout != torch.strided
        or not tensor.is_contiguous()
        or tensor.is_neg()
    ):
        raise ValueError(f"{name} must be a contiguous rank-{rank} tensor on {device}")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError("NVFP4 dequantization does not support autograd")


def repack_nvfp4_weights(packed, scales, tensor_scale, *, scale_is_divisor=False):
    """Prepare the same tiled weights and fixed-scale palette as the fused lesson."""
    if not isinstance(packed, torch.Tensor):
        raise TypeError("packed must be a uint8 tensor")
    device = packed.device
    _check_tensor("packed", packed, torch.uint8, 2, device)
    if isinstance(scales, torch.Tensor) and scales.dtype == torch.float8_e4m3fn:
        scales = scales.view(torch.uint8)
    _check_tensor("scales", scales, torch.uint8, 2, device)
    if not isinstance(tensor_scale, torch.Tensor) or tensor_scale.shape not in (
        (),
        (1,),
    ):
        raise ValueError("tensor_scale must be an FP32 scalar or length-one tensor")
    _check_tensor(
        "tensor_scale", tensor_scale, torch.float32, tensor_scale.ndim, device
    )

    n, half_k = packed.shape
    k = 2 * half_k
    if min(n, k) <= 0 or k % GROUP_K or scales.shape != (n, k // GROUP_K):
        raise ValueError(
            "expected [N,K/2] weights and [N,K/16] scales with complete K16 groups"
        )
    return RepackedWeights(
        _tile_groups(packed, TILE_K // 2),
        _tile_groups(scales, TILE_K // GROUP_K),
        n,
        k,
        _scale_palette(tensor_scale, scale_is_divisor),
    )


def _copy_lane(atom, source, destination, lane_size, copy_size):
    if copy_size == lane_size:
        fx.copy(atom, source, destination)
    else:
        source_spans = fx.flat_divide(source, (copy_size,))
        destination_spans = fx.flat_divide(destination, (copy_size,))
        for slot in fx.range_constexpr(lane_size // copy_size):
            source_span = fx.slice(source_spans, (None, slot))
            destination_span = fx.slice(destination_spans, (None, slot))
            fx.copy(atom, source_span, destination_span)


def _lookup_bf16_word(word, low_first, low_last, high_first, high_last):
    # Select the low and high bytes for four even and four odd nibble codes.
    even_codes = word & 0x07070707
    odd_codes = (word >> 4) & 0x07070707
    even_low = fx.Uint32(fx.rocdl.perm_b32(low_last, low_first, even_codes))
    odd_low = fx.Uint32(fx.rocdl.perm_b32(low_last, low_first, odd_codes))
    even_high = fx.Uint32(fx.rocdl.perm_b32(high_last, high_first, even_codes))
    odd_high = fx.Uint32(fx.rocdl.perm_b32(high_last, high_first, odd_codes))
    # XOR the E2M1 sign into bit 7 of the high byte of each BF16 value.
    sign_mask = fx.Uint32(0x80808080)
    even_high = even_high ^ ((word << 4) & sign_mask)
    odd_high = odd_high ^ (word & sign_mask)

    # A packed byte covers two successive K positions. Restore that order.
    halves = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        interleave = fx.Uint32(0x05010400 + 0x02020202 * half)
        even_pair = fx.Uint32(fx.rocdl.perm_b32(even_high, even_low, interleave))
        odd_pair = fx.Uint32(fx.rocdl.perm_b32(odd_high, odd_low, interleave))
        for pair in fx.range_constexpr(2):
            selectors = fx.Uint32(0x05040100 + 0x02020202 * pair)
            halves[2 * half + pair] = fx.Uint32(
                fx.rocdl.perm_b32(odd_pair, even_pair, selectors)
            )
    return halves.load().bitcast(fx.BFloat16)


@flyc.kernel
def _dequantize_repacked_weights(
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    block_threads: fx.Constexpr,
    store_bits: fx.Constexpr,
):
    # The packed and scale tensors already carry the physical rank-four layouts.
    packed_view = fx.rocdl.make_buffer_tensor(packed, max_size=False)
    scale_view = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    palette_view = fx.rocdl.make_buffer_tensor(palette, max_size=False)
    output_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))

    # One workgroup selects a 64-channel × K64 tile of both prepared inputs.
    tiles_n = fx.ceildiv(n, TILE_N).value
    tiles_k = fx.ceildiv(k, TILE_K).value
    block_layout = fx.make_layout((tiles_n, tiles_k), (tiles_k, 1))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    channel_tile = fx.get_scalar(block_coords[0])
    k_tile = fx.get_scalar(block_coords[1])

    packed_block_view = fx.slice(packed_view, (channel_tile, k_tile, None, None))
    scale_block_view = fx.slice(scale_view, (channel_tile, k_tile, None, None))
    output_tiles = fx.flat_divide(output_view, (TILE_N, TILE_K))
    output_block_view = fx.slice(output_tiles, (None, None, channel_tile, k_tile))

    bytes_per_lane = weights_per_lane // 2
    packed_lane_tiles = fx.flat_divide(packed_block_view, (1, bytes_per_lane))
    scale_group_tiles = fx.flat_divide(scale_block_view, (1, 1))
    output_lane_tiles = fx.flat_divide(output_block_view, (1, weights_per_lane))
    palette_rows = fx.flat_divide(palette_view, (1, 4))  # noqa: F841 -- used by TODO 3

    packed_atom = fx.make_copy_atom(fx.rocdl.BufferCopy(bytes_per_lane * 8), fx.Uint8)
    scale_atom = fx.make_copy_atom(fx.rocdl.BufferCopy8b(), fx.Uint8)
    palette_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
    output_atom = fx.make_copy_atom(fx.UniversalCopy(store_bits), fx.BFloat16)

    # Adjacent lanes cover consecutive K spans before advancing to the next row.
    spans_per_row = TILE_K // weights_per_lane
    spans_per_tile = TILE_N * spans_per_row
    lane = fx.thread_idx.x
    for span in fx.range_constexpr(spans_per_tile // block_threads):
        slot = lane + span * block_threads
        local_channel = slot // spans_per_row
        k_span = slot % spans_per_row
        local_k = k_span * weights_per_lane
        channel = channel_tile * TILE_N + local_channel
        first_weight = k_tile * TILE_K + local_k
        valid = (
            True
            if n % TILE_N == 0 and k % TILE_K == 0
            else (channel < n) & (first_weight < k)
        )
        if valid:
            # TODO 2. Select the K16 scale for this lane's first local weight.
            scale_slot = None
            if scale_slot is None:
                raise NotImplementedError("Fill in scale_slot.")
            packed_source = fx.slice(
                packed_lane_tiles, (0, None, local_channel, k_span)
            )
            scale_source = fx.slice(
                scale_group_tiles, (0, None, local_channel, scale_slot)
            )
            output_destination = fx.slice(
                output_lane_tiles, (0, None, local_channel, k_span)
            )

            packed_register = fx.make_fragment_like(packed_source)
            scale_register = fx.make_fragment_like(scale_source)
            output_register = fx.make_fragment_like(output_destination)
            fx.copy(packed_atom, packed_source, packed_register)
            fx.copy(scale_atom, scale_source, scale_register)

            scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)  # noqa: F841 -- used by TODO 3
            # TODO 3. Select all four words in the palette row for the scale byte.
            palette_source = None
            if palette_source is None:
                raise NotImplementedError("Fill in palette_source.")
            palette_register = fx.make_fragment_like(palette_source)
            fx.copy(palette_atom, palette_source, palette_register)
            low_first = fx.Uint32(palette_register[0])
            low_last = fx.Uint32(palette_register[1])
            high_first = fx.Uint32(palette_register[2])
            high_last = fx.Uint32(palette_register[3])

            words = packed_register.load().bitcast(fx.Uint32)
            output_words = fx.flat_divide(output_register, (WORD_K,))
            for word_slot in fx.range_constexpr(weights_per_lane // WORD_K):
                word = fx.Uint32(words[word_slot])
                decoded = _lookup_bf16_word(
                    word, low_first, low_last, high_first, high_last
                )
                fx.slice(output_words, (None, word_slot)).store(decoded)

            _copy_lane(
                output_atom,
                output_register,
                output_destination,
                weights_per_lane,
                store_bits // 16,
            )


@flyc.jit
def _launch_dequantize_repacked_weights(
    packed,
    scales,
    palette,
    out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    block_threads: fx.Constexpr,
    store_bits: fx.Constexpr,
    stream: fx.Stream,
):
    assert k > 0 and k % GROUP_K == 0, "NVFP4 requires complete K16 groups"
    tiles_n = fx.ceildiv(n, TILE_N).value
    tiles_k = fx.ceildiv(k, TILE_K).value
    _dequantize_repacked_weights(
        packed,
        scales,
        palette,
        out,
        n,
        k,
        weights_per_lane,
        block_threads,
        store_bits,
    ).launch(
        grid=(tiles_n * tiles_k, 1, 1),
        block=(block_threads, 1, 1),
        stream=stream,
    )


def dequantize_repacked_weights(
    prepared, *, config=None, weights_per_lane=None, out=None
):
    """Decode fixed-scale tiled weights into dense BF16 W[N,K]."""
    try:
        packed, scales, palette = prepared.packed, prepared.scales, prepared.palette
        n, k = prepared.channels, prepared.k
    except AttributeError as error:
        raise TypeError(
            "expected fixed-scale weights from repack_nvfp4_weights"
        ) from error
    if type(k) is not int or k <= 0 or k % GROUP_K or type(n) is not int or n <= 0:
        raise ValueError("N must be positive and K must be a positive multiple of 16")
    if not isinstance(packed, torch.Tensor):
        raise TypeError("packed must be a uint8 tensor")
    device = packed.device
    if device.type != "cuda" or torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm GPU tensors")
    _check_tensor("packed", packed, torch.uint8, 4, device)
    _check_tensor("scales", scales, torch.uint8, 4, device)
    _check_tensor("palette", palette, torch.int32, 2, device)
    tiles = (math.ceil(n / TILE_N), math.ceil(k / TILE_K), TILE_N)
    if packed.shape != (*tiles, TILE_K // 2) or scales.shape != (
        *tiles,
        TILE_K // GROUP_K,
    ):
        raise ValueError(
            "prepared weights and scales must match the logical (N, K) tiles"
        )
    if palette.shape != (PALETTE_ROWS, 4) or palette.data_ptr() % 16:
        raise ValueError("expected an aligned 256 by 4 int32 scale palette")
    if weights_per_lane is not None and config is not None:
        raise ValueError("Pass either config or weights_per_lane")
    if weights_per_lane is not None:
        config = Config(weights_per_lane=weights_per_lane, block_threads=32)
    if config is None:
        config = Config()
    if not isinstance(config, Config):
        raise TypeError("config must be a Config")
    if config.weights_per_lane not in (8, 16) or config.block_threads not in (
        32,
        64,
        128,
        256,
    ):
        raise ValueError("Choose 8 or 16 weights per lane and 32 to 256 block threads")

    supplied_out = out is not None
    if supplied_out:
        _check_tensor("out", out, torch.bfloat16, 2, device)
        if out.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        start = out.data_ptr()
        end = start + out.numel() * out.element_size()
        for source in (packed, scales, palette):
            source_start = source.data_ptr()
            source_end = source_start + source.numel() * source.element_size()
            if start < source_end and source_start < end:
                raise ValueError("out must not overlap any input")

    with torch.cuda.device(device):
        if out is None:
            out = torch.empty((n, k), dtype=torch.bfloat16, device=device)
        store_bits = 16 * math.gcd(WORD_K, out.data_ptr() // out.element_size())
        _launch_dequantize_repacked_weights(
            packed,
            scales,
            palette,
            out,
            n,
            k,
            config.weights_per_lane,
            config.block_threads,
            store_bits,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def _reference_weights(packed, scales, tensor_scale, k, *, scale_is_divisor=False):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], k)
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device
    )
    magnitude = levels[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -magnitude, magnitude)
    scale = scales.view(torch.float8_e4m3fn).float()
    multiplier = tensor_scale.reciprocal() if scale_is_divisor else tensor_scale
    return ((values * scale.repeat_interleave(GROUP_K, dim=1)) * multiplier).bfloat16()


def _check_bits(actual, expected):
    actual = actual.cpu()
    assert torch.equal(actual.isnan(), expected.isnan())
    non_nan = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[non_nan], expected.view(torch.int16)[non_nan]
    )


def _trace_inputs():
    n, k = 65, 80
    packed = torch.arange(n * k // 2, dtype=torch.uint8).reshape(n, k // 2)
    packed[64, 32:40] = 0x32
    scales = torch.full((n, k // GROUP_K), 0x38, dtype=torch.uint8)
    scales[64, 4] = 0x3C
    return packed, scales, torch.tensor(2.0, dtype=torch.float32)


def solve():
    packed, scales, divisor = _trace_inputs()
    n, half_k = packed.shape
    k = half_k * 2
    prepared_cpu = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
    assert torch.equal(prepared_cpu.packed[1, 1, 0, :8], packed[64, 32:40])
    assert prepared_cpu.scales[1, 1, 0, 0].item() == 0x3C
    for tiled, original in (
        (prepared_cpu.packed, packed),
        (prepared_cpu.scales, scales),
    ):
        restored = tiled.transpose(1, 2).reshape(128, -1)
        assert torch.equal(restored[:n, : original.shape[1]], original)
        assert not restored[n:].any()
        assert not restored[:, original.shape[1] :].any()

    expected = _reference_weights(packed, scales, divisor, k, scale_is_divisor=True)
    prepared = repack_nvfp4_weights(
        packed.cuda(), scales.cuda(), divisor.cuda(), scale_is_divisor=True
    )
    for width in (8, 16):
        for offset in (0, 1, 2, 4):
            storage = torch.full(
                (n * k + offset + 1,), -99, device="cuda", dtype=torch.bfloat16
            )
            out = storage[offset:-1].view(n, k)
            actual = dequantize_repacked_weights(
                prepared, config=Config(width, 32), out=out
            )
            assert actual is out
            _check_bits(actual, expected)
            assert (
                torch.all(storage[:offset] == -99).item() and storage[-1].item() == -99
            )
    assert expected[64, 64].item() == 0.75 and expected[64, 65].item() == 1.125

    # Check signed zero, every code–scale pair, NaNs and FP32 rounding order.
    codes = torch.arange(0, 16, 2, dtype=torch.uint8)
    packed = (codes | ((codes + 1) << 4)).expand(256, -1).contiguous()
    scales = torch.arange(PALETTE_ROWS, dtype=torch.uint8).reshape(256, 1)
    for tensor_scale, is_divisor in (
        (torch.tensor(0.10961173474788666), False),
        (torch.tensor(-1.75), True),
    ):
        expected = _reference_weights(
            packed, scales, tensor_scale, 16, scale_is_divisor=is_divisor
        )
        prepared = repack_nvfp4_weights(
            packed.cuda(),
            scales.cuda(),
            tensor_scale.cuda(),
            scale_is_divisor=is_divisor,
        )
        _check_bits(dequantize_repacked_weights(prepared), expected)
    try:
        repack_nvfp4_weights(packed[:, :-1].contiguous(), scales, divisor)
    except ValueError as error:
        assert "complete K16 groups" in str(error)
    else:
        raise AssertionError("An incomplete K16 group was accepted")
    return "W[64,64:66] = [0.75, 1.125]. All 4,096 code–scale pairs match."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
