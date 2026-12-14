"""Apply both NVFP4 scales to each decoded K16 group and store BF16."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

LANE_K = 16
PANEL = 64
THREADS = PANEL * (PANEL // LANE_K)


def repack_nvfp4_weights(packed):
    """Prepare contiguous [N panel, K panel, local row, byte] storage once."""
    if packed.ndim != 2 or packed.dtype != torch.uint8 or not packed.is_contiguous():
        raise ValueError("Expected contiguous uint8 checkpoint rows")
    n, width = packed.shape
    if not n or not width or width % 8:
        raise ValueError("Expected nonempty rows of complete K16 groups")

    # In each K8 word, pair k with k+4 in the same byte.
    words = packed.view(packed.shape[0], -1, 4)
    codes = torch.stack((words & 15, words >> 4), dim=-1).flatten(-2)
    split = codes[..., :4] | (codes[..., 4:] << 4)
    row_bytes = PANEL // 2
    rows = torch.nn.functional.pad(
        split.reshape_as(packed), (0, (-width) % row_bytes, 0, (-n) % PANEL)
    )
    n_tiles, k_tiles = rows.shape[0] // PANEL, rows.shape[1] // row_bytes
    channel_first = rows.view(n_tiles, PANEL, k_tiles, row_bytes)
    panels = channel_first.transpose(1, 2)
    return panels.contiguous()


def _lookup(word):
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    selectors = word & 0x07070707
    first = fx.Uint32(fx.rocdl.perm_b32(high, low, selectors)) | (
        (word & 0x08080808) << 4
    )
    second = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    return first, second


def _decode_e4m3(byte):
    magnitude = byte & 127
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (byte & 128) << 24
    return (
        (magnitude == 127)
        .select(fx.Uint32(0x7FC00000), bits | sign)
        .bitcast(fx.Float32)
    )


def _load_multiplier(multiplier):
    multiplier = fx.make_view(fx.get_iter(multiplier), fx.make_layout(1, 1))
    factor = fx.make_fragment_like(multiplier)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32), multiplier, factor)
    return fx.Float32(factor[0])


def _load_scale(scale_tiles, row, group):
    src = fx.slice(scale_tiles, (0, None, row, group))
    scale = fx.make_fragment_like(src)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(8), fx.Uint8), src, scale)
    return _decode_e4m3(fx.Uint8(scale[0]).to(fx.Uint32))


@flyc.kernel
def _dequantize_scaled(
    packed: fx.Tensor,
    scales: fx.Tensor,
    multiplier: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    # The incoming tensor already has the four contiguous panel axes.
    dst = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    tile_n, tile_k = fx.block_idx.y, fx.block_idx.x
    panel = fx.slice(packed, (tile_n, tile_k, None, None))
    inputs = fx.flat_divide(panel, (1, LANE_K // 2))
    outputs = fx.flat_divide(dst, (1, LANE_K))
    scale_tiles = fx.flat_divide(scales, (1, 1))
    groups_per_row = PANEL // LANE_K
    local_row = fx.thread_idx.x // groups_per_row
    local_group = fx.thread_idx.x % groups_per_row
    row = tile_n * PANEL + local_row
    global_group = tile_k * groups_per_row + local_group
    if (row < n) & (global_group < k // LANE_K):
        source_view = fx.slice(inputs, (0, None, local_row, local_group))
        target = fx.slice(outputs, (0, None, row, global_group))
        source = fx.make_fragment_like(source_view)
        output_words = fx.flat_divide(target, (8,))
        load = fx.make_copy_atom(fx.UniversalCopy(LANE_K * 4), fx.Uint8)
        store = fx.make_copy_atom(fx.UniversalCopy(128), fx.BFloat16)
        fx.copy(load, source_view, source)

        words = source.load().bitcast(fx.Uint32)
        decoded = fx.make_rmem_tensor(4, fx.Uint32)
        for index in fx.range_constexpr(2):
            first, second = _lookup(fx.Uint32(words[index]))
            pair_offset = 2 * index
            decoded[pair_offset] = first
            decoded[pair_offset + 1] = second

        block_scale = _load_scale(scale_tiles, row, global_group)  # noqa: F841
        factor = _load_multiplier(multiplier)  # noqa: F841
        # TODO 1. Fill in group_scale. See the lesson README.
        group_scale = None
        if group_scale is None:
            raise NotImplementedError("Fill in group_scale.")
        codes = decoded.load().bitcast(fx.Uint8)
        for half in fx.range_constexpr(2):
            values = fx.make_rmem_tensor(8, fx.BFloat16)
            for slot in fx.range_constexpr(8):
                byte = fx.Uint8(codes[8 * half + slot]).to(fx.Uint32)
                value = _decode_e4m3(byte)
                values[slot] = (value * group_scale).to(fx.BFloat16)
            fx.copy(store, values, fx.slice(output_words, (None, half)))


@flyc.jit
def _launch_dequantize_scaled(
    packed, scales, multiplier, out, n: fx.Constexpr, k: fx.Constexpr, stream: fx.Stream
):
    grid = (fx.ceildiv(k, PANEL).value, fx.ceildiv(n, PANEL).value, 1)
    _dequantize_scaled(packed, scales, multiplier, out, n, k).launch(
        grid=grid, block=(THREADS, 1, 1), stream=stream
    )


def dequantize_scaled(packed, scales, multiplier, *, out=None):
    """Decode checkpoint rows or prepared panels to scaled BF16 weights."""
    if not packed.is_cuda or scales.ndim != 2:
        raise ValueError("Expected GPU weights and a scale matrix")
    n, groups = scales.shape
    k = groups * 16
    if not 0 < n <= 65535 or not k:
        raise ValueError("Expected 1–65535 rows of complete K16 groups")
    panel_shape = (math.ceil(n / PANEL), math.ceil(k / PANEL), PANEL, PANEL // 2)
    shape_in = (n, k // 2) if packed.ndim == 2 else panel_shape
    if out is None:
        out = torch.empty((n, k), device=packed.device, dtype=torch.bfloat16)
    for tensor, shape, dtype in (
        (packed, shape_in, torch.uint8),
        (scales, (n, k // 16), torch.uint8),
        (multiplier, (1,), torch.float32),
        (out, (n, k), torch.bfloat16),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != packed.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous {shape} {dtype} on {packed.device}")
    if out.data_ptr() % 16 or (packed.ndim == 4 and packed.data_ptr() % 8):
        raise ValueError("Misaligned vector copy")
    with torch.cuda.device(packed.device):
        panels = repack_nvfp4_weights(packed) if packed.ndim == 2 else packed
        _launch_dequantize_scaled(
            panels,
            scales,
            multiplier,
            out,
            n,
            k,
            fx.Stream(torch.cuda.current_stream()),
        )
    return out


def _fixture(n, k):
    packed = torch.arange(n * k // 2).byte().view(n, -1)
    scales = (torch.arange(n * k // 16) % 12 + 0x34).byte().view(n, -1)
    # The same code produces two weights under different K16 scales.
    packed[0, :16] = 0x22
    if k >= 32:
        scales[0, :2] = torch.tensor([0x38, 0x3C])
    return packed, scales, torch.tensor([0.5])


def _reference(packed, scales, multiplier):
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.stack((packed % 16, packed // 16), -1).flatten(1).long()
    values = torch.cat((levels, -levels))[codes]
    return (
        values
        * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
        * multiplier
    )


def solve():
    for n, k in [(16, 32), (65, 80), (256, 16)]:
        packed, scales, multiplier = _fixture(n, k)
        if k == 16:
            packed[:] = torch.arange(8).byte() * 0x22 + 0x10
            scales[:, 0] = torch.arange(256).byte()
        expected = _reference(packed, scales, multiplier).bfloat16()
        weights = packed.cuda()
        if k != 16:
            weights = repack_nvfp4_weights(weights)
        buffer = torch.empty_like(expected, device="cuda") if k == 80 else None
        result = dequantize_scaled(
            weights, scales.cuda(), multiplier.cuda(), out=buffer
        )
        torch.cuda.synchronize()
        assert buffer is None or result is buffer
        torch.testing.assert_close(
            result.cpu(), expected, rtol=0, atol=0, equal_nan=True
        )
        if k == 32:
            assert result[0, 0].item() == 0.5 and result[0, 16].item() == 0.75
    return "W[0,0] = 0.5 and W[0,16] = 0.75 in BF16."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
