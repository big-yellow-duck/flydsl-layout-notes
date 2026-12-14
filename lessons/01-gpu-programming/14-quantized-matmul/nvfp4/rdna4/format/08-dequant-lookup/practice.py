"""Decode one K16 group per lane from repacked NVFP4 panels."""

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


@flyc.kernel
def _decode_fp8(packed: fx.Tensor, out: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr):
    # The incoming tensor already has the four contiguous panel axes.
    dst = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    tile_n, tile_k = fx.block_idx.y, fx.block_idx.x
    panel = fx.slice(packed, (tile_n, tile_k, None, None))
    inputs = fx.flat_divide(panel, (1, LANE_K // 2))
    outputs = fx.flat_divide(dst, (1, LANE_K))
    groups_per_row = PANEL // LANE_K
    local_row = fx.thread_idx.x // groups_per_row
    local_group = fx.thread_idx.x % groups_per_row
    row = tile_n * PANEL + local_row
    global_group = tile_k * groups_per_row + local_group
    if (row < n) & (global_group < k // LANE_K):
        source_view = fx.slice(inputs, (0, None, local_row, local_group))
        target = fx.slice(outputs, (0, None, row, global_group))
        source = fx.make_fragment_like(source_view)
        output = fx.make_fragment_like(target)
        load = fx.make_copy_atom(fx.UniversalCopy(LANE_K * 4), fx.Uint8)
        store = fx.make_copy_atom(fx.UniversalCopy(LANE_K * 8), fx.Uint8)
        fx.copy(load, source_view, source)

        words = source.load().bitcast(fx.Uint32)
        decoded = fx.make_rmem_tensor(4, fx.Uint32)
        for index in fx.range_constexpr(2):
            first, second = _lookup(fx.Uint32(words[index]))
            # TODO 1. Fill in pair_offset. See the lesson README.
            pair_offset = None
            if pair_offset is None:
                raise NotImplementedError("Fill in pair_offset.")
            decoded[pair_offset] = first
            decoded[pair_offset + 1] = second
        output.store(decoded.load().bitcast(fx.Uint8))

        fx.copy(store, output, target)


@flyc.jit
def _launch_decode_fp8(
    packed, out, n: fx.Constexpr, k: fx.Constexpr, stream: fx.Stream
):
    grid = (fx.ceildiv(k, PANEL).value, fx.ceildiv(n, PANEL).value, 1)
    _decode_fp8(packed, out, n, k).launch(
        grid=grid, block=(THREADS, 1, 1), stream=stream
    )


def decode_fp8(packed, scales, multiplier, *, out=None):
    """Decode checkpoint rows or reusable panels, preserving both scales."""
    if not packed.is_cuda or scales.ndim != 2:
        raise ValueError("Expected GPU weights and a scale matrix")
    n, groups = scales.shape
    k = groups * 16
    if not 0 < n <= 65535 or not k:
        raise ValueError("Expected 1–65535 rows of complete K16 groups")
    panel_shape = (math.ceil(n / PANEL), math.ceil(k / PANEL), PANEL, PANEL // 2)
    shape_in = (n, k // 2) if packed.ndim == 2 else panel_shape
    if out is None:
        out = torch.empty((n, k), device=packed.device, dtype=torch.float8_e4m3fn)
    for tensor, shape, dtype in (
        (packed, shape_in, torch.uint8),
        (scales, (n, k // 16), torch.uint8),
        (multiplier, (1,), torch.float32),
        (out, (n, k), torch.float8_e4m3fn),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != packed.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous {shape} {dtype} on {packed.device}")
    if out.data_ptr() % LANE_K or packed.data_ptr() % (LANE_K // 2):
        raise ValueError("Misaligned vector copy")
    with torch.cuda.device(packed.device):
        panels = repack_nvfp4_weights(packed) if packed.ndim == 2 else packed
        _launch_decode_fp8(
            panels, out.view(torch.uint8), n, k, fx.Stream(torch.cuda.current_stream())
        )
    return out, scales, multiplier


def solve():
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    for n, k in [(65, 80), (2, 32), (3, 528), (256, 16)]:
        packed = torch.arange(n * k // 2).byte().view(n, -1)
        packed[0, :8] = torch.tensor([0x91, 0xB2, 0xD4, 0xF6, 0x80, 0xA3, 0xC5, 0xE7])
        scales = torch.arange(n * k // 16).byte().view(n, -1)
        if k == 80:
            packed[64, 32:40] = 0x32
            scales[64, 4] = 0x3C
        if k == 32:
            scales[0] = torch.tensor([0x38, 0x3C])
            packed[0, 8] = 0x32
        multiplier = torch.tensor([0.5])
        codes = torch.stack((packed % 16, packed // 16), -1).flatten(1).long()
        expected = torch.cat((levels, -levels))[codes]
        weights = (
            expected
            * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
            * multiplier
        )
        raw, blocks, factor = packed.cuda(), scales.cuda(), multiplier.cuda()
        if k == 80:
            raw = repack_nvfp4_weights(raw)
            assert raw.shape == (2, 2, 64, 32) and raw.is_contiguous()
            # Check physical panel order and every padding byte from checkpoint codes.
            reference = torch.zeros_like(raw, device="cpu")
            for row in range(n):
                for start in range(0, k, 8):
                    word = codes[row, start : start + 8]
                    offset = start % 64 // 2
                    reference[row // 64, start // 64, row % 64, offset : offset + 4] = (
                        word[:4] + 16 * word[4:]
                    )
            assert torch.equal(raw.cpu(), reference)
        buffer = (
            torch.empty((n, k), device="cuda", dtype=torch.float8_e4m3fn)
            if n == 3
            else None
        )
        values, returned, scale = decode_fp8(raw, blocks, factor, out=buffer)
        torch.cuda.synchronize()
        assert buffer is None or values is buffer
        assert returned is blocks and scale is factor
        assert torch.equal(
            values.view(torch.uint8).cpu(),
            expected.to(torch.float8_e4m3fn).view(torch.uint8),
        )
        actual = (
            values.float().cpu()
            * returned.cpu().view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
            * scale.cpu()
        )
        torch.testing.assert_close(actual, weights, rtol=0, atol=0, equal_nan=True)
        if k == 80:
            assert actual[64, 64:66].tolist() == [0.75, 1.125]
        if k == 32:
            assert actual[0, 16].item() == 0.75
    return "Panels [2, 2, 64, 32]. W[64,64:66] = [0.75, 1.125]."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
