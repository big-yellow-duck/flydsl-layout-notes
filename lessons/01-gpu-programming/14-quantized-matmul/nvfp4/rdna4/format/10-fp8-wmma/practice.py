"""Fuse NVFP4 panel decode with FP8 WMMA and scale each K16 partial."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
PANEL = 64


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
def _matmul_nvfp4_fp8(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    multiplier: fx.Tensor,
    out: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    activations = fx.make_view(fx.get_iter(a), fx.make_layout((m, k), (k, 1)))
    dst = fx.make_view(fx.get_iter(out), fx.make_layout((m, n), (n, 1)))
    scale_tiles = fx.flat_divide(scales, (1, 1))
    tile_m, tile_n = fx.block_idx.y, fx.block_idx.x
    output = fx.slice(fx.flat_divide(dst, (16, 16)), (None, None, tile_m, tile_n))
    lane = fx.thread_idx.x
    channel = tile_n * 16 + lane % 16
    half = lane // 16
    factor = _load_multiplier(multiplier)

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    a_tiles = fx.flat_divide(activations, (16, 16))
    # Each half-wave supplies eight K values for each of 16 rows or channels.
    # Both operands have a 16 × 16 FP8 fragment model, with K contiguous.
    model = fx.slice(a_tiles, (None, None, 0, 0))
    left = thread.make_fragment_A(model)
    right = thread.make_fragment_B(model)
    total = thread.make_fragment_C(output)
    total.fill(0)
    partial = fx.make_fragment_like(total)
    load_a = fx.make_copy_atom(fx.UniversalCopy(64), fx.Float8E4M3FN)
    load_b = fx.make_copy_atom(fx.UniversalCopy(32), fx.Uint8)

    for group in range(k // GROUP_K):
        a_tile = fx.slice(a_tiles, (None, None, tile_m, group))
        a_words = fx.flat_divide(a_tile, (1, 8))
        a_source = fx.slice(a_words, (0, None, lane % 16, half))
        fx.copy(load_a, a_source, left)

        panel = fx.slice(packed, (channel // PANEL, group // 4, None, None))
        words = fx.flat_divide(panel, (1, 4))
        word_index = (group % 4) * 2 + half
        source = fx.slice(words, (0, None, channel % PANEL, word_index))
        word = fx.make_fragment_like(source)
        fx.copy(load_b, source, word)
        first, second = _lookup(fx.Uint32(word.load().bitcast(fx.Uint32)[0]))
        pair = fx.make_rmem_tensor(2, fx.Uint32)
        pair[0] = first
        pair[1] = second
        right.store(pair.load().bitcast(fx.Float8E4M3FN))

        # Clear only the unscaled dot product. Keep earlier scaled groups in total.
        partial.fill(0)
        fx.gemm(atom, partial, left, right, partial)
        group_scale = _load_scale(scale_tiles, channel, group) * factor  # noqa: F841
        for slot in fx.range_constexpr(8):
            # TODO 1. Fill in contribution. See the lesson README.
            contribution = None
            if contribution is None:
                raise NotImplementedError("Fill in contribution.")
            total[slot] = total[slot] + contribution

    store = fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32)
    writer = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, writer.retile(total), writer.partition_D(output))


@flyc.jit
def _launch_matmul_nvfp4_fp8(
    a,
    packed,
    scales,
    multiplier,
    out,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _matmul_nvfp4_fp8(a, packed, scales, multiplier, out, m, n, k).launch(
        grid=(n // 16, m // 16, 1), block=(32, 1, 1), stream=stream
    )


def matmul_nvfp4_fp8(a, packed, scales, multiplier, *, out=None):
    """Compute FP32 A @ W.T from unscaled E4M3FN A and NVFP4 weights."""
    if not packed.is_cuda or scales.ndim != 2:
        raise ValueError("Expected GPU weights and a scale matrix")
    n, groups = scales.shape
    k = groups * 16
    if not 0 < n <= 65535 or not k:
        raise ValueError("Expected 1–65535 rows of complete K16 groups")
    if a.ndim != 2 or not a.shape[0] or a.shape[0] % 16 or n % 16:
        raise ValueError("Expected complete 16 × 16 output tiles")
    m = a.shape[0]
    panel_shape = (math.ceil(n / PANEL), math.ceil(k / PANEL), PANEL, PANEL // 2)
    shape_in = (n, k // 2) if packed.ndim == 2 else panel_shape
    if out is None:
        out = torch.empty((m, n), device=packed.device, dtype=torch.float32)
    for tensor, shape, dtype in (
        (packed, shape_in, torch.uint8),
        (scales, (n, k // 16), torch.uint8),
        (multiplier, (1,), torch.float32),
        (a, (m, k), torch.float8_e4m3fn),
        (out, (m, n), torch.float32),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != packed.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous {shape} {dtype} on {packed.device}")
    if a.data_ptr() % 8 or (packed.ndim == 4 and packed.data_ptr() % 4):
        raise ValueError("Misaligned vector copy")
    with torch.cuda.device(packed.device):
        panels = repack_nvfp4_weights(packed) if packed.ndim == 2 else packed
        _launch_matmul_nvfp4_fp8(
            a,
            panels,
            scales,
            multiplier,
            out,
            m,
            n,
            k,
            fx.Stream(torch.cuda.current_stream()),
        )
    return out


def _fixture(n, k):
    packed = torch.arange(n * k // 2).byte().view(n, -1)
    scales = (torch.arange(n * k // 16) % 12 + 0x34).byte().view(n, -1)
    # Two equal unscaled dot products with different K16 scales.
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
    for m, n, k in [(16, 16, 32), (32, 80, 80), (16, 32, 16)]:
        packed, scales, multiplier = _fixture(n, k)
        a = (torch.arange(m * k).view(m, k) % 7 - 3) / 2
        a[0] = 1
        a = a.to(torch.float8_e4m3fn)
        expected = a.float() @ _reference(packed, scales, multiplier).T
        weights = packed.cuda()
        if k != 16:
            weights = repack_nvfp4_weights(weights)
        buffer = torch.empty_like(expected, device="cuda") if k == 80 else None
        result = matmul_nvfp4_fp8(
            a.cuda(), weights, scales.cuda(), multiplier.cuda(), out=buffer
        )
        torch.cuda.synchronize()
        assert buffer is None or result is buffer
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        if k == 32:
            assert result[0, 0].item() == 20
    return "C[0,0] = 16 × 0.5 + 16 × 0.75 = 20."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
