"""Expand NVFP4 codes into unscaled E4M3FN and preserve both scales."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

LANE_K = 16
THREADS = 32


def _split_words(packed):
    # In each K8 word, pair k with k+4 in the same byte.
    words = packed.view(packed.shape[0], -1, 4)
    codes = torch.stack((words & 15, words >> 4), dim=-1).flatten(-2)
    split = codes[..., :4] | (codes[..., 4:] << 4)
    return split.reshape_as(packed)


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
    src = fx.make_view(fx.get_iter(packed), fx.make_layout((n, k // 2), (k // 2, 1)))
    dst = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    inputs = fx.flat_divide(src, (1, LANE_K // 2))
    outputs = fx.flat_divide(dst, (1, LANE_K))
    row = fx.block_idx.y
    lane = fx.block_idx.x * THREADS + fx.thread_idx.x
    if lane < k // LANE_K:
        source_view = fx.slice(inputs, (0, None, row, lane))
        target = fx.slice(outputs, (0, None, row, lane))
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
    blocks = fx.ceildiv(k, THREADS * LANE_K).value
    _decode_fp8(packed, out, n, k).launch(
        grid=(blocks, n, 1), block=(THREADS, 1, 1), stream=stream
    )


def decode_fp8(packed, scales, multiplier, *, out=None):
    """Return dense FP8 codes and the original E4M3FN bytes and FP32 multiplier."""
    if packed.ndim != 2 or not packed.is_cuda:
        raise ValueError("Expected GPU checkpoint rows")
    n, width = packed.shape
    k = 2 * width
    if not 0 < n <= 65535 or not k or k % 16:
        raise ValueError("Expected 1–65535 rows of complete K16 groups")
    if out is None:
        out = torch.empty((n, k), device=packed.device, dtype=torch.float8_e4m3fn)
    for tensor, shape, dtype in (
        (packed, (n, width), torch.uint8),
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
        codes = _split_words(packed)
        _launch_decode_fp8(
            codes, out.view(torch.uint8), n, k, fx.Stream(torch.cuda.current_stream())
        )
    return out, scales, multiplier


def solve():
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    for n, k in [(2, 32), (3, 528), (256, 16)]:
        packed = torch.arange(n * k // 2).byte().view(n, -1)
        packed[0, :8] = torch.tensor([0x91, 0xB2, 0xD4, 0xF6, 0x80, 0xA3, 0xC5, 0xE7])
        scales = torch.arange(n * k // 16).byte().view(n, -1)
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
        if k == 32:
            assert actual[0, 16].item() == 0.75
    return "K0–7 = [0.5, -0.5, 1, -1.5, 2, -3, 4, -6]. W[0,16] = 0.75."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
