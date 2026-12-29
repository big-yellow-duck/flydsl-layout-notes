"""Expand NVFP4 expert rows to unscaled E4M3FN for RDNA 4 WMMA."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

LANE_K = 8
THREADS = 32


def _lookup(word):
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    selectors = word & 0x07070707
    even = fx.Uint32(fx.rocdl.perm_b32(high, low, selectors)) | (
        (word & 0x08080808) << 4
    )
    odd = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    return even, odd


@flyc.kernel
def _expand_impl(packed: fx.Tensor, out: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr):
    src = fx.make_view(fx.get_iter(packed), fx.make_layout((n, k // 2), (k // 2, 1)))
    dst = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    inputs = fx.flat_divide(src, (1, LANE_K // 2))
    outputs = fx.flat_divide(dst, (1, LANE_K))
    row = fx.block_idx.x
    lane = fx.block_idx.y * THREADS + fx.thread_idx.x
    if lane < k // LANE_K:
        source_view = fx.slice(inputs, (0, None, row, lane))
        target = fx.slice(outputs, (0, None, row, lane))
        source = fx.make_fragment_like(source_view)
        output = fx.make_fragment_like(target)
        load = fx.make_copy_atom(fx.UniversalCopy(LANE_K * 4), fx.Uint8)
        store = fx.make_copy_atom(fx.UniversalCopy(LANE_K * 8), fx.Uint8)
        fx.copy(load, source_view, source)

        word = fx.Uint32(source.load().bitcast(fx.Uint32)[0])
        first, second = _lookup(word)  # noqa: RUF059
        for slot in fx.range_constexpr(8):
            # TODO 1. Choose the word that owns this slot.
            group = None
            if group is None:
                raise NotImplementedError("Fill in group.")
            output[slot] = (group >> (8 * (slot // 2))).to(fx.Uint8)

        fx.copy(store, output, target)


@flyc.jit
def _launch_expand_impl(
    packed, out, n: fx.Constexpr, k: fx.Constexpr, stream: fx.Stream
):
    blocks = fx.ceildiv(k, THREADS * LANE_K).value
    _expand_impl(packed, out, n, k).launch(
        grid=(n, blocks, 1), block=(THREADS, 1, 1), stream=stream
    )


def expand_experts(packed, scales, factors):
    """Expand [E,N,K/2] checkpoint bytes. Keep the two scales separate."""
    if packed.ndim != 3 or not packed.is_cuda:
        raise ValueError("Expected GPU checkpoint rows [E,N,K/2]")
    e, n, width = packed.shape
    k = 2 * width
    if min(e, n, k) < 1 or k % 16 or packed.data_ptr() % 4:
        raise ValueError("Expected aligned nonempty rows of complete K16 groups")
    if e * n * k >= 2**31 or k > 65535 * THREADS * LANE_K:
        raise ValueError("Use fewer weights for this 32-bit indexing example")
    for tensor, shape, dtype in (
        (packed, (e, n, width), torch.uint8),
        (scales, (e, n, k // 16), torch.uint8),
        (factors, (e,), torch.float32),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != packed.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous {shape} {dtype} on {packed.device}")
    values = torch.empty((e, n, k), device=packed.device, dtype=torch.float8_e4m3fn)
    with torch.cuda.device(packed.device):
        _launch_expand_impl(
            packed.view(e * n, width),
            values.view(torch.uint8).view(e * n, k),
            e * n,
            k,
            fx.Stream(torch.cuda.current_stream()),
        )
    return values, scales, factors


def _reference(packed, scales, factors):
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.stack((packed % 16, packed // 16), -1).flatten(-2).long()
    values = torch.cat((levels, -levels))[codes]
    blocks = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return values, values * blocks * factors[:, None, None]


def solve():
    for e, n, k in [(2, 3, 32), (3, 5, 528), (1, 1, 16)]:
        packed = torch.arange(e * n * k // 2).byte().reshape(e, n, -1)
        scales = (torch.arange(e * n * k // 16) % 126 + 1).byte().reshape(e, n, -1)
        factors = torch.arange(1, e + 1).float() / 4
        if k == 32:
            packed[1, 2, 8] = 0xB2
            scales[1, 2, 1] = 0x3C
        expected, weights = _reference(packed, scales, factors)
        blocks, gains = scales.cuda(), factors.cuda()
        values, returned, multiplier = expand_experts(packed.cuda(), blocks, gains)
        assert returned is blocks and multiplier is gains
        # Compare bytes so the sign of zero is observable.
        assert torch.equal(
            values.view(torch.uint8).cpu(),
            expected.to(torch.float8_e4m3fn).view(torch.uint8),
        )
        actual = (
            values.float().cpu()
            * returned.cpu().view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
            * multiplier.cpu()[:, None, None]
        )
        torch.testing.assert_close(actual, weights, rtol=0, atol=0)
        if k == 32:
            assert actual[1, 2, 16:18].tolist() == [0.75, -1.125]
    return "Expert 1, channel 2, K16–17 = [0.75, -1.125]."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
