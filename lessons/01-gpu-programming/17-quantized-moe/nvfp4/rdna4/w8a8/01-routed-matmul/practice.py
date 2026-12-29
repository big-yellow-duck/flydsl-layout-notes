"""Group routes by expert, multiply FP8 tiles, then restore top-k slots."""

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
        first, second = _lookup(word)
        for slot in fx.range_constexpr(8):
            group = first if slot % 2 == 0 else second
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


def _load_scale(scale_tiles, row, group):
    src = fx.slice(scale_tiles, (0, None, row, group))
    scale = fx.make_fragment_like(src)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(8), fx.Uint8), src, scale)
    return _decode_e4m3(fx.Uint8(scale[0]).to(fx.Uint32))


@flyc.kernel
def _routed_matmul(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    experts: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    # A and C are in padded route order. B uses flat row expert * N + channel.
    tile_m, tile_n = fx.block_idx.y, fx.block_idx.x
    expert = experts[tile_m]
    lane = fx.thread_idx.x
    channel = tile_n * 16 + lane % 16
    row = expert * n + channel
    half = lane // 16
    a_tiles = fx.flat_divide(a, (16, 16))
    b_words = fx.flat_divide(weights, (1, 8))
    scale_tiles = fx.flat_divide(scales, (1, 1))
    output = fx.slice(fx.flat_divide(out, (16, 16)), (None, None, tile_m, tile_n))

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    model = fx.slice(a_tiles, (None, None, 0, 0))
    left = thread.make_fragment_A(model)
    right = thread.make_fragment_B(model)
    total = thread.make_fragment_C(output)
    total.fill(0)
    partial = fx.make_fragment_like(total)
    load = fx.make_copy_atom(fx.UniversalCopy(64), fx.Float8E4M3FN)
    for group in range(k // 16):
        a_tile = fx.slice(a_tiles, (None, None, tile_m, group))
        a_words = fx.flat_divide(a_tile, (1, 8))
        fx.copy(load, fx.slice(a_words, (0, None, lane % 16, half)), left)
        fx.copy(load, fx.slice(b_words, (0, None, row, 2 * group + half)), right)
        partial.fill(0)
        fx.gemm(atom, partial, left, right, partial)
        block_scale = _load_scale(scale_tiles, row, group)  # noqa: F841
        for slot in fx.range_constexpr(8):
            # TODO 1. Scale one K16 partial before accumulating.
            contribution = None
            if contribution is None:
                raise NotImplementedError("Fill in contribution.")
            total[slot] = total[slot] + contribution

    store = fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32)
    writer = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, writer.retile(total), writer.partition_D(output))


@flyc.jit
def _launch_routed_matmul(
    a,
    weights,
    scales,
    experts,
    out,
    tiles: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _routed_matmul(a, weights, scales, experts, out, n, k).launch(
        grid=(n // 16, tiles, 1), block=(32, 1, 1), stream=stream
    )


def _group_routes(ids, e):
    """Return tile owners, original live slots and their padded row numbers."""
    flat = ids.flatten()
    routes = torch.where((flat >= 0) & (flat < e))[0]
    owners, order = flat[routes].sort(stable=True)
    experts, counts = torch.unique_consecutive(owners, return_counts=True)
    tiles = (counts + 15) // 16
    padding = tiles * 16 - counts
    before = padding.cumsum(0) - padding
    rows = torch.arange(routes.numel(), device=ids.device) + before.repeat_interleave(
        counts
    )
    return experts.repeat_interleave(tiles), routes[order], rows


def _quantize(x):
    peak = x.float().abs().amax(dim=1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, peak / 448.0)
    return (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def routed_matmul(x, ids, packed, scales, factors):
    """Return FP32 [tokens, top_k, channels] for one expert projection."""
    if packed.ndim != 3 or x.ndim != 2 or ids.ndim != 2:
        raise ValueError("Expected [E,N,K/2], [T,K] and [T,top_k]")
    e, n, width = packed.shape
    t, k = x.shape
    top_k = ids.shape[1]
    if (
        min(t, top_k) < 1
        or n % 16
        or k != 2 * width
        or ids.shape[0] != t
        or x.dtype != torch.bfloat16
        or ids.dtype != torch.int32
        or x.device != packed.device
        or ids.device != packed.device
    ):
        raise ValueError(
            "Expected matching BF16 tokens, int32 IDs and complete N16 tiles"
        )
    if not x.is_cuda:
        raise ValueError("Expected GPU tensors")
    with torch.cuda.device(x.device):
        weights, blocks, gains = expand_experts(packed, scales, factors)
        experts, routes, rows = _group_routes(ids, e)
        tiles = experts.numel()
        if tiles > 65535 or tiles * 16 * max(k, n) >= 2**31:
            raise ValueError("Too many padded rows for this example")
        result = torch.zeros((t * top_k, n), dtype=torch.float32, device=x.device)
        if tiles:
            codes, token_scale = _quantize(x)
            tokens = routes // top_k
            # Gather bytes because float8 indexing support varies by backend.
            a = torch.zeros((tiles * 16, k), dtype=torch.uint8, device=x.device)
            a[rows] = codes.view(torch.uint8)[tokens]
            sums = torch.empty((tiles * 16, n), dtype=torch.float32, device=x.device)
            _launch_routed_matmul(
                a.view(torch.float8_e4m3fn),
                weights.view(e * n, k),
                blocks.view(e * n, k // 16),
                experts,
                sums,
                tiles,
                n,
                k,
                fx.Stream(torch.cuda.current_stream()),
            )
            factors_by_route = gains[ids.flatten()[routes].long(), None]
            result[routes] = sums[rows] * factors_by_route * token_scale[tokens]
    return result.view(t, top_k, n)


def _reference(packed, scales, factors):
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.stack((packed % 16, packed // 16), -1).flatten(-2).long()
    values = torch.cat((levels, -levels))[codes]
    blocks = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return values, values * blocks * factors[:, None, None]


def solve():
    rng = torch.Generator().manual_seed(17)
    for t, n, k in [(3, 16, 32), (19, 32, 48), (2, 16, 16), (1, 16, 16)]:
        e = 4
        packed = torch.randint(256, (e, n, k // 2), dtype=torch.uint8, generator=rng)
        scales = torch.randint(
            0x30, 0x40, (e, n, k // 16), dtype=torch.uint8, generator=rng
        )
        factors = torch.tensor([0.25, 0.5, 1.0, 2.0])
        x = torch.randn(t, k, generator=rng).bfloat16()
        ids = torch.tensor([[1, 0], [0, -1], [1, 3]], dtype=torch.int32)
        if t == 3:
            x[0] = 1
            x[1] = 0
            packed[1, 0] = 0x22
            scales[1, 0] = torch.tensor([0x38, 0x3C])
        elif t == 19:
            ids = torch.tensor([[3, 0]] * 17 + [[1, 1], [0, e]], dtype=torch.int32)
            scales[3, 0, 0] = 1
        elif t == 2:
            ids = torch.tensor([[1, 2], [3, 0]], dtype=torch.int32)
        else:
            ids = torch.tensor([[-1, e]], dtype=torch.int32)

        # CPU oracle walks the original slots, without sorting or padding.
        _, weights = _reference(packed, scales, factors)
        expected = torch.zeros(t, ids.shape[1], n)
        for token, choices in enumerate(ids.tolist()):
            scale = x[token].float().abs().max().item() / 448 or 1.0
            a = (x[token].float() / scale).to(torch.float8_e4m3fn).float() * scale
            for slot, expert in enumerate(choices):
                if 0 <= expert < e:
                    expected[token, slot] = weights[expert] @ a
        actual = routed_matmul(
            x.cuda(), ids.cuda(), packed.cuda(), scales.cuda(), factors.cuda()
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=2e-4)
        if t == 3:
            assert abs(actual[0, 0, 0].item() - 20) < 1e-5
    return "Route (0,0) selects expert 1. Channel 0 = (16 + 24) × 0.5 = 20."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
