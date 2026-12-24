"""Decode two adjacent bytes with a single scale and a four-value store."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

THREADS = 128


def _read(vector, index, dtype):
    source = fx.slice(fx.flat_divide(vector, (1,)), (None, index))
    reg = fx.make_fragment_like(source)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), dtype), source, reg)
    return dtype(reg[0])


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


def _value(code):
    # Codes 2..7 advance by half an FP32 exponent field.
    # Zero and 0.5 need explicit encodings.
    normal = fx.Uint32(0x3F000000) + ((code & 7) << 22)
    small = ((code & 7) == 1).select(fx.Uint32(0x3F000000), normal)
    magnitude = ((code & 7) == 0).select(fx.Uint32(0), small)
    return (magnitude | ((code & 8) << 28)).bitcast(fx.Float32)


@flyc.kernel
def _decode_experts(
    packed: fx.Tensor,
    scales: fx.Tensor,
    factors: fx.Tensor,
    routes: fx.Tensor,
    out: fx.Tensor,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
):
    # Input and output tensors already carry the full [expert/route, N, width] layout.
    route = fx.block_idx.y
    expert = _read(routes, route, fx.Int32)
    valid = (expert >= 0) & (expert < E)
    # A masked route reads a safe matrix and emits positive zero.
    safe = valid.select(expert, 0)
    index64 = safe.to(fx.Int64)
    weights = fx.slice(packed, (index64, None, None))  # noqa: F841 - used by TODO 1
    blocks = fx.slice(scales, (index64, None, None))
    result = fx.slice(out, (route.to(fx.Int64), None, None))
    lane = fx.block_idx.x * THREADS + fx.thread_idx.x
    if lane < N * (K // 4):
        row = lane // (K // 4)
        first = (lane % (K // 4)) * 4
        # TODO 1. Partition a packed row into two-byte spans.
        byte_tiles = None
        if byte_tiles is None:
            raise NotImplementedError("Fill in byte_tiles.")
        scale_tiles = fx.flat_divide(blocks, (1, 1))  # noqa: F841 - used by TODO 2
        dst_tiles = fx.flat_divide(result, (1, 4))
        src = fx.slice(byte_tiles, (0, None, row, first // 4))
        # TODO 2. Select the scale byte owning this group of four values.
        key_src = None
        if key_src is None:
            raise NotImplementedError("Fill in key_src.")
        dst = fx.slice(dst_tiles, (0, None, row, first // 4))
        data = fx.make_fragment_like(src)
        key_reg = fx.make_fragment_like(key_src)
        values = fx.make_fragment_like(dst)
        fx.copy(fx.make_copy_atom(fx.UniversalCopy16b(), fx.Uint8), src, data)
        fx.copy(fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8), key_src, key_reg)
        key = fx.Uint8(key_reg[0]).to(fx.Uint32)
        factor = _read(factors, safe, fx.Float32)
        level = _decode_e4m3_scale(key) * factor
        word = fx.Uint16(data.load().bitcast(fx.Uint16)[0]).to(fx.Uint32)
        for i in fx.range_constexpr(4):
            code = (word >> (4 * i)) & 15
            value = _value(code) * level
            values[i] = valid.select(value, fx.Float32(0.0)).to(fx.BFloat16)
        atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
        fx.copy(atom, values, dst)


@flyc.jit
def _launch_decode_experts(
    packed,
    scales,
    factors,
    routes,
    out,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    R: fx.Constexpr,
    stream: fx.Stream,
):
    blocks = fx.ceildiv(N * (K // 4), THREADS).value
    _decode_experts(packed, scales, factors, routes, out, E, N, K).launch(
        grid=(blocks, R, 1), block=(THREADS, 1, 1), stream=stream
    )


def decode_experts(packed, scales, factors, routes, *, out=None):
    """Decode [E,N,K/2] bytes to [R,N,K] BF16. Out-of-range routes return zeros."""
    if not torch.version.hip:
        raise RuntimeError("ROCm required")
    for name, x, rank, dtype in (
        ("packed", packed, 3, torch.uint8),
        ("scales", scales, 3, torch.uint8),
        ("factors", factors, 1, torch.float32),
        ("routes", routes, 1, torch.int32),
        ("out", out, 3, torch.bfloat16),
    ):
        if x is None and name == "out":
            continue
        if not isinstance(x, torch.Tensor) or x.dtype != dtype:
            raise TypeError(f"{name} must use {dtype}")
        if (
            x.ndim != rank
            or not x.is_cuda
            or x.device != packed.device
            or x.layout != torch.strided
            or not x.is_contiguous()
            or x.is_neg()
        ):
            raise ValueError(f"{name} must be contiguous rank {rank} on the same GPU")
        if x.requires_grad:
            raise ValueError("Inference only")
    e, n, byte_k = packed.shape
    k, r = 2 * byte_k, routes.numel()
    if (
        min(e, n, k, r) <= 0
        or k % 16
        or scales.shape != (e, n, k // 16)
        or factors.shape != (e,)
    ):
        raise ValueError(
            "Expected positive E,N,R and complete K16 groups with one scale each"
        )
    if n * k >= 2**31 or r > 65535:
        raise ValueError("Matrix or grid exceeds this launcher's index range")
    if packed.data_ptr() % 8:
        raise ValueError("Align packed bytes to 8 bytes")
    supplied = out is not None
    if out is None:
        out = torch.empty((r, n, k), device=packed.device, dtype=torch.bfloat16)
    if out.shape != (r, n, k) or out.data_ptr() % 16:
        raise ValueError("Expected aligned [R,N,K] output")
    for t in (packed, scales, factors, routes):
        if (
            t.data_ptr() < out.data_ptr() + out.nbytes
            and out.data_ptr() < t.data_ptr() + t.nbytes
        ):
            raise ValueError("Output overlaps an input")
    with torch.cuda.device(packed.device):
        _launch_decode_experts(
            packed,
            scales,
            factors,
            routes,
            out,
            e,
            n,
            k,
            r,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied:
            torch.autograd.graph.increment_version(out)
    return out


def _reference(packed, scales, factors, routes):
    valid = (routes >= 0) & (routes < len(packed))
    ids = routes.masked_fill(~valid, 0).long()
    w = packed[ids]
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    lut = torch.tensor((*levels, *(-v for v in levels)), device=w.device)
    codes = torch.stack((w & 15, w >> 4), dim=-1).flatten(-2)
    scale = scales[ids].view(torch.float8_e4m3fn).float() * factors[ids, None, None]
    expected = (lut[codes.long()] * scale.repeat_interleave(16, -1)).bfloat16()
    return expected.masked_fill(~valid[:, None, None], 0)


def solve():
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(17)
    for n, k in ((2, 32), (17, 144), (1, 16), (3, 2048)):
        packed = torch.randint(
            256, (3, n, k // 2), device=device, dtype=torch.uint8, generator=rng
        )
        scales = torch.randint(
            127, (3, n, k // 16), device=device, dtype=torch.uint8, generator=rng
        )
        factors = torch.tensor([0.75, 1.125, 0.5], device=device)
        routes = torch.tensor([2, 0, 2, -1, 3], device=device, dtype=torch.int32)
        if k == 32:
            packed[2, 1, 8] = 0x91
            packed[2, 1, 9] = 0xD2
            scales[2, 1, 1] = 0x40
        inputs = packed, scales, factors, routes
        ref = _reference(*inputs)
        out = torch.full_like(ref, float("nan"))
        assert decode_experts(*inputs, out=out) is out
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
        if k == 32:
            assert out[0, 1, 16:20].tolist() == [0.5, -0.5, 1.0, -3.0]
            assert torch.equal(decode_experts(*inputs), ref)
    # Cross every finite E4M3FN encoding with all sixteen E2M1 codes.
    keys = torch.arange(256, device=device, dtype=torch.uint8)
    keys = keys[(keys & 127) != 127].reshape(1, -1, 1)
    pairs = torch.arange(8, device=device, dtype=torch.uint8) * 34 + 16
    grid = pairs.view(1, 1, 8).repeat(1, keys.size(1), 1)
    inputs = grid, keys, factors[:1], routes[1:2]
    actual = decode_experts(*inputs)
    expected = _reference(*inputs)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    return "expert 2, route 0, row 1, K18–19 = [1, -3]"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
