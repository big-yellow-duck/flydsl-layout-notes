"""Construct one BF16 palette per route and select magnitudes by byte."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm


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


def _permute(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


@flyc.kernel
def _palette_impl(
    factors: fx.Tensor,
    routes: fx.Tensor,
    table: fx.Tensor,
    E: fx.Constexpr,
):
    route = fx.block_idx.x
    expert = _read(routes, route, fx.Int32)
    safe = ((expert >= 0) & (expert < E)).select(expert, 0)
    factor = _read(factors, safe, fx.Float32)  # noqa: F841 - used by TODO 1
    key = fx.thread_idx.x
    scale = _decode_e4m3_scale(key)  # noqa: F841 - used by TODO 1
    # TODO 1. Apply the selected expert factor to this scale.
    level = None
    if level is None:
        raise NotImplementedError("Fill in level.")
    values = fx.make_rmem_tensor(8, fx.BFloat16)
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    for i in fx.range_constexpr(8):
        values[i] = (level * levels[i]).to(fx.BFloat16)
    pairs = values.load().bitcast(fx.Uint32)
    registers = fx.make_rmem_tensor(4, fx.Int32)
    for j in fx.range_constexpr(2):
        low = _permute(pairs[2 * j + 1], pairs[2 * j], 0x06040200)
        high = _permute(pairs[2 * j + 1], pairs[2 * j], 0x07050301)
        registers[j] = low.bitcast(fx.Int32)
        registers[j + 2] = high.bitcast(fx.Int32)
    rows = fx.flat_divide(table, (1, 1, 4))
    dest = fx.slice(rows, (0, 0, None, route, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


def _decode_word(word, palette):
    # Interleave the two nibble streams into selectors for four adjacent K.
    decoded = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        codes = _permute(word >> 4, word, 0x05010400 + half * 0x02020202)
        indices = codes & 0x07070707
        low = _permute(palette[1], palette[0], indices)
        # TODO 2. Move each sign bit to bit 7 of its byte.
        signs = None
        if signs is None:
            raise NotImplementedError("Fill in signs.")
        high = _permute(palette[3], palette[2], indices) ^ signs
        decoded[2 * half] = _permute(high, low, 0x05010400)
        decoded[2 * half + 1] = _permute(high, low, 0x07030602)
    return decoded.load().bitcast(fx.BFloat16)


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _decode(weights, blocks, palette, row, group):
    byte_tiles = fx.flat_divide(weights, (1, 8))
    scale_tiles = fx.flat_divide(blocks, (1, 1))
    group_byte = fx.slice(byte_tiles, (0, None, row, group))
    key_src = fx.slice(scale_tiles, (0, None, row, group))
    data = fx.make_fragment_like(group_byte)
    key_reg = fx.make_fragment_like(key_src)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy64b(), fx.Uint8), group_byte, data)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8), key_src, key_reg)
    key = fx.Uint8(key_reg[0]).to(fx.Uint32)
    words = data.load().bitcast(fx.Uint32)
    values = fx.make_rmem_tensor(16, fx.BFloat16)
    rows = fx.flat_divide(palette, (1, 4))
    entry = fx.slice(rows, (0, None, key.to(fx.Int32), 0))
    bank = fx.make_fragment_like(entry)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), entry, bank)
    colors = bank.load().bitcast(fx.Uint32)
    for j in fx.range_constexpr(2):
        decoded = _decode_word(fx.Uint32(words[j]), colors)
        for offset in fx.range_constexpr(8):
            values[j * 8 + offset] = decoded[offset]
    return values


def _k16(tensor, row, group):
    tiles = fx.flat_divide(tensor, (1, 8))
    fragment = fx.make_rmem_tensor(16, fx.BFloat16)
    atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    halves = fx.flat_divide(fragment, (8,))
    for h in fx.range_constexpr(2):
        fx.copy(
            atom,
            fx.slice(tiles, (0, None, row, 2 * group + h)),
            fx.slice(halves, (None, h)),
        )
    return fragment


@flyc.kernel
def _project_experts(
    packed: fx.Tensor,
    scales: fx.Tensor,
    table: fx.Tensor,
    routes: fx.Tensor,
    x: fx.Tensor,
    out: fx.Tensor,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
):
    route = fx.block_idx.y
    expert = _read(routes, route, fx.Int32)
    valid = (expert >= 0) & (expert < E)
    safe = valid.select(expert, 0)
    weights = fx.slice(packed, (safe.to(fx.Int64), None, None))
    blocks = fx.slice(scales, (safe.to(fx.Int64), None, None))
    row = fx.block_idx.x * 4 + fx.thread_idx.x // 32
    lane = fx.thread_idx.x % 32
    if row < N:
        palette = fx.slice(table, (route, None, None))
        sums = fx.make_rmem_tensor(2, fx.Float32)
        sums.fill(0)
        for group in range(lane, K // 16, 32):
            a = _k16(x, route, group).load().bitcast(fx.Uint32)
            block = _decode(weights, blocks, palette, row, group)
            b = block.load().bitcast(fx.Uint32)
            for i in fx.range_constexpr(8):
                sums[i % 2] = _dot_bf16_pair(a[i], b[i], sums[i % 2])
        acc = fx.Float32(sums[0]) + fx.Float32(sums[1])
        for j in fx.range_constexpr(5):
            acc = acc + fx.Float32(fx.shuffle_xor(acc, 1 << j, 32))
        if lane == 0:
            result = fx.make_rmem_tensor(1, fx.Float32)
            result[0] = valid.select(acc, fx.Float32(0.0))
            dst = fx.slice(fx.flat_divide(out, (1, 1)), (0, None, route, row))
            fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32), result, dst)


@flyc.jit
def _launch_project_experts(
    packed,
    scales,
    factors,
    routes,
    x,
    table,
    out,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    R: fx.Constexpr,
    stream: fx.Stream,
):
    _palette_impl(factors, routes, table, E).launch(
        grid=(R, 1, 1), block=(256, 1, 1), stream=stream
    )
    _project_experts(packed, scales, table, routes, x, out, E, N, K).launch(
        grid=(fx.ceildiv(N, 4), R, 1), block=(128, 1, 1), stream=stream
    )


def project_experts(packed, scales, factors, routes, activations, *, out=None):
    """Project [R,K] BF16 to [R,N] FP32. Out-of-range routes return zeros."""
    if not torch.version.hip:
        raise RuntimeError("ROCm required")
    for name, x, rank, dtype in (
        ("packed", packed, 3, torch.uint8),
        ("scales", scales, 3, torch.uint8),
        ("factors", factors, 1, torch.float32),
        ("routes", routes, 1, torch.int32),
        ("activations", activations, 2, torch.bfloat16),
        ("out", out, 2, torch.float32),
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
    if activations.shape != (r, k) or activations.data_ptr() % 16:
        raise ValueError("Expected aligned [R,K] activations")
    supplied = out is not None
    if out is None:
        out = torch.empty((r, n), device=packed.device, dtype=torch.float32)
    if out.shape != (r, n):
        raise ValueError("Expected [R,N] output")
    for t in (packed, scales, factors, routes, activations):
        if (
            t.data_ptr() < out.data_ptr() + out.nbytes
            and out.data_ptr() < t.data_ptr() + t.nbytes
        ):
            raise ValueError("Output overlaps an input")
    with torch.cuda.device(packed.device):
        table = torch.empty((r, 256, 4), device=packed.device, dtype=torch.int32)
        _launch_project_experts(
            packed,
            scales,
            factors,
            routes,
            activations,
            table,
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
    rng = torch.Generator(device="cuda").manual_seed(17)
    for n, k in ((2, 32), (5, 16), (9, 704), (3, 2048)):
        packed = torch.randint(
            256, (3, n, k // 2), device="cuda", dtype=torch.uint8, generator=rng
        )
        scales = torch.randint(
            127, (3, n, k // 16), device="cuda", dtype=torch.uint8, generator=rng
        )
        factors = torch.tensor([0.75, 1.125, 0.5], device="cuda")
        routes = torch.tensor([2, 0, 2, -1, 3], device="cuda", dtype=torch.int32)
        x = torch.randn(5, k, device="cuda", dtype=torch.bfloat16, generator=rng)
        if k == 32:
            packed[2, 1, 8] = 0x91
            packed[2, 1, 9] = 0xD2
            scales[2, 1, 1] = 0x40
            x[0].zero_()
            x[0, 18] = 1
            x[0, 19] = 1
            # Also test cancellation under the FP32 reduction tolerance.
            x[2].zero_()
            x[2, 18] = 2
            x[2, 19] = 1
        inputs = packed, scales, factors, routes
        terms = _reference(*inputs).float() * x[:, None, :].float()
        out = torch.full((5, n), float("nan"), device="cuda")
        assert project_experts(*inputs, x, out=out) is out
        torch.cuda.synchronize()
        assert ((out - terms.sum(-1)).abs() <= terms.abs().sum(-1) * 2e-6).all()
        assert out[3:].count_nonzero() == 0
        if k == 32:
            assert out[0, 1].item() == -2
            assert torch.equal(project_experts(*inputs, x), out)
    return "route 0, row 1 = 1 × 1 + 1 × (−3) = −2"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
