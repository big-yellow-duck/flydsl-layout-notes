# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 4 · Compute tiny routed batches directly with native FP8 dot products.

Follow the original route number through moe_nvfp4. For one token,
_native_impl can convert its input as it consumes each K16 group.
A down workgroup can then weight and sum every slot of one token.
The direct presets cover 1, 2, 4, 8 and 16 tokens.
"""

import math
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

DOWN = ("down", 0.0, 0.0)
WAVE = 32


def _check_shape(tokens, hidden, experts, intermediate, top_k):
    if min(hidden, experts, intermediate, top_k) < 1 or tokens < 0:
        raise ValueError("Expected positive widths, expert count and top-k")
    if hidden % 64 or intermediate % 64 or max(hidden, intermediate) > 8192:
        raise ValueError("Use multiples of 64 through 8192 for both projections")
    if (
        experts > 1024
        or top_k > 32
        or tokens * top_k * max(hidden, intermediate) >= 2**30
    ):
        raise ValueError("Use fewer experts, slots or routes for this lesson")
    if experts * hidden * intermediate >= 2**31:
        raise ValueError(
            "Packed gate/up projection must fit a signed 32-bit byte offset"
        )


def _gate_activation(activation):
    """Use one immutable specialization key for every gate/up kernel."""
    if activation in ("silu", "gelu_tanh"):
        return activation, 0.0, 0.0
    if (
        isinstance(activation, tuple)
        and len(activation) == 3
        and activation[0] == "situ"
    ):
        _, beta, linear_beta = activation
        if beta is None or not math.isfinite(beta) or beta <= 0:
            raise ValueError("SiTU requires a finite positive gate cap")
        if linear_beta is not None and not math.isfinite(linear_beta):
            raise ValueError("SiTU requires a finite up cap or None")
        return "situ", float(beta), float(linear_beta or 0.0)
    raise ValueError("Use 'silu', 'gelu_tanh' or ('situ', gate_cap, up_cap)")


def _quantize_reference(x):
    peak = x.float().abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, peak / 448.0)
    return (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float(), scale


def _unpack(packed, scale):
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    lut = torch.tensor((*levels, *(-v for v in levels)), device=packed.device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return lut[codes.long()] * scale.view(
        torch.float8_e4m3fn
    ).float().repeat_interleave(16, -1)


def _gate_reference(projection, act):
    kind, beta, linear_beta = act
    gate, up = projection.bfloat16().chunk(2, dim=-1)
    g, u = gate.float(), up.float()
    if kind == "situ":
        if linear_beta > 0:
            u = linear_beta * torch.tanh(u / linear_beta)
        return (beta * torch.tanh(g / beta) * torch.sigmoid(g) * u).bfloat16()
    if kind == "gelu_tanh":
        z = torch.nn.functional.gelu(g, approximate="tanh")
    else:
        z = torch.nn.functional.silu(g)
    return (z.bfloat16() * up).bfloat16()


def reference(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, *, activation="silu"):
    """A direct expert loop. Reconstruct only one expert at a time."""
    act = _gate_activation(activation)
    _, hidden = x.shape
    parts = x.new_zeros((*topk_ids.shape, hidden))
    values, scales = _quantize_reference(x)
    for expert in range(len(w1)):
        token, slot = torch.where(topk_ids == expert)
        if token.numel() == 0:
            continue
        gate = values[token] @ _unpack(w1[expert], s1[expert]).T
        mid = _gate_reference(gate * g1[expert] * scales[token], act)
        inputs, dynamic = _quantize_reference(mid)
        down = inputs @ _unpack(w2[expert], s2[expert]).T
        weighted = (down * g2[expert] * dynamic) * topk_weights[token, slot, None]
        parts[token, slot] = weighted.bfloat16()
    return parts.float().sum(dim=1).bfloat16()


def make_inputs(tokens, hidden, experts, intermediate, top_k):
    """Create a small checkpoint on the current device."""
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(20261222)

    def weights(n, k):
        codes = torch.randint(
            256,
            (experts, n, k // 2),
            device=device,
            dtype=torch.uint8,
            generator=generator,
        )
        scales = torch.randint(
            1,
            66,
            (experts, n, k // 16),
            device=device,
            dtype=torch.uint8,
            generator=generator,
        )
        factors = (
            0.35 + 0.3 * torch.rand(experts, device=device, generator=generator)
        ) / math.sqrt(k)
        return codes, scales, factors

    x = torch.randn(
        tokens, hidden, dtype=torch.bfloat16, device=device, generator=generator
    )
    w1, s1, g1 = weights(2 * intermediate, hidden)
    w2, s2, g2 = weights(hidden, intermediate)
    values, ids = torch.rand(tokens, experts, device=device, generator=generator).topk(
        top_k
    )
    return x, w1, w2, s1, s2, g1, g2, values.softmax(dim=-1), ids.int()


def prepare(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, workspace):
    operands = (
        ("x", x, torch.bfloat16, 2),
        ("w1", w1, torch.uint8, 3),
        ("w2", w2, torch.uint8, 3),
        ("s1", s1, torch.uint8, 3),
        ("s2", s2, torch.uint8, 3),
        ("g1", g1, torch.float32, 1),
        ("g2", g2, torch.float32, 1),
        ("topk_weights", topk_weights, torch.float32, 2),
        ("topk_ids", topk_ids, torch.int32, 2),
    )
    buffers = {}
    for name, tensor, dtype, ndim in operands:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if tensor.ndim != ndim:
            raise ValueError(f"{name} must have {ndim} dimensions")
        check_storage(name, tensor, x.device)
        buffers[name] = tensor

    tokens, hidden = x.shape
    experts, _, packed_i = w2.shape
    intermediate = packed_i * 2
    top_k = topk_ids.shape[1]
    _check_shape(tokens, hidden, experts, intermediate, top_k)
    for w, s, g, n, k in (
        (w1, s1, g1, 2 * intermediate, hidden),
        (w2, s2, g2, hidden, intermediate),
    ):
        if w.shape != (experts, n, k // 2) or s.shape != (experts, n, k // 16):
            raise ValueError("Expected checkpoint [E,N,K/2] and scale [E,N,K/16] bytes")
        if g.shape != (experts,):
            raise ValueError("Expected a global multiplier per expert")
    if topk_ids.shape != (tokens, top_k) or topk_weights.shape != topk_ids.shape:
        raise ValueError("Routing tensors must share shape [T,top_k]")
    if not torch.version.hip or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("NVFP4 MoE requires ROCm with autocast disabled")
    if out is None:
        out = torch.empty_like(x)
    if workspace is None:
        workspace = {}
    if not isinstance(workspace, dict):
        raise TypeError("workspace must be a dictionary of preallocated tensors")
    check_buffer("out", out, x.shape, x.dtype, x.device, buffers)
    buffers["out"] = out
    return out, (tokens, hidden, experts, intermediate, top_k), workspace, buffers


def check_storage(name, tensor, device):
    if (
        not tensor.is_cuda
        or tensor.device != device
        or tensor.layout != torch.strided
        or not tensor.is_contiguous()
        or tensor.is_neg()
    ):
        raise ValueError(f"{name} must be contiguous on the same ROCm device as x")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError(f"{name} requires gradients, but MoE is inference-only")


def check_buffer(name, tensor, shape, dtype, device, buffers):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if tensor.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    check_storage(name, tensor, device)
    start, size = tensor.data_ptr(), tensor.numel() * tensor.element_size()
    for other_name, other in buffers.items():
        other_start = other.data_ptr()
        other_size = other.numel() * other.element_size()
        if (
            size
            and other_size
            and start < other_start + other_size
            and other_start < start + size
        ):
            raise ValueError(f"{name} must not overlap {other_name}")


def scratch(spec, device, workspace, buffers):
    result = {}
    for name, shape, dtype in spec:
        if name in workspace:
            tensor = workspace[name]
            check_buffer(name, tensor, shape, dtype, device, buffers)
        else:
            tensor = torch.empty(shape, dtype=dtype, device=device)
        result[name] = tensor
        buffers[name] = tensor
    return result


def _softcap(x, beta):
    # Compute beta * tanh(x / beta) without a tanhf libcall or exp overflow.
    z = fx.absf(x) * (1.0 / beta)
    decay = fx.exp2(z * (-2.0 * math.log2(math.e)))
    capped = fx.copysign((1.0 - decay) / (1.0 + decay) * beta, x)
    # Avoid cancellation near zero, where tanh(z) rounds to z in FP32.
    return (z < 2.0**-12).select(x, capped)


def _activate_and_mul(gate, up, act):
    activation, beta, linear_beta = act
    # Match vLLM's BF16 projection rounding.
    gate = gate.to(fx.BFloat16).to(fx.Float32)
    up = up.to(fx.BFloat16).to(fx.Float32)
    if activation == "situ":
        # SiTU uses the original gate for sigmoid and rounds only the product.
        sigmoid = 1.0 / (1.0 + fx.exp2(gate * -math.log2(math.e)))
        if linear_beta > 0:
            up = _softcap(up, linear_beta)
        return (_softcap(gate, beta) * sigmoid * up).to(fx.BFloat16)
    if activation == "silu":
        arg = gate
    elif activation == "gelu_tanh":
        # (1 + tanh(x)) / 2 = sigmoid(2x). Avoid a device tanhf libcall.
        cube = gate * gate * gate
        arg = (gate + cube * 0.044715) * math.sqrt(8.0 / math.pi)
    else:
        raise ValueError(f"Unsupported RDNA 4 NVFP4 MoE activation: {activation}")
    value = gate / (1.0 + fx.exp2(arg * -math.log2(math.e)))
    return (value.to(fx.BFloat16).to(fx.Float32) * up).to(fx.BFloat16)


# Map packed E2M1 nibbles to two FP8 words and keep the K16 scale separate.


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


def _scale_value(byte):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [byte.ir_value(), fx.Int32(0).ir_value()],
            [],
            [],
        )
    )


def _fma(a, b, c):
    return fx.Float32(llvm.intr_fma(a.ir_value(), b.ir_value(), c.ir_value()))


def _wave_max(v):
    for bit in fx.range_constexpr(5):
        v = fx.maximumf(v, fx.shuffle_xor(v, 1 << bit, WAVE))
    return v


def _pack_fp8(a, b, c, d):
    pair = fx.Uint32(
        fx.rocdl.cvt_pk_fp8_f32(fx.Uint32.ir_type, a, b, fx.Uint32(0), False)
    )
    return fx.Uint32(fx.rocdl.cvt_pk_fp8_f32(fx.Uint32.ir_type, c, d, pair, True))


@flyc.kernel
def _quantize_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    K: fx.Constexpr,
    NT: fx.Constexpr,
):
    # One workgroup owns a row. Preserve each K16 group, but place
    # even and odd K together within K8 to match the nibble lookup.
    tid, row = fx.thread_idx.x, fx.block_idx.x
    lane, wave = tid % WAVE, tid // WAVE
    groups = fx.flat_divide(x, (1, 8))
    src = fx.slice(groups, (0, None, row, tid))
    regs = fx.make_rmem_tensor(8, fx.BFloat16)
    regs.fill(0)
    if tid < K // 8:
        fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16), src, regs)
    peak = fx.Float32(0)
    for j in fx.range_constexpr(8):
        peak = fx.maximumf(peak, fx.absf(regs[j].to(fx.Float32)))
    peak = _wave_max(peak)
    if fx.const_expr(NT > 32):
        shared = (
            fx.SharedAllocator()
            .allocate(fx.Array[fx.Float32, NT // WAVE, 16])
            .peek()
            .view(fx.make_layout(NT // WAVE, 1))
        )
        if lane == 0:
            shared[wave] = peak
        fx.barrier()
        maximum = fx.Float32(0)
        if lane < NT // WAVE:
            maximum = shared[lane]
        peak = _wave_max(maximum)
    scale = (peak == 0.0).select(fx.Float32(1.0), peak * (1.0 / 448.0))
    if tid == 0:
        scales[row] = scale
    if tid < K // 8:
        inv = 1.0 / scale
        result = fx.make_rmem_tensor(2, fx.Uint32)
        for j in fx.range_constexpr(2):
            start = j
            step = 2
            result[j] = _pack_fp8(
                regs[start].to(fx.Float32) * inv,
                regs[start + step].to(fx.Float32) * inv,
                regs[start + step * 2].to(fx.Float32) * inv,
                regs[start + step * 3].to(fx.Float32) * inv,
            )
        dst = fx.slice(fx.flat_divide(codes, (1, 8)), (0, None, row, tid))
        out = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
        out.store(result.load().bitcast(fx.Float8E4M3FN))
        fx.copy(fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN), out, dst)


@flyc.jit
def _launch_quantize_impl(x, codes, scales, K: fx.Constexpr, stream: fx.Stream):
    NT = ((K + 255) // 256) * WAVE
    _quantize_impl(x, codes, scales, K, NT).launch(
        grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream
    )


@flyc.kernel
def _reduce_impl(
    parts: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    E: fx.Constexpr,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    WIDTH: fx.Constexpr,
):
    row = fx.block_idx.x // (H // (32 * WIDTH))
    col = fx.block_idx.x % (H // (32 * WIDTH)) * 32 + fx.thread_idx.x
    total = fx.make_rmem_tensor(WIDTH, fx.Float32)
    total.fill(0)
    inputs = fx.flat_divide(parts, (1, WIDTH))
    load = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 16), fx.BFloat16)
    regs = fx.make_rmem_tensor(WIDTH, fx.BFloat16)
    for slot in fx.range_constexpr(TOP):
        route = row * TOP + slot
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            fx.copy(load, fx.slice(inputs, (0, None, route, col)), regs)
            for j in fx.range_constexpr(WIDTH):
                total[j] = total[j] + regs[j].to(fx.Float32)
    for j in fx.range_constexpr(WIDTH):
        regs[j] = total[j].to(fx.BFloat16)
    dst = fx.slice(fx.flat_divide(out, (1, WIDTH)), (0, None, row, col))
    fx.copy(load, regs, dst)


@flyc.jit
def _launch_reduce_impl(
    parts,
    ids,
    out,
    E: fx.Constexpr,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    WIDTH: fx.Constexpr,
    stream: fx.Stream,
):
    _reduce_impl(parts, ids, out, E, H, TOP, WIDTH).launch(
        grid=(fx.get_scalar(out.shape[0]) * (H // (32 * WIDTH)), 1, 1),
        block=(32, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _finish_impl(
    parts: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    E: fx.Constexpr,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    STYLE: fx.Constexpr,
):
    WIDTH, NT, BUFFER = STYLE
    VEC = H // WIDTH
    wave = fx.block_idx.x * (NT // WAVE) + fx.thread_idx.x // WAVE
    row = wave // (VEC // WAVE)
    col = wave % (VEC // WAVE) * WAVE + fx.thread_idx.x % WAVE
    total = fx.make_rmem_tensor(WIDTH, fx.Float32)
    total.fill(0)
    if fx.const_expr(BUFFER):
        v = fx.rocdl.make_buffer_tensor(parts, max_size=False)
        target = fx.rocdl.make_buffer_tensor(out, max_size=False)
        load = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(0)
            if WIDTH == 8
            else fx.rocdl.BufferCopy64b(0)
            if WIDTH == 4
            else fx.rocdl.BufferCopy32b(0),
            fx.BFloat16,
        )
    else:
        v, target = parts, out
        load = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 16), fx.BFloat16)
    inputs = fx.flat_divide(v, (1, WIDTH))
    outputs = fx.flat_divide(target, (1, WIDTH))
    regs = fx.make_rmem_tensor(WIDTH, fx.BFloat16)
    # Every route has allocated storage. Read at fixed offsets, then
    # mask invalid slots before adding so even uninitialized NaNs are safe.
    if row < fx.get_scalar(out.shape[0]):
        for slot in fx.range_constexpr(TOP):
            route = row * TOP + slot
            expert = ids[route]
            fx.copy(load, fx.slice(inputs, (0, None, route, col)), regs)
            live = (expert >= 0) & (expert < E)
            for j in fx.range_constexpr(WIDTH):
                total[j] = total[j] + live.select(regs[j].to(fx.Float32), fx.Float32(0))
        for j in fx.range_constexpr(WIDTH):
            regs[j] = total[j].to(fx.BFloat16)
        fx.copy(load, regs, fx.slice(outputs, (0, None, row, col)))


@flyc.jit
def _launch_finish_impl(
    parts,
    ids,
    out,
    E: fx.Constexpr,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    STYLE: fx.Constexpr,
    stream: fx.Stream,
):
    WIDTH, NT, _ = STYLE
    _finish_impl(parts, ids, out, E, H, TOP, STYLE).launch(
        grid=(fx.ceildiv(fx.get_scalar(out.shape[0]) * (H // WIDTH), NT), 1, 1),
        block=(NT, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _encode_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
):
    NT, SHUFFLE, WIDE = STYLE
    # Map a whole row to one or several waves. Each lane owns K8 groups.
    row, tid = fx.block_idx.x, fx.thread_idx.x
    wave, lane = tid // WAVE, tid % WAVE
    REPS = (K // 8 + NT - 1) // NT
    WAVES = NT // WAVE
    src = fx.flat_divide(x, (1, 8))
    dst = fx.flat_divide(codes, (1, 8))
    regs = fx.make_rmem_tensor(REPS * 8, fx.BFloat16)
    regs.fill(0)
    chunks = fx.flat_divide(regs, (8,))
    read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    write = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN)
    peak = fx.Float32(0)
    for rep in fx.range_constexpr(REPS):
        group = tid + rep * NT
        if group < K // 8:
            fx.copy(
                read,
                fx.slice(src, (0, None, row, group)),
                fx.slice(chunks, (None, rep)),
            )
        for j in fx.range_constexpr(8):
            peak = fx.maximumf(peak, fx.absf(regs[8 * rep + j].to(fx.Float32)))
    peak = _wave_max(peak)
    if fx.const_expr(WAVES > 1):
        shared = (
            fx.SharedAllocator()
            .allocate(fx.Array[fx.Float32, WAVES, 16])
            .peek()
            .view(fx.make_layout(WAVES, 1))
        )
        if lane == 0:
            shared[wave] = peak
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        if fx.const_expr(not SHUFFLE):
            peak = shared[0]
            for j in fx.range_constexpr(1, WAVES):
                peak = fx.maximumf(peak, shared[j])
        else:
            idx = fx.min(lane % (1 << (WAVES - 1).bit_length()), fx.Int32(WAVES - 1))
            peak = shared[idx]
            for bit in fx.range_constexpr((WAVES - 1).bit_length()):
                peak = fx.maximumf(peak, fx.shuffle_xor(peak, 1 << bit, WAVE))
    scale = (peak == 0.0).select(fx.Float32(1.0), peak * (1.0 / 448.0))
    if tid == 0:
        scales[row] = scale
    inv = 1.0 / scale
    for rep in fx.range_constexpr(REPS):
        group = tid + rep * NT
        if group < K // 8:
            result = fx.make_rmem_tensor(2, fx.Uint32)
            for parity in fx.range_constexpr(2):
                base = rep * 8 + parity
                result[parity] = _pack_fp8(
                    regs[base].to(fx.Float32) * inv,
                    regs[base + 2].to(fx.Float32) * inv,
                    regs[base + 4].to(fx.Float32) * inv,
                    regs[base + 6].to(fx.Float32) * inv,
                )
            out = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
            out.store(result.load().bitcast(fx.Float8E4M3FN))
            dest = group // 8 * 8 + group % 2 * 4 + group % 8 // 2 if WIDE else group
            fx.copy(write, out, fx.slice(dst, (0, None, row, dest)))


@flyc.jit
def _launch_encode_impl(
    x, codes, scales, K: fx.Constexpr, STYLE: fx.Constexpr, stream: fx.Stream
):
    NT, _, _ = STYLE
    _encode_impl(x, codes, scales, K, STYLE).launch(
        grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream
    )


def _dot4(left, right, acc):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.dot4.f32.fp8.fp8",
            [fx.Uint32(left).ir_value(), right.ir_value(), acc.ir_value()],
            [],
            [],
        )
    )


def _dot_add(values, sub):
    for bit in fx.range_constexpr(sub.bit_length() - 1):
        values = values + fx.shuffle_xor(values, 1 << bit, WAVE)
    return values


@flyc.kernel
def _dot_impl(
    a: fx.Tensor,
    scale_a: fx.Tensor,
    w: fx.Tensor,
    scales: fx.Tensor,
    factors: fx.Tensor,
    order: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    weights: fx.Tensor,
    out: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    E: fx.Constexpr,
):
    # SUB lanes cooperate on a channel. STEPS counts K16 groups
    # per lane. Only the first lane writes the reduced value.
    BM, STEPS, SUB, STRIP = LAYOUT
    PAIR = ACT != DOWN
    COLS = 2 if PAIR else 1
    PER_WAVE = WAVE // SUB
    PANELS = N // PER_WAVE
    lane = fx.thread_idx.x
    limb = lane % SUB
    if fx.const_expr(STRIP > 0):
        r = fx.get_scalar(order.shape)
        span = min(STRIP, PANELS & -PANELS)
        part = fx.block_idx.x // span
        tile = part % r
        panel = part // r * span + fx.block_idx.x % span
    else:
        tile = fx.block_idx.x // PANELS
        panel = fx.block_idx.x % PANELS
    channel = panel * PER_WAVE + lane // SUB

    def project(expert, first, rows, out):
        factor = factors[expert]
        a_words = fx.flat_divide(a, (1, 16))
        b_words = fx.flat_divide(w, (1, 1, STEPS * 8))
        s_words = fx.flat_divide(scales, (1, 1, STEPS))
        load_a = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float8E4M3FN)
        load_w = fx.make_copy_atom(fx.UniversalCopy(128 if STEPS > 1 else 64), fx.Uint8)
        load_s = fx.make_copy_atom(fx.UniversalCopy(STEPS * 8), fx.Uint8)
        acc = fx.make_rmem_tensor(BM * COLS, fx.Float32)
        acc.fill(0)
        indices = fx.make_rmem_tensor(BM, fx.Int32)
        for row in fx.range_constexpr(BM):
            position = first + fx.min(fx.Int32(row), rows - 1)
            if fx.const_expr(PAIR):
                route = position
                indices[row] = route // TOP
            else:
                indices[row] = position
        for chunk in range(K // (16 * STEPS * SUB)):
            offset = chunk * SUB + limb
            inputs = fx.make_rmem_tensor(BM * STEPS * 4, fx.Uint32)
            for row in fx.range_constexpr(BM):
                for step in fx.range_constexpr(STEPS):
                    src = fx.slice(
                        a_words, (0, None, indices[row], offset * STEPS + step)
                    )
                    av = fx.make_rmem_tensor(16, fx.Float8E4M3FN)
                    fx.copy(load_a, src, av)
                    abits = av.load().bitcast(fx.Uint32)
                    for q in fx.range_constexpr(4):
                        inputs[(row * STEPS + step) * 4 + q] = abits[q]
            for col in fx.range_constexpr(COLS):
                n = channel + col * N
                loc = (0, 0, None, expert, n, offset)
                bytes_w = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
                bytes_s = fx.make_rmem_tensor(STEPS, fx.Uint8)
                fx.copy(load_w, fx.slice(b_words, loc), bytes_w)
                fx.copy(load_s, fx.slice(s_words, loc), bytes_s)
                words = bytes_w.load().bitcast(fx.Uint32)
                for step in fx.range_constexpr(STEPS):
                    w0, w1 = _lookup(fx.Uint32(words[step * 2]))
                    w2, w3 = _lookup(fx.Uint32(words[step * 2 + 1]))
                    scale = _scale_value(bytes_s[step].to(fx.Int32))
                    for row in fx.range_constexpr(BM):
                        start = (row * STEPS + step) * 4
                        p = _dot4(inputs[start], w0, fx.Float32(0))
                        p = _dot4(inputs[start + 1], w1, p)
                        p = _dot4(inputs[start + 2], w2, p)
                        p = _dot4(inputs[start + 3], w3, p)
                        index = col * BM + row
                        acc[index] = _fma(p, scale, acc[index])
        for row in fx.range_constexpr(BM):
            value = _dot_add(acc[row], SUB)
            if fx.const_expr(PAIR):
                up = _dot_add(acc[BM + row], SUB)
            if (limb == 0) & (row < rows):
                pos = first + row
                a_scale = scale_a[indices[row]]
                if fx.const_expr(PAIR):
                    g = value * factor * a_scale
                    u = up * factor * a_scale
                    out[pos, channel] = _activate_and_mul(g, u, ACT)
                else:
                    route = pos
                    out[route, channel] = (
                        value * factor * a_scale * weights[route]
                    ).to(fx.BFloat16)

    expert = order[tile]
    if (expert >= 0) & (expert < E):
        project(expert, tile, fx.Int32(1), out)


@flyc.jit
def _launch_dot_impl(
    a,
    scale_a,
    w,
    scales,
    factors,
    order,
    tiles,
    total,
    weights,
    out,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    E: fx.Constexpr,
    stream: fx.Stream,
):
    height = fx.get_scalar(order.shape)
    panels = N // (WAVE // LAYOUT[2])
    _dot_impl(
        a,
        scale_a,
        w,
        scales,
        factors,
        order,
        tiles,
        total,
        weights,
        out,
        N,
        K,
        TOP,
        ACT,
        LAYOUT,
        E,
    ).launch(grid=(height * panels, 1, 1), block=(32, 1, 1), stream=stream)


# Direct dots can convert the input row and consume it in one pass.


@flyc.kernel
def _native_impl(
    a: fx.Tensor,
    w: fx.Tensor,
    scales: fx.Tensor,
    factors: fx.Tensor,
    ids: fx.Tensor,
    weights: fx.Tensor,
    out: fx.Tensor,
    other: fx.Tensor,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
):
    (
        VEC,
        SUB,
        BUFFER,
        STRIP,
        COMPACT,
        MULT,
        SHORT,
        INTERLEAVE,
        WPOL,
        GRID,
        BARRIER,
        NEXT,
        EARLY,
        RANGES,
    ) = LAYOUT
    PAIR = ACT != DOWN
    COLS = MULT * (2 if PAIR else 1)
    # SUB consecutive lanes own a channel. A down group also
    # covers every slot of the token before it writes the BF16 sum.
    GROUP = WAVE // SUB
    SLOTS = (
        1
        if PAIR
        else (TOP + GROUP - 1) // GROUP * GROUP
        if COMPACT
        else 1 << (TOP - 1).bit_length()
    )
    WIDTH = SUB * SLOTS
    CHANNELS = max(1, WAVE // WIDTH)
    WAVES = max(1, WIDTH // WAVE)
    ACTIVE = min(GROUP, SLOTS)
    GROUPS = K // (16 * VEC)
    STEPS = (GROUPS + SUB - 1) // SUB
    ITEMS = STEPS * VEC
    thread = fx.thread_idx.x
    tid = thread % (WAVE * WAVES)
    lane = tid % WAVE
    # TODO 1. Find the lane within this channel’s K subgroup.
    limb = None
    if limb is None:
        raise NotImplementedError("Fill in limb.")
    slot = tid // SUB % SLOTS
    BASE = N // MULT
    work = fx.block_idx.x * 1 + thread // (WAVE * WAVES)
    if fx.const_expr(GRID):
        row = fx.block_idx.y
        channel = work * CHANNELS + tid // WIDTH
    elif fx.const_expr(STRIP > 0):
        R = fx.get_scalar(ids.shape)
        span = min(STRIP, BASE // CHANNELS & -(BASE // CHANNELS))
        part = work // span
        row = part % R
        channel = (part // R * span + work % span) * CHANNELS + tid // WIDTH
    else:
        row = work // (BASE // CHANNELS)
        channel = work % (BASE // CHANNELS) * CHANNELS + tid // WIDTH
    route = row if PAIR else row * TOP + fx.min(slot, fx.Int32(TOP - 1))
    token = row // TOP if PAIR else route
    index = ids[route]
    valid = (index >= 0) & (index < E) & (slot < TOP)
    expert = valid.select(index, fx.Int32(0))
    factor = factors[expert]
    coeff = weights[route]

    def prefetch():
        WIDTH_B = K * N // 2
        source = fx.make_view(
            fx.get_iter(other), fx.make_layout((E, WIDTH_B), (WIDTH_B, 1))
        )
        vector = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(source, max_size=False), (1, 16)
        )
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Uint8)
        CHUNKS = WIDTH_B // 16
        START = CHUNKS // RANGES
        LIMIT = min(CHUNKS, 256 << NEXT - 1)
        WAVE_COUNT = BASE * SUB
        for j in fx.range_constexpr((LIMIT + WAVE_COUNT - 1) // WAVE_COUNT):
            rank = j * WAVE_COUNT + channel * SUB + limb
            live = True if WAVE_COUNT * (j + 1) <= LIMIT else rank < LIMIT
            if live:
                loc = rank // (LIMIT // RANGES) * START + rank % (LIMIT // RANGES)
                reg = fx.make_rmem_tensor(16, fx.Uint8)
                fx.copy(atom, fx.slice(vector, (0, None, expert, loc)), reg)
                v = reg.load().bitcast(fx.Uint32)
                llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True)

    if fx.const_expr(NEXT and EARLY):
        prefetch()
    av = fx.flat_divide(a, (1, 16))
    read_a = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    if fx.const_expr(BUFFER):
        bv = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(w, max_size=False), (1, 1, 8 * VEC)
        )
        sv = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, VEC)
        )
        read_w = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(WPOL) if VEC > 1 else fx.rocdl.BufferCopy64b(WPOL),
            fx.Uint8,
        )
        read_s = fx.make_copy_atom(
            fx.rocdl.BufferCopy8b(0)
            if VEC == 1
            else fx.rocdl.BufferCopy16b(0)
            if VEC == 2
            else fx.rocdl.BufferCopy32b(0),
            fx.Uint8,
        )
    else:
        bv = fx.flat_divide(w, (1, 1, 8 * VEC))
        sv = fx.flat_divide(scales, (1, 1, VEC))
        read_w = fx.make_copy_atom(fx.UniversalCopy(128 if VEC > 1 else 64), fx.Uint8)
        read_s = fx.make_copy_atom(fx.UniversalCopy(8 * VEC), fx.Uint8)

    def output_col(num):
        return channel * MULT + num if INTERLEAVE else channel + BASE * num

    a_reg = fx.make_rmem_tensor(ITEMS * 16, fx.BFloat16)
    reg = fx.flat_divide(a_reg, (16,))
    top = fx.Float32(0)
    packed = fx.Uint32(0)
    for chunk in fx.range_constexpr(STEPS):
        loc = chunk * SUB + limb
        safe = fx.min(loc, fx.Int32(GROUPS - 1))
        for j in fx.range_constexpr(VEC):
            item = chunk * VEC + j
            fx.copy(
                read_a,
                fx.slice(av, (0, None, token, safe * VEC + j)),
                fx.slice(reg, (None, item)),
            )
            if fx.const_expr(SHORT):
                # With sign bits removed, finite BF16 values are ordered
                # like unsigned integers. Compare both halves at once.
                words = a_reg.load().bitcast(fx.Uint32)
                for q in fx.range_constexpr(8):
                    val = fx.Uint32(words[item * 8 + q]) & 2147450879
                    packed = fx.Uint32(
                        llvm.inline_asm(
                            fx.Uint32.ir_type,
                            [packed.ir_value(), val.ir_value()],
                            "v_pk_max_u16 $0, $1, $2",
                            "=v,v,v",
                            has_side_effects=False,
                        )
                    )
            else:
                for q in fx.range_constexpr(16):
                    top = fx.maximumf(top, fx.absf(a_reg[item * 16 + q].to(fx.Float32)))
    if fx.const_expr(SHORT):
        peak = fx.make_rmem_tensor(1, fx.Uint32)
        peak[0] = packed
        pair = fx.make_rmem_tensor(2, fx.BFloat16)
        pair.store(peak.load().bitcast(fx.BFloat16))
        top = fx.maximumf(pair[0].to(fx.Float32), pair[1].to(fx.Float32))
    # Padded lanes repeat an actual input for the max. Their
    # contribution to the dot is zero through the masked inverse.
    for bit in fx.range_constexpr(SUB.bit_length() - 1):
        top = fx.maximumf(top, fx.shuffle_xor(top, 1 << bit, WAVE))
    scale = (top == 0.0).select(fx.Float32(1.0), top * (1.0 / 448.0))
    inverse = 1.0 / scale
    acc = fx.make_rmem_tensor(COLS, fx.Float32)
    acc.fill(0)
    for chunk in fx.range_constexpr(STEPS):
        loc = chunk * SUB + limb
        safe = fx.min(loc, fx.Int32(GROUPS - 1))
        inputs = fx.make_rmem_tensor(4 * VEC, fx.Uint32)
        inv = (loc < GROUPS).select(inverse, fx.Float32(0))
        for j in fx.range_constexpr(VEC):
            item = chunk * VEC + j
            for q in fx.range_constexpr(4):
                first = item * 16 + q // 2 * 8 + q % 2
                inputs[4 * j + q] = _pack_fp8(
                    a_reg[first].to(fx.Float32) * inv,
                    a_reg[first + 2].to(fx.Float32) * inv,
                    a_reg[first + 4].to(fx.Float32) * inv,
                    a_reg[first + 6].to(fx.Float32) * inv,
                )
        for col in fx.range_constexpr(COLS):
            where = (
                0,
                0,
                None,
                expert,
                output_col(col % MULT) + N * (col // MULT),
                safe,
            )
            b = fx.make_rmem_tensor(8 * VEC, fx.Uint8)
            s = fx.make_rmem_tensor(VEC, fx.Uint8)
            fx.copy(read_w, fx.slice(bv, where), b)
            fx.copy(read_s, fx.slice(sv, where), s)
            words = b.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(VEC):
                w0, w1 = _lookup(fx.Uint32(words[2 * j]))
                w2, w3 = _lookup(fx.Uint32(words[2 * j + 1]))
                value = _dot4(inputs[4 * j], w0, fx.Float32(0))
                value = _dot4(inputs[4 * j + 1], w1, value)
                value = _dot4(inputs[4 * j + 2], w2, value)
                value = _dot4(inputs[4 * j + 3], w3, value)
                acc[col] = _fma(value, _scale_value(s[j].to(fx.Int32)), acc[col])
    if fx.const_expr(NEXT and (not EARLY)):
        prefetch()
    totals = fx.make_rmem_tensor(MULT, fx.Float32)
    for c in fx.range_constexpr(MULT):
        dot = _dot_add(acc[c], SUB)
        if fx.const_expr(PAIR):
            up = _dot_add(acc[c + MULT], SUB)
            if limb == 0:
                out[route, output_col(c)] = _activate_and_mul(
                    dot * factor * scale, up * factor * scale, ACT
                )
        else:
            # Match the separate down store, including BF16 rounding.
            answer = (dot * factor * scale * coeff).to(fx.BFloat16).to(fx.Float32)
            total = valid.select(answer, fx.Float32(0))
            for bit in fx.range_constexpr(ACTIVE.bit_length() - 1):
                total = total + fx.shuffle_xor(total, SUB << bit, WAVE)
            totals[c] = total
    if fx.const_expr(not PAIR):
        if fx.const_expr(WAVES > 1):
            tmp = (
                fx.SharedAllocator()
                .allocate(fx.Array[fx.Float32, WAVES * MULT, 16])
                .peek()
                .view(fx.make_layout(WAVES * MULT, 1))
            )
            if lane == 0:
                for c in fx.range_constexpr(MULT):
                    tmp[tid // WAVE * MULT + c] = totals[c]
            if fx.const_expr(BARRIER):
                spaces = ir.ArrayAttr.get(
                    [ir.Attribute.parse("#gpu.address_space<workgroup>")]
                )
                fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
            else:
                fx.barrier()
            if tid == 0:
                for wave in fx.range_constexpr(1, WAVES):
                    for c in fx.range_constexpr(MULT):
                        totals[c] = totals[c] + tmp[wave * MULT + c]
        if tid % WIDTH == 0:
            for c in fx.range_constexpr(MULT):
                out[row, output_col(c)] = totals[c].to(fx.BFloat16)


@flyc.jit
def _launch_native_impl(
    a,
    w,
    scales,
    factors,
    ids,
    weights,
    out,
    other,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB, _, _, COMPACT, MULT, _, _, _, GRID, _, _, _, _ = LAYOUT
    PAIR = ACT != DOWN
    GROUP = WAVE // SUB
    SLOTS = (
        1
        if PAIR
        else (TOP + GROUP - 1) // GROUP * GROUP
        if COMPACT
        else 1 << (TOP - 1).bit_length()
    )
    WIDTH = SUB * SLOTS
    X = N // max(1, WAVE // WIDTH) // 1 // MULT
    R = fx.get_scalar(out.shape[0])
    _native_impl(
        a, w, scales, factors, ids, weights, out, other, E, N, K, TOP, ACT, LAYOUT
    ).launch(
        grid=(X, R, 1) if GRID else (R * X, 1, 1),
        block=(max(WAVE, WIDTH) * 1, 1, 1),
        stream=stream,
    )


# Measured layouts for each full call. Use the same label for both projections.

_FIRST, _LAST = 1, 16
_MODELS = {
    (2048, 256, 512, 8): "Qwen4",
    (2048, 128, 768, 8): "Qwen3",
    (2560, 512, 640, 10): "Qwen3.8",
    (2304, 128, 1152, 8): "Inkling",
    (2816, 128, 704, 8): "Gemma4",
}


class _Native(NamedTuple):
    """Convert BF16 activations and compute one or more output channels per subgroup."""

    vec: int
    lanes: int
    buffer: bool = False
    strip: int = 0
    compact: bool = False
    channels: int = 1
    packed_peak: bool = False
    adjacent: bool = False
    weight_policy: int = 0
    grid_2d: bool = False
    local_fence: bool = False
    prefix: int = 0
    early_read: bool = False
    ranges: int = 1


# Measure a whole graph, including both dynamic conversions and reduction.
# Direct and grouped dots use (rows, K16 groups, lanes, strip).
# A wave layout contains (rows, K16 groups, load method, waves).
# The third entry holds both encodings, the final sum and the worklist launch.
# None selects the standard conversion or a stage already fused in the dot.
# fmt: off
_PRESETS = {
    # Qwen4
    "Qwen4-m1": (
        ("quant_dot", _Native(1, 32, buffer=True, channels=2, weight_policy=3, grid_2d=True)),
        ("quant_sum", _Native(
            1, 16, buffer=True, channels=2, weight_policy=3, grid_2d=True, local_fence=True
        )),
        (None, None, None, None),
    ),
    "Qwen4-m2": (
        ("quant_dot", _Native(1, 32, buffer=True, channels=2, weight_policy=3, grid_2d=True)),
        ("quant_sum", _Native(
            1, 16, buffer=True, channels=2, weight_policy=3, grid_2d=True, local_fence=True
        )),
        (None, None, None, None),
    ),
    "Qwen4-m4": (
        ("quant_dot", _Native(2, 32, buffer=True, channels=2, weight_policy=3)),
        ("quant_sum", _Native(2, 16, buffer=True, channels=2, weight_policy=3)),
        (None, None, None, None),
    ),
    "Qwen4-m8": (
        ("quant_dot", _Native(1, 32, buffer=True, strip=32, weight_policy=3)),
        ("quant_sum", _Native(2, 16, buffer=True, channels=2, weight_policy=3)),
        (None, None, None, None),
    ),
    "Qwen4-m16": (
        ("quant_dot", _Native(1, 32, strip=32)),
        ("quant_sum", _Native(2, 16, channels=2)),
        (None, None, None, None),
    ),
    # Qwen3
    "Qwen3-m1": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, weight_policy=1
        )),
        ("quant_sum", _Native(1, 16, buffer=True, weight_policy=3)),
        (None, None, None, None),
    ),
    "Qwen3-m2": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, weight_policy=1
        )),
        ("quant_sum", _Native(1, 16, buffer=True, weight_policy=3)),
        (None, None, None, None),
    ),
    "Qwen3-m4": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, weight_policy=1
        )),
        ("quant_sum", _Native(1, 16, buffer=True, weight_policy=3)),
        (None, None, None, None),
    ),
    "Qwen3-m8": (
        ("dot", (1, 8, 16, 4)),
        ("quant_sum", _Native(1, 8)),
        ((256, True, False), None, None, None),
    ),
    "Qwen3-m16": (
        ("dot", (1, 4, 32, 16)),
        ("dot", (1, 2, 8, 16)),
        ((256, True, False), (96, False, False), (2, 32, True), None),
    ),
    # Qwen3.8
    "Qwen3.8-m1": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3,
            prefix=5, early_read=True, ranges=2
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, compact=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Qwen3.8-m2": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3,
            prefix=5, early_read=True, ranges=2
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, compact=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Qwen3.8-m4": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3,
            prefix=5, early_read=True, ranges=2
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, compact=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Qwen3.8-m8": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, adjacent=True, weight_policy=3
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, compact=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Qwen3.8-m16": (
        ("dot", (1, 8, 4, 128)),
        ("dot", (1, 1, 8, 64)),
        (None, (96, True, False), (1, 64, False), None),
    ),
    # Inkling
    "Inkling-m1": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3
        )),
        ("quant_sum", _Native(2, 16, buffer=True, weight_policy=3)),
        (None, None, None, None),
    ),
    "Inkling-m2": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3
        )),
        ("quant_sum", _Native(
            2, 16, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Inkling-m4": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=5
        )),
        ("quant_sum", _Native(
            2, 16, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Inkling-m8": (
        ("quant_dot", _Native(
            1, 32, buffer=True, strip=8, packed_peak=True, weight_policy=3
        )),
        ("quant_sum", _Native(
            2, 16, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Inkling-m16": (
        ("quant_dot", _Native(1, 32, strip=8)),
        ("dot", (1, 1, 8, 128)),
        (None, (160, True, False), (2, 32, True), None),
    ),
    # Gemma4
    "Gemma4-m1": (
        ("quant_dot", _Native(2, 32, buffer=True, packed_peak=True, weight_policy=3)),
        ("quant_sum", _Native(1, 16, buffer=True, weight_policy=3)),
        (None, None, None, None),
    ),
    "Gemma4-m2": (
        ("quant_dot", _Native(2, 32, buffer=True, packed_peak=True, weight_policy=1)),
        ("quant_sum", _Native(
            1, 16, buffer=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Gemma4-m4": (
        ("quant_dot", _Native(
            2, 32, buffer=True, strip=8, packed_peak=True, weight_policy=3
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Gemma4-m8": (
        ("quant_dot", _Native(
            2, 32, buffer=True, strip=8, packed_peak=True, weight_policy=3
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Gemma4-m16": (
        ("quant_dot", _Native(1, 32, strip=8, packed_peak=True)),
        ("quant_sum", _Native(1, 16, buffer=True, channels=2, adjacent=True)),
        (None, None, None, None),
    ),
}
# fmt: on


def _generic(t, h, e, i, top):
    def groups(k):
        chunks = k // 16
        return min(32, chunks & -chunks)

    if max(h, i) <= 512:
        return (
            ("quant_dot", _Native(1, groups(h))),
            ("quant_sum", _Native(1, groups(i))),
            (None, None, None, None),
        )
    return (
        ("dot", (1, 1, groups(h), 0)),
        ("dot", (1, 1, groups(i), 0)),
        (None, None, (min(8, (h & -h) // 32), 0, False), None),
    )


def _bucket(tokens, first, last):
    """Nearest measured size in log2 space. Clamp at either end."""
    if tokens <= first:
        return first
    if tokens >= last:
        return last
    lower = 1 << (tokens.bit_length() - 1)
    return 2 * lower if tokens * tokens >= 2 * lower * lower else lower


def select_config(tokens, hidden, experts, intermediate, top_k):
    """Return a measured preset name using only host-side tensor sizes."""
    _check_shape(tokens, hidden, experts, intermediate, top_k)
    model = _MODELS.get((hidden, experts, intermediate, top_k))
    if model is None:
        return "generic"
    size = _bucket(tokens, _FIRST, _LAST)
    return f"{model}-m{size}"


def _preset(shape):
    name = select_config(*shape)
    return _generic(*shape) if name == "generic" else _PRESETS[name]


def _workspace_spec(shape):
    """Return (name, shape, dtype) for reusable device scratch."""
    t, h, _, i, top = shape
    r = t * top
    (gate, _), (down, _), _ = _preset(shape)
    spec = [("mid", (r, i), torch.bfloat16)]
    if gate != "quant_dot":
        spec.extend([("x8", (t, h), torch.float8_e4m3fn), ("sx", (t,), torch.float32)])
    if down != "quant_sum":
        spec.extend(
            [("mid8", (r, i), torch.float8_e4m3fn), ("sm", (r,), torch.float32)]
        )
    if down not in ("quant_sum", "dot_sum"):
        spec.append(("parts", (r, h), torch.bfloat16))
    return spec


def _convert(x, codes, scales, k, encoding, stream):
    if encoding is None:
        _launch_quantize_impl(x, codes, scales, k, stream)
    else:
        _launch_encode_impl(x, codes, scales, k, encoding, stream)


def _project(
    stage,
    x,
    sx,
    w,
    s,
    factors,
    order,
    tiles,
    total,
    weights,
    out,
    n,
    k,
    top,
    act,
    e,
    stream,
):
    kind, layout = stage
    operands = (
        x,
        sx,
        w,
        s,
        factors,
        order,
        tiles,
        total,
        weights,
        out,
        n,
        k,
        top,
        act,
        tuple(layout),
    )
    if kind == "dot":
        _launch_dot_impl(*operands, e, stream)
    else:
        raise ValueError(f"Unknown projection {kind}")


def moe_nvfp4(
    x,
    w1,
    w2,
    s1,
    s2,
    g1,
    g2,
    topk_weights,
    topk_ids,
    *,
    out=None,
    workspace=None,
    activation="silu",
):
    """Compute a BF16 layer from resident NVFP4 checkpoints and route slots.

    x has shape [tokens, H]. The packed bytes w1 and w2 have shapes
    [experts, 2*I, H/2] and [experts, H, I/2]. Each scale in s1 or s2
    covers 16 input channels. The factors g1 and g2 have one value per
    expert. Router coefficients and IDs both have shape [tokens, slots].

    Each valid slot contributes once, even for repeated IDs. Invalid IDs
    contribute zero. Supply out and the buffers from _workspace_spec to
    reuse storage. Keep all buffers alive when replaying a captured graph.
    """
    supplied = out is not None
    if isinstance(s1, torch.Tensor) and s1.dtype == torch.float8_e4m3fn:
        s1 = s1.view(torch.uint8)
    if isinstance(s2, torch.Tensor) and s2.dtype == torch.float8_e4m3fn:
        s2 = s2.view(torch.uint8)
    out, shape, workspace, buffers = prepare(
        x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, workspace
    )
    t, h, e, i, top = shape
    act = _gate_activation(activation)
    gate, down, (before, between, reduction, _) = _preset(shape)
    if t == 0:
        return out
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream())
        storage = scratch(_workspace_spec(shape), x.device, workspace, buffers)
        for name, tensor in buffers.items():
            if tensor.data_ptr() % 16:
                raise ValueError(f"{name} must be 16-byte aligned")
        mid = storage["mid"]
        order = gt = dt = total = ids
        if gate[0] == "quant_dot":
            _launch_native_impl(
                x,
                w1,
                s1,
                g1,
                ids,
                weights,
                mid,
                w2,
                e,
                i,
                h,
                top,
                act,
                tuple(gate[1]),
                stream,
            )
        else:
            a, sa = storage["x8"], storage["sx"]
            _convert(x, a, sa, h, before, stream)
            _project(
                gate,
                a,
                sa,
                w1,
                s1,
                g1,
                order,
                gt,
                total,
                weights,
                mid,
                i,
                h,
                top,
                act,
                e,
                stream,
            )

        if down[0] == "quant_sum":
            _launch_native_impl(
                mid,
                w2,
                s2,
                g2,
                ids,
                weights,
                out,
                w1,
                e,
                h,
                i,
                top,
                DOWN,
                tuple(down[1]),
                stream,
            )
        else:
            b, sb = storage["mid8"], storage["sm"]
            _convert(mid, b, sb, i, between, stream)
            parts = storage["parts"]
            _project(
                down,
                b,
                sb,
                w2,
                s2,
                g2,
                order,
                dt,
                total,
                weights,
                parts,
                h,
                i,
                top,
                DOWN,
                e,
                stream,
            )
            width, threads, _ = reduction
            if threads:
                _launch_finish_impl(parts, ids, out, e, h, top, reduction, stream)
            else:
                _launch_reduce_impl(parts, ids, out, e, h, top, width, stream)
    if supplied:
        torch.autograd.graph.increment_version(out)
    return out


def solve():
    args = make_inputs(3, 256, 4, 128, 2)
    args[-1][:-1, 0] = 1
    args[-1][-1, :] = -1
    args[-1][1, 1] = 4
    args[0][0] = 0
    out = torch.empty_like(args[0])
    for activation in ("silu", "gelu_tanh", ("situ", 7.0, 7.0)):
        expected = reference(*args, activation=activation)
        result = moe_nvfp4(*args, out=out, activation=activation)
        assert result is out
        torch.testing.assert_close(out, expected, atol=0.008, rtol=0.018)
        assert (out[-1] == 0).all() and (out[0] == 0).all()
    return "Checked both W8A8 projections, a zero token and invalid slots."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
