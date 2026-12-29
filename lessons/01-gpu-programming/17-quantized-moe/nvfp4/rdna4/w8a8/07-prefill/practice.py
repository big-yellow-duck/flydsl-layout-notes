# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 4 · Reuse expert weights across many rows of a prompt.

Start with a gate tile in _panel_impl. Find the packed weights in fetch,
their expanded FP8 values in shared memory, then the independently scaled
K16 products in multiply. Only the live rows of one expert reach the output.
The prefill presets cover powers of two from 256 through 8192 tokens.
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
THREADS = 128
SCAN_THREADS = 256
SCAN_WAVES = SCAN_THREADS // WAVE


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


def tile_capacity(routes, experts, block_m):
    # sum(ceil(M_e/BM)) <= ceil(sum(M_e)/BM) + active_experts - 1.
    return max(0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1))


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
    WIDTH, NT, BUFFER, VARIANT, SORTED, STRIPE, ZIP = STYLE
    MODE = VARIANT
    POLICY = (0, 0, 0, 0, 2, 5, 1, 2, 0, 5)[MODE]
    VEC = H // WIDTH
    # Separate row and column grids require an exact multiple of NT vectors.
    if fx.const_expr(MODE in (2, 3, 9)):
        row = fx.block_idx.x if MODE == 3 else fx.block_idx.y
        group = fx.block_idx.y if MODE == 3 else fx.block_idx.x
        col = group * NT + fx.thread_idx.x
    else:
        wave = fx.block_idx.x * (NT // WAVE) + fx.thread_idx.x // WAVE
        row = wave // (VEC // WAVE)
        if fx.const_expr(MODE in (1, 7)):
            row = fx.Int32(
                llvm.call_intrinsic(
                    fx.Int32.ir_type,
                    "llvm.amdgcn.readfirstlane",
                    [row.ir_value()],
                    [],
                    [],
                )
            )
        col = wave % (VEC // WAVE) * WAVE + fx.thread_idx.x % WAVE
    total = fx.make_rmem_tensor(WIDTH, fx.Float32)
    total.fill(0)
    if fx.const_expr(BUFFER):
        v = fx.rocdl.make_buffer_tensor(parts, max_size=False)
        target = fx.rocdl.make_buffer_tensor(out, max_size=False)
        load = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(POLICY)
            if WIDTH == 8
            else fx.rocdl.BufferCopy64b(POLICY)
            if WIDTH == 4
            else fx.rocdl.BufferCopy32b(POLICY),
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
        if fx.const_expr(MODE >= 8):
            VP = 4 if TOP % 4 == 0 else 2 if TOP % 2 == 0 else 1
            index_regs = fx.make_rmem_tensor(TOP, fx.Int32)
            words = fx.flat_divide(index_regs, (VP,))
            packed = fx.flat_divide(ids, (VP,))
            read = fx.make_copy_atom(fx.UniversalCopy(VP * 32), fx.Int32)
            for j in fx.range_constexpr(TOP // VP):
                fx.copy(
                    read,
                    fx.slice(packed, (None, row * (TOP // VP) + j)),
                    fx.slice(words, (None, j)),
                )
        for slot in fx.range_constexpr(TOP):
            route = row * TOP + slot
            if fx.const_expr(MODE >= 8):
                index = index_regs[slot]
            else:
                index = ids[route]
            if fx.const_expr(SORTED):
                pos = (index >= 0).select(index, fx.Int32(0))
                live = index >= 0
            else:
                pos = route
                live = (index >= 0) & (index < E)
            if fx.const_expr(STRIPE):
                src = pos + (col // (STRIPE // WIDTH)) * fx.get_scalar(ids.shape)
                segment = col % (STRIPE // WIDTH)
            else:
                src, segment = pos, col
            fx.copy(load, fx.slice(inputs, (0, None, src, segment)), regs)
            for j in fx.range_constexpr(WIDTH):
                total[j] = total[j] + live.select(regs[j].to(fx.Float32), fx.Float32(0))
        if fx.const_expr(ZIP):
            width = WIDTH // 2
            dest = fx.flat_divide(out, (1, width))
            store = fx.make_copy_atom(fx.UniversalCopy(width * 16), fx.BFloat16)
            region = 32 // WIDTH
            base = col // region * (region * 2) + col % region
            for j in fx.range_constexpr(2):
                piece = fx.make_rmem_tensor(width, fx.BFloat16)
                for i in fx.range_constexpr(width):
                    piece[i] = total[2 * i + j].to(fx.BFloat16)
                fx.copy(store, piece, fx.slice(dest, (0, None, row, base + j * region)))
        else:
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
    WIDTH, NT, _, MODE, _, _, _ = STYLE
    VEC = H // WIDTH
    rows = fx.get_scalar(out.shape[0])
    if fx.const_expr(MODE == 3):
        grid = (rows, VEC // NT, 1)
    elif fx.const_expr(MODE in (2, 9)):
        grid = (VEC // NT, rows, 1)
    else:
        grid = (fx.ceildiv(rows * VEC, NT), 1, 1)
    _finish_impl(parts, ids, out, E, H, TOP, STYLE).launch(
        grid=grid, block=(NT, 1, 1), stream=stream
    )


@flyc.kernel
def _encode_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    order: fx.Tensor,
    weights: fx.Tensor,
    total: fx.Tensor,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    META: fx.Constexpr,
):
    NT, SHUFFLE, WIDE = STYLE[:3]
    # Route encoding can set separate buffer hints on BF16 reads and FP8 writes.
    READ_HINT = STYLE[3] if len(STYLE) == 5 else 0
    WRITE_HINT = STYLE[4] if len(STYLE) == 5 else 0
    # Map a whole row to one or several waves. Each lane owns K8 groups.
    row, tid = fx.block_idx.x, fx.thread_idx.x
    wave, lane = tid // WAVE, tid % WAVE
    REPS = (K // 8 + NT - 1) // NT
    WAVES = NT // WAVE
    if fx.const_expr(READ_HINT):
        src = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (1, 8))
        read = fx.make_copy_atom(fx.rocdl.BufferCopy128b(READ_HINT - 1), fx.BFloat16)
    else:
        src = fx.flat_divide(x, (1, 8))
        read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    if fx.const_expr(WRITE_HINT):
        write = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b(WRITE_HINT - 1), fx.Float8E4M3FN
        )
    else:
        write = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN)
    if fx.const_expr(WRITE_HINT):
        dst = fx.flat_divide(fx.rocdl.make_buffer_tensor(codes, max_size=False), (1, 8))
    else:
        dst = fx.flat_divide(codes, (1, 8))
    regs = fx.make_rmem_tensor(REPS * 8, fx.BFloat16)
    regs.fill(0)
    chunks = fx.flat_divide(regs, (8,))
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
    if fx.const_expr(META):
        # One 64-bit load in down reads the scale and the route coefficient.
        if (tid == 0) & (row < total[2]):
            refs = fx.flat_divide(scales, (2,))
            info = fx.make_rmem_tensor(2, fx.Float32)
            info[0] = scale
            info[1] = weights[order[row]]
            fx.copy(
                fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32),
                info,
                fx.slice(refs, (None, row)),
            )
    elif tid == 0:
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
    NT = STYLE[0]
    _encode_impl(x, codes, scales, x, x, x, K, STYLE, False).launch(
        grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream
    )


@flyc.jit
def _launch_metadata_impl(
    x,
    codes,
    scales,
    order,
    weights,
    total,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    stream: fx.Stream,
):
    NT = STYLE[0]
    _encode_impl(x, codes, scales, order, weights, total, K, STYLE, True).launch(
        grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream
    )


# Group route slots by expert and emit the gate/up and down descriptors.


@flyc.kernel
def _front_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    ids: fx.Tensor,
    order: fx.Tensor,
    gate: fx.Tensor,
    down: fx.Tensor,
    total: fx.Tensor,
    reverse: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    GM: fx.Constexpr,
    DM: fx.Constexpr,
    K: fx.Constexpr,
    FORMAT: fx.Constexpr,
    NT: fx.Constexpr,
    RETAIN: fx.Constexpr,
    MERGE: fx.Constexpr,
    INVERSE: fx.Constexpr,
):
    alloc = fx.SharedAllocator()

    def _front_token(x, codes, scales, K, NT, STYLE, row, tid):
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
                alloc.allocate(fx.Array[fx.Float32, WAVES, 16])
                .peek()
                .view(fx.make_layout(WAVES, 1))
            )
            if lane == 0:
                shared[wave] = peak
            spaces = ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            )
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
            if fx.const_expr(STYLE % 16 < 8):
                peak = shared[0]
                for j in fx.range_constexpr(1, WAVES):
                    peak = fx.maximumf(peak, shared[j])
            else:
                idx = fx.min(
                    lane % (1 << (WAVES - 1).bit_length()), fx.Int32(WAVES - 1)
                )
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
                dest = (
                    group // 8 * 8 + group % 2 * 4 + group % 8 // 2
                    if STYLE >= 16
                    else group
                )
                fx.copy(write, out, fx.slice(dst, (0, None, row, dest)))

    # This workgroup counts, scans and places up to 16384 routes.
    # The low and high 16-bit halves count tiles for the two projections.
    def _front_schedule(
        ids, order, gate, down, total, reverse, R, E, GM, DM, NT, RETAIN, INVERSE
    ):
        tid = fx.thread_idx.x
        wave, lane = tid // WAVE, tid % WAVE
        WAVES = (E + 31) // 32
        PADDED = WAVES * WAVE
        GROUPS = (R + NT - 1) // NT
        hist = (
            alloc.allocate(fx.Array[fx.Int32, PADDED, 16])
            .peek()
            .view(fx.make_layout(PADDED, 1))
        )
        ends = (
            alloc.allocate(fx.Array[fx.Int32, 2 * WAVES, 16])
            .peek()
            .view(fx.make_layout(2 * WAVES, 1))
        )
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

        def sync():
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

        def increment(index):
            return fx.atomic_add(
                fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
            )

        if tid < PADDED:
            hist[tid] = fx.Int32(0)
        sync()
        if fx.const_expr(RETAIN):
            selected = fx.make_rmem_tensor(GROUPS, fx.Int32)
            ranks = fx.make_rmem_tensor(GROUPS, fx.Int32)
            for group in fx.range_constexpr(GROUPS):
                route = group * NT + tid
                index = fx.Int32(-1)
                rank = fx.Int32(0)
                live = True if R % NT == 0 else route < R
                if live:
                    index = ids[route]
                    if (index >= 0) & (index < E):
                        rank = increment(index)
                selected[group] = index
                ranks[group] = rank
        else:
            for group in range(GROUPS):
                route = group * NT + tid
                if route < R:
                    index = ids[route]
                    if (index >= 0) & (index < E):
                        increment(index)
        sync()
        size = fx.Int32(0)
        ng = fx.Int32(0)
        nd = fx.Int32(0)
        rows = fx.Int32(0)
        tiles = fx.Int32(0)
        if tid < PADDED:
            size = hist[tid]
            ng = fx.ceildiv(size, GM)
            nd = fx.ceildiv(size, DM)
            rows = _wave_sum(size, lane)
            tiles = _wave_sum(ng + 65536 * nd, lane)
            if lane == 31:
                ends[wave] = rows
                ends[wave + WAVES] = tiles
        sync()

        def emit(view, start, first, count, num, height):
            for j in range(count):
                view[start + j, 0] = tid
                view[start + j, 1] = first + j * height
                view[start + j, 2] = fx.min(height, num - j * height)

        if tid < PADDED:
            for j in range(wave):
                rows = rows + ends[j]
                tiles = tiles + ends[j + WAVES]
            gates = tiles % 65536
            downs = tiles // 65536
            first = rows - size
            hist[tid] = first
            emit(gate, gates - ng, first, ng, size, GM)
            if fx.const_expr(GM != DM):
                emit(down, downs - nd, first, nd, size, DM)
            if tid == PADDED - 1:
                total[0] = gates
                total[1] = downs
                total[2] = rows
        sync()
        if fx.const_expr(RETAIN):
            for group in fx.range_constexpr(GROUPS):
                index = selected[group]
                route = group * NT + tid
                if (index >= 0) & (index < E):
                    pos = hist[index] + ranks[group]
                    order[pos] = route
                    if fx.const_expr(INVERSE):
                        reverse[route] = pos
                elif fx.const_expr(INVERSE):
                    if route < R:
                        reverse[route] = fx.Int32(-1)
        else:
            for group in range(GROUPS):
                route = group * NT + tid
                if route < R:
                    index = ids[route]
                    if (index >= 0) & (index < E):
                        pos = increment(index)
                        order[pos] = route
                        if fx.const_expr(INVERSE):
                            reverse[route] = pos
                    elif fx.const_expr(INVERSE):
                        reverse[route] = fx.Int32(-1)

    # Other workgroups can convert independent token rows at the same time.
    if fx.const_expr(MERGE):
        if fx.block_idx.x == 0:
            _front_schedule(
                ids,
                order,
                gate,
                down,
                total,
                reverse,
                R,
                E,
                GM,
                DM,
                NT,
                RETAIN,
                INVERSE,
            )
        else:
            _front_token(
                x, codes, scales, K, NT, FORMAT, fx.block_idx.x - 1, fx.thread_idx.x
            )
    else:
        _front_schedule(
            ids, order, gate, down, total, reverse, R, E, GM, DM, NT, RETAIN, INVERSE
        )


@flyc.jit
def _launch_front_impl(
    x,
    codes,
    scales,
    ids,
    order,
    gate,
    down,
    total,
    reverse,
    R: fx.Constexpr,
    E: fx.Constexpr,
    GM: fx.Constexpr,
    DM: fx.Constexpr,
    K: fx.Constexpr,
    FORMAT: fx.Constexpr,
    NT: fx.Constexpr,
    RETAIN: fx.Constexpr,
    MERGE: fx.Constexpr,
    INVERSE: fx.Constexpr,
    stream: fx.Stream,
):
    blocks = 1 + fx.get_scalar(x.shape[0]) if MERGE else 1
    _front_impl(
        x,
        codes,
        scales,
        ids,
        order,
        gate,
        down,
        total,
        reverse,
        R,
        E,
        GM,
        DM,
        K,
        FORMAT,
        NT,
        RETAIN,
        MERGE,
        INVERSE,
    ).launch(grid=(blocks, 1, 1), block=(NT, 1, 1), stream=stream)


@flyc.kernel
def _local_impl(
    ids: fx.Tensor,
    order: fx.Tensor,
    gate: fx.Tensor,
    down: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    GM: fx.Constexpr,
    DM: fx.Constexpr,
):
    tid = fx.thread_idx.x
    wave, lane = tid // WAVE, tid % WAVE
    WAVES = (E + 31) // 32
    PADDED = WAVES * WAVE
    alloc = fx.SharedAllocator()
    hist = (
        alloc.allocate(fx.Array[fx.Int32, PADDED, 16])
        .peek()
        .view(fx.make_layout(PADDED, 1))
    )
    ends = (
        alloc.allocate(fx.Array[fx.Int32, WAVES, 16])
        .peek()
        .view(fx.make_layout(WAVES, 1))
    )
    if tid < PADDED:
        hist[tid] = fx.Int32(0)
    fx.barrier()
    index, rank = fx.Int32(-1), fx.Int32(0)
    if tid < R:
        index = ids[tid]
        if (index >= 0) & (index < E):
            rank = fx.atomic_add(
                fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
            )
    fx.barrier()
    # At most 1024 routes and 1023 experts. Each tile has at least two
    # potential rows, so at most 1023 nonempty descriptors per projection.
    size, ng, nd, partial = fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)
    if tid < PADDED:
        size = hist[tid]
        ng = fx.ceildiv(size, GM)
        nd = fx.ceildiv(size, DM)
        partial = _wave_sum(size + ng * 2048 + nd * 2097152, lane)
        if lane == 31:
            ends[wave] = partial
    fx.barrier()

    def emit(tiles, base, first, count, size, height):
        for j in range(count):
            tiles[base + j, 0] = tid
            tiles[base + j, 1] = first + j * height
            tiles[base + j, 2] = fx.min(height, size - j * height)

    if tid < PADDED:
        end = partial
        for j in range(wave):
            end = end + ends[j]
        rows, gates, downs = end % 2048, end // 2048 % 1024, end // 2097152
        first = rows - size
        hist[tid] = first
        emit(gate, gates - ng, first, ng, size, GM)
        if fx.const_expr(GM != DM):
            emit(down, downs - nd, first, nd, size, DM)
        if tid == PADDED - 1:
            total[0] = gates
            total[1] = downs
            total[2] = rows
    fx.barrier()
    if (index >= 0) & (index < E):
        order[hist[index] + rank] = tid


@flyc.jit
def _launch_local_impl(
    ids,
    order,
    gate,
    down,
    total,
    R: fx.Constexpr,
    E: fx.Constexpr,
    GM: fx.Constexpr,
    DM: fx.Constexpr,
    stream: fx.Stream,
):
    _local_impl(ids, order, gate, down, total, R, E, GM, DM).launch(
        grid=(1, 1, 1), block=(((max(E, R) + 31) // 32) * 32, 1, 1), stream=stream
    )


def _wave_sum(value, lane):
    for j in fx.range_constexpr(WAVE.bit_length() - 1):
        delta = 1 << j
        other = fx.shuffle_up(value, delta, WAVE)
        value = (lane >= delta).select(value + other, value)
    return value


@flyc.kernel
def _bucket_impl(
    ids: fx.Tensor, counts: fx.Tensor, ordinals: fx.Tensor, E: fx.Constexpr
):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    if route < fx.get_scalar(ids.shape):
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            ordinals[route] = fx.atomic_add(
                fx.get_iter(counts) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )


@flyc.kernel
def _index_impl(
    counts: fx.Tensor,
    offsets: fx.Tensor,
    gate: fx.Tensor,
    down: fx.Tensor,
    total: fx.Tensor,
    E: fx.Constexpr,
    GM: fx.Constexpr,
    DM: fx.Constexpr,
):
    tid = fx.thread_idx.x
    scratch = (
        fx.SharedAllocator()
        .allocate(fx.Array[fx.Int32, SCAN_WAVES, 16])
        .peek()
        .view(fx.make_layout(SCAN_WAVES, 1))
    )

    def _descriptors(tiles, start, expert, first, size, height):
        for tile in range(fx.ceildiv(size, height)):
            tiles[start + tile, 0] = expert
            tiles[start + tile, 1] = first + tile * height
            tiles[start + tile, 2] = fx.min(height, size - tile * height)

    def _scan_tile(value, carry, scratch):
        """Exclusive prefix per expert and cumulative count through this tile."""
        lane = tid % WAVE
        wave = tid // WAVE
        inclusive = _wave_sum(value, lane)
        if lane == WAVE - 1:
            scratch[wave] = inclusive
        fx.barrier()
        if wave == 0:
            subtotal = fx.Int32(0)
            if lane < SCAN_WAVES:
                subtotal = scratch[lane]
            prefix = _wave_sum(subtotal, lane)
            if lane < SCAN_WAVES:
                scratch[lane] = prefix
        fx.barrier()
        offset = carry + inclusive - value
        if wave > 0:
            offset = offset + scratch[wave - 1]
        total = carry + scratch[SCAN_WAVES - 1]
        fx.barrier()
        return offset, total

    rows = fx.Int32(0)
    gates = fx.Int32(0)
    downs = fx.Int32(0)
    for step in range(fx.ceildiv(E, SCAN_THREADS)):
        expert = step * SCAN_THREADS + tid
        size = fx.Int32(0)
        if expert < E:
            size = counts[expert]
        base, rows = _scan_tile(size, rows, scratch)
        gi, gates = _scan_tile(fx.ceildiv(size, GM), gates, scratch)
        if fx.const_expr(GM != DM):
            di, downs = _scan_tile(fx.ceildiv(size, DM), downs, scratch)
        else:
            downs = gates
        if expert < E:
            offsets[expert] = base
        _descriptors(gate, gi, expert, base, size, GM)
        if fx.const_expr(GM != DM):
            _descriptors(down, di, expert, base, size, DM)
    if tid == 0:
        total[0] = gates
        total[1] = downs
        total[2] = rows


@flyc.kernel
def _order_impl(
    ids: fx.Tensor,
    offsets: fx.Tensor,
    ordinals: fx.Tensor,
    order: fx.Tensor,
    E: fx.Constexpr,
):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    if route < fx.get_scalar(ids.shape):
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            sorted_row = offsets[expert] + ordinals[route]
            order[sorted_row] = route
            ordinals[route] = sorted_row
        else:
            ordinals[route] = fx.Int32(-1)


@flyc.jit
def _launch_schedule_impl(
    ids,
    counts,
    offsets,
    ordinals,
    order,
    gate,
    down,
    total,
    E: fx.Constexpr,
    GM: fx.Constexpr,
    DM: fx.Constexpr,
    stream: fx.Stream,
):
    grid = (fx.ceildiv(fx.get_scalar(ids.shape), THREADS), 1, 1)
    _bucket_impl(ids, counts, ordinals, E).launch(
        grid=grid, block=(THREADS, 1, 1), stream=stream
    )
    _index_impl(counts, offsets, gate, down, total, E, GM, DM).launch(
        grid=(1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
    )
    _order_impl(ids, offsets, ordinals, order, E).launch(
        grid=grid, block=(THREADS, 1, 1), stream=stream
    )


def _schedule(storage, ids, e, gm, dm, stream, inverse=False):
    if not inverse and ids.numel() <= 1024 and e < 1024 and min(gm, dm) > 1:
        gate = storage["gate"]
        down = storage.get("down", gate)
        _launch_local_impl(
            ids,
            storage["order"],
            gate,
            down,
            storage["total"],
            ids.numel(),
            e,
            gm,
            dm,
            stream,
        )
        return gate, down
    counts = storage["counts"]
    counts.zero_()
    gate = storage["gate"]
    down = storage.get("down", gate)
    _launch_schedule_impl(
        ids,
        counts,
        storage["offsets"],
        storage["ordinals"],
        storage["order"],
        gate,
        down,
        storage["total"],
        e,
        gm,
        dm,
        stream,
    )
    return gate, down


def _scale_lane(word, index):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [word.ir_value(), fx.Int32(index).ir_value()],
            [],
            [],
        )
    )


def _exchange(a, b, half):
    # Exchange word 1 from the low half with word 0 from the high half.
    remote = (half == 0).select(b, a).ir_value()
    lo = fx.Int32(0x76543210).ir_value()
    hi = fx.Int32(-0x01234568).ir_value()
    peer = fx.Uint32(
        fx.rocdl.permlanex16(remote.type, remote, remote, lo, hi, False, False)
    )
    return (half == 0).select(a, peer), (half == 0).select(peer, b)


def _load_k64(weights, codes, expert, n, group, half, mode):
    """Issue one vector scale read for four consecutive K16 groups."""
    scales = fx.make_rmem_tensor(4, fx.Uint8)
    fx.copy(
        fx.make_copy_atom(fx.UniversalCopy32b(), fx.Uint8),
        fx.slice(codes, (0, 0, None, expert, n, group)),
        scales,
    )
    packed = fx.make_rmem_tensor(4, fx.Uint32)
    # 1 reads the four words directly. 2 exchanges words across the
    # two halves of the wave. 3 reloads the full vector on both halves.
    if mode == 1:
        for j in fx.range_constexpr(4):
            b = fx.make_rmem_tensor(4, fx.Uint8)
            fx.copy(
                fx.make_copy_atom(fx.UniversalCopy32b(), fx.Uint8),
                fx.slice(weights, (0, 0, None, expert, n, 8 * group + 2 * j + half)),
                b,
            )
            packed[j] = b.load().bitcast(fx.Uint32)[0]
    elif mode == 2:
        b = fx.make_rmem_tensor(16, fx.Uint8)
        fx.copy(
            fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8),
            fx.slice(weights, (0, 0, None, expert, n, 2 * group + half)),
            b,
        )
        words = b.load().bitcast(fx.Uint32)
        for j in fx.range_constexpr(2):
            low, high = _exchange(
                fx.Uint32(words[2 * j]), fx.Uint32(words[2 * j + 1]), half
            )
            packed[j] = low
            packed[j + 2] = high
    else:
        for j in fx.range_constexpr(2):
            b = fx.make_rmem_tensor(16, fx.Uint8)
            fx.copy(
                fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8),
                fx.slice(weights, (0, 0, None, expert, n, 2 * group + j)),
                b,
            )
            words = b.load().bitcast(fx.Uint32)
            for sub in fx.range_constexpr(2):
                packed[2 * j + sub] = (half == 0).select(
                    fx.Uint32(words[2 * sub]), fx.Uint32(words[2 * sub + 1])
                )
    return packed, scales


def _read_k64(weights, codes, expert, n, group, half, mode, policy):
    """Issue one vector scale read for four consecutive K16 groups."""
    if policy:
        short = fx.make_copy_atom(fx.rocdl.BufferCopy32b(policy - 1), fx.Uint8)
        long = fx.make_copy_atom(fx.rocdl.BufferCopy128b(policy - 1), fx.Uint8)
    else:
        short = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Uint8)
        long = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8)
    scales = fx.make_rmem_tensor(4, fx.Uint8)
    fx.copy(short, fx.slice(codes, (0, 0, None, expert, n, group)), scales)
    packed = fx.make_rmem_tensor(4, fx.Uint32)
    if mode == 1:
        for j in fx.range_constexpr(4):
            b = fx.make_rmem_tensor(4, fx.Uint8)
            fx.copy(
                short,
                fx.slice(weights, (0, 0, None, expert, n, 8 * group + 2 * j + half)),
                b,
            )
            packed[j] = b.load().bitcast(fx.Uint32)[0]
    elif mode == 2:
        b = fx.make_rmem_tensor(16, fx.Uint8)
        fx.copy(long, fx.slice(weights, (0, 0, None, expert, n, 2 * group + half)), b)
        words = b.load().bitcast(fx.Uint32)
        for j in fx.range_constexpr(2):
            low, high = _exchange(
                fx.Uint32(words[2 * j]), fx.Uint32(words[2 * j + 1]), half
            )
            packed[j] = low
            packed[j + 2] = high
    else:
        for j in fx.range_constexpr(2):
            b = fx.make_rmem_tensor(16, fx.Uint8)
            fx.copy(long, fx.slice(weights, (0, 0, None, expert, n, 2 * group + j)), b)
            words = b.load().bitcast(fx.Uint32)
            for sub in fx.range_constexpr(2):
                packed[2 * j + sub] = (half == 0).select(
                    fx.Uint32(words[2 * sub]), fx.Uint32(words[2 * sub + 1])
                )
    return (packed, scales)


# Split one projection along K. Combine wave partials before rounding.


@flyc.kernel
def _stripe_impl(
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
):
    CAP, MODE, SPLIT, TIE, SHARE, CONTIG, FLEX, STATIC, FENCE, LOAD = LAYOUT
    PAIR = ACT != DOWN
    COLS = 2 if PAIR else 1
    SPAN = 16
    tile = fx.block_idx.x // (N // SPAN)
    lane = fx.thread_idx.x % WAVE
    split = fx.thread_idx.x // WAVE
    half = lane // 16
    if fx.const_expr(SPLIT > 1):
        area = (
            fx.SharedAllocator()
            .allocate(fx.Array[fx.Float32, CAP // 2 * COLS * WAVE * SPLIT, 16])
            .peek()
            .view(fx.make_layout(CAP // 2 * COLS * WAVE * SPLIT, 1))
        )
    if fx.const_expr(STATIC):
        NROWS = N * 2 if PAIR else N
        E = fx.get_scalar(factors.shape)
        w = fx.make_view(
            fx.get_iter(w),
            fx.make_layout((E, NROWS, K // 2), (NROWS * (K // 2), K // 2, 1)),
        )
        scales = fx.make_view(
            fx.get_iter(scales),
            fx.make_layout((E, NROWS, K // 16), (NROWS * (K // 16), K // 16, 1)),
        )
        a = fx.make_view(
            fx.get_iter(a), fx.make_layout((fx.get_scalar(a.shape[0]), K), (K, 1))
        )
        out = fx.make_view(
            fx.get_iter(out), fx.make_layout((fx.get_scalar(out.shape[0]), N), (N, 1))
        )
        tiles = fx.make_view(
            fx.get_iter(tiles),
            fx.make_layout((fx.get_scalar(tiles.shape[0]), 3), (3, 1)),
        )

    def sync():
        if fx.const_expr(FENCE):
            spaces = ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            )
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        else:
            fx.barrier()

    def project(BM, expert, first, rows, out):
        BANDS = BM // 16
        channel = fx.block_idx.x % (N // SPAN) * SPAN + lane % 16
        factor = factors[expert]
        AW = 8
        a_words = fx.flat_divide(a, (1, AW))
        sa = fx.make_copy_atom(fx.UniversalCopy(AW * 8), fx.Float8E4M3FN)
        if fx.const_expr(LOAD):
            b_words = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(w, max_size=False),
                (1, 1, 4 if MODE == 1 else 16),
            )
            scale_words = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, 4)
            )
        else:
            b_words = fx.flat_divide(w, (1, 1, 4 if MODE == 1 else 16))
            scale_words = fx.flat_divide(scales, (1, 1, 4))
        model = fx.make_view(fx.get_iter(a), fx.make_layout((BM, 16), (16, 1)))
        right = fx.make_view(fx.get_iter(a), fx.make_layout((16, 16), (16, 1)))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
        mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
        thread = mma.thr_slice(lane)
        left = thread.make_fragment_A(model)
        b = thread.make_fragment_B(right)
        partial = thread.make_fragment_C(model)
        acc = fx.make_rmem_tensor(COLS * 8 * BANDS, fx.Float32)
        acc.fill(0)
        indices = fx.make_rmem_tensor(BANDS, fx.Int32)
        for band in fx.range_constexpr(BANDS):
            pos = first + fx.min(16 * band + lane % 16, rows - 1)
            indices[band] = order[pos] // TOP if PAIR else pos
        DEPTH = K // 64
        PARTS = (DEPTH + SPLIT - 1) // SPLIT
        WIDTH = 8 * BANDS
        for part in range(PARTS):
            stage = split * PARTS + part if CONTIG else part * SPLIT + split
            useful = True if DEPTH % SPLIT == 0 else stage < DEPTH
            if useful:
                blocks = fx.make_rmem_tensor(COLS * 4, fx.Uint32)
                scales4 = fx.make_rmem_tensor(COLS * 4, fx.Uint8)
                for col in fx.range_constexpr(COLS):
                    idx = channel + (N if PAIR else 16) * col
                    data, codes = _read_k64(
                        b_words, scale_words, expert, idx, stage, half, MODE, LOAD
                    )
                    for j in fx.range_constexpr(4):
                        blocks[4 * col + j] = data[j]
                        scales4[4 * col + j] = codes[j]
                for j in fx.range_constexpr(4):
                    for band in fx.range_constexpr(BANDS):
                        src = fx.slice(
                            a_words, (0, None, indices[band], 8 * stage + 2 * j + half)
                        )
                        fx.copy(sa, src, fx.slice(left, (None, band, 0)))
                    for col in fx.range_constexpr(COLS):
                        pair = fx.make_rmem_tensor(2, fx.Uint32)
                        pair[0], pair[1] = _lookup(blocks[4 * col + j])
                        b.store(pair.load().bitcast(fx.Float8E4M3FN))
                        partial.fill(0)
                        fx.gemm(atom, partial, left, b, partial)
                        scale = _scale_value(scales4[4 * col + j].to(fx.Int32))
                        for row in fx.range_constexpr(WIDTH):
                            index = col * WIDTH + row
                            acc[index] = _fma(partial[row], scale, acc[index])
        if fx.const_expr(TIE):
            for i in fx.range_constexpr(COLS * BANDS):
                z = fx.make_rmem_tensor(8, fx.Float32)
                for j in fx.range_constexpr(8):
                    z[j] = acc[i * 8 + j]
                v = z.load()
                z.store(llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True))
                for j in fx.range_constexpr(8):
                    acc[8 * i + j] = z[j]
        GROUP = SPLIT if SHARE else 1
        OUTPUTS = WIDTH // GROUP
        values = fx.make_rmem_tensor(COLS * OUTPUTS, fx.Float32)
        if fx.const_expr(SPLIT > 1):
            ELEMENTS = WIDTH * COLS
            # All waves can finish disjoint rows after the barrier.
            if fx.const_expr(SHARE):
                for j in fx.range_constexpr(ELEMENTS):
                    area[(split * ELEMENTS + j) * WAVE + lane] = acc[j]
                sync()
                for j in fx.range_constexpr(COLS * OUTPUTS):
                    base = (j * GROUP + split) * WAVE + lane
                    value = area[base]
                    for source in fx.range_constexpr(1, SPLIT):
                        value = value + area[base + source * ELEMENTS * WAVE]
                    values[j] = value
            else:
                base = fx.get_iter(area) + lane * ELEMENTS
                transfer = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
                if split > 0:
                    dst = fx.make_view(base + (split - 1) * WAVE * ELEMENTS, acc.layout)
                    fx.copy(transfer, acc, dst)
                sync()
                if split == 0:
                    tmp = fx.make_fragment_like(acc)
                    for s in fx.range_constexpr(SPLIT - 1):
                        src = fx.make_view(base + s * WAVE * ELEMENTS, acc.layout)
                        fx.copy(transfer, src, tmp)
                        for j in fx.range_constexpr(ELEMENTS):
                            acc[j] = acc[j] + tmp[j]
                    values.store(acc.load())
        else:
            values.store(acc.load())
        active = True if SHARE or SPLIT == 1 else split == 0
        if active:
            copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
            writer = fx.make_tiled_copy_C(copy, mma).get_slice(lane)
            coords = fx.make_view(
                fx.make_int_tuple((0, 0)), fx.make_identity_layout((BM, 16))
            )
            owned = writer.partition_D(coords)
            stride = fx.get_scalar(owned[1][0]) - fx.get_scalar(owned[0][0])
            for slot in fx.range_constexpr(OUTPUTS):
                row = fx.get_scalar(owned[slot * GROUP][0])
                if fx.const_expr(SHARE):
                    row = row + split * stride
                if row < rows:
                    pos = first + row
                    route = order[pos]
                    if fx.const_expr(PAIR):
                        x_scale = scale_a[route // TOP]
                        g = values[slot] * factor * x_scale
                        u = values[OUTPUTS + slot] * factor * x_scale
                        out[pos, channel] = _activate_and_mul(g, u, ACT)
                    else:
                        for col in fx.range_constexpr(COLS):
                            value = values[slot + col * OUTPUTS] * factor * scale_a[pos]
                            out[route, channel + 16 * col] = (
                                value * weights[route]
                            ).to(fx.BFloat16)

    # The same workgroup can choose fewer 16-row fragments on replay.
    if tile < total[0 if PAIR else 1]:
        expert, first, rows = (tiles[tile, 0], tiles[tile, 1], tiles[tile, 2])
        if fx.const_expr(FLEX and CAP == 32):
            if rows <= 16:
                project(16, expert, first, rows, out)
            else:
                project(32, expert, first, rows, out)
        elif fx.const_expr(FLEX and CAP > 32):
            if rows <= 16:
                project(16, expert, first, rows, out)
            elif rows <= 32:
                project(32, expert, first, rows, out)
            else:
                project(CAP, expert, first, rows, out)
        else:
            project(CAP, expert, first, rows, out)


@flyc.jit
def _launch_stripe_impl(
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
    stream: fx.Stream,
):
    _, _, SPLIT, _, _, _, _, _, _, _ = LAYOUT
    SPAN = 16
    _stripe_impl(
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
    ).launch(
        grid=(fx.get_scalar(tiles.shape[0]) * (N // SPAN), 1, 1),
        block=(32 * SPLIT, 1, 1),
        stream=stream,
    )


# Reuse one FP8 panel across several waves of a workgroup.


def _swizzle(tile, width, shift, use, base):
    if fx.const_expr(use):
        bits = width.bit_length() - 1 - shift
        xor = fx.static(fx.SwizzleType.get(bits, shift, base - shift))
        return fx.make_view(
            fx.get_iter(tile), fx.make_composed_layout(xor, 0, tile.layout)
        )
    return tile


def _stage(space, which, stride):
    return fx.make_view(fx.get_iter(space) + which * stride, space.layout)


def _reciprocal(value):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type, "llvm.amdgcn.rcp.f32", [value.ir_value()], [], []
        )
    )


def _rne_bits(value):
    # Add half an ulp minus one plus the low retained bit for ties to even.
    # The BF16 conversion here takes finite FP32 inputs.
    bits = value.bitcast(fx.Uint32)
    return bits + 32767 + (bits >> 16 & 1)


def _rounded(value, short):
    if short:
        return (_rne_bits(value) & fx.Uint32(4294901760)).bitcast(fx.Float32)
    return value.to(fx.BFloat16).to(fx.Float32)


def _store_bf16(value, short):
    if short:
        return (_rne_bits(value) >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
    return value.to(fx.BFloat16)


def _fast_cap(x, beta):
    z = fx.absf(x) * (1.0 / beta)
    v = fx.exp2(z * (-2.0 * math.log2(math.e)))
    capped = fx.copysign((1.0 - v) * _reciprocal(1.0 + v) * beta, x)
    return (z < 2.0 ** (-12)).select(x, capped)


def _optimized_activation(gate, up, act, fast, short, store):
    activation, beta, linear = act
    gate = _rounded(gate, short)
    up = _rounded(up, short)
    if activation == "situ":
        denom = 1.0 + fx.exp2(gate * -math.log2(math.e))
        sigmoid = _reciprocal(denom) if fast else 1.0 / denom
        if linear > 0:
            up = _fast_cap(up, linear) if fast else _softcap(up, linear)
        g = _fast_cap(gate, beta) if fast else _softcap(gate, beta)
        return _store_bf16(g * sigmoid * up, store)
    if activation == "gelu_tanh":
        arg = (gate + gate * gate * gate * 0.044715) * math.sqrt(8.0 / math.pi)
    else:
        arg = gate
    denom = 1.0 + fx.exp2(arg * -math.log2(math.e))
    value = gate * _reciprocal(denom) if fast else gate / denom
    return _store_bf16(_rounded(value, short) * up, store)


@flyc.kernel
def _panel_impl(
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
):
    (
        BM,
        BN,
        BK,
        GM,
        GN,
        XOR,
        MASKED,
        TIE,
        WIDE,
        LANES,
        SORTED,
        WINDOWS,
        APOL,
        WPOL,
        SPOL,
        UNROLL,
        DOUBLE,
        FAST,
        ROUND,
        STATIC,
        GRID,
        EARLY,
        SHIFT,
        PACK_OUT,
        FLEX,
        PAIRS,
        LAG,
        PLACE,
        FETCH,
        WHOLE,
        ZIP,
        CACHE,
        DISTANCE,
        META,
        TRANS_A,
        TRANS_B,
        STAGGER,
        DPOL,
        _,
        BIND,
        WAVE_MAP,
        FRINGE,
    ) = LAYOUT
    AHEAD = 1 if DISTANCE == 3 else DISTANCE
    PAIR = ACT != DOWN
    BIND_WIDTH = (2, 4, 8)[(BIND - 1) % 3]
    BIND_WHERE = (BIND - 1) // 3
    REPS = 2 if PAIR else 1
    NC = N
    CW, RW = (BN // GN, BM // GM)
    NT = CW * RW * WAVE
    GROUPS = BK // 16
    # A final short panel uses whole K16 groups and aligned 4-byte scale reads.
    RESIDUE = K % BK
    SCALE_WIDTH = (8 if FRINGE & 1 else 4) if RESIDUE else GROUPS
    B_GROUPS = BK // 32
    A_GROUPS = BK // 16
    A_COUNT = BM * A_GROUPS
    B_COUNT = BN * REPS * B_GROUPS
    A_LOADS = (A_COUNT + NT - 1) // NT
    B_LOADS = (B_COUNT + NT - 1) // NT
    COLS = GN // 16
    BANDS = GM // 16
    SLOTS = GM // 2
    S_LOADS = COLS * REPS
    PAD = 0 if XOR else 8
    WIDTH_B = BK
    GAP_A = (0, 0, 1, 2, 4, 6, 8, 12)[TRANS_A]
    GAP_B = (0, 0, 1, 2, 4, 6, 8, 12)[TRANS_B]
    # TODO 1. Count the FP8 elements in the staged activation tile.
    STRIDE_A = None
    if STRIDE_A is None:
        raise NotImplementedError("Fill in STRIDE_A.")
    STRIDE_B = WIDTH_B * (BN * REPS + GAP_B) if TRANS_B else BN * REPS * (WIDTH_B + PAD)
    BUFFERS = 2 if DOUBLE else 1
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    tid = fx.thread_idx.x
    lane, wave = (tid % WAVE, tid // WAVE)
    if fx.const_expr(WAVE_MAP):
        if fx.const_expr(WAVE_MAP % 2):
            row_wave = wave % RW
            col_wave = wave // RW
        else:
            row_wave = wave // CW
            col_wave = wave % CW
        if fx.const_expr(WAVE_MAP // 2 == 1):
            row_wave = RW - 1 - row_wave
        elif fx.const_expr(WAVE_MAP // 2 == 2):
            row_wave = (row_wave + col_wave) % RW
        elif fx.const_expr(WAVE_MAP // 2 == 3):
            col_wave = (col_wave + row_wave) % CW
        elif fx.const_expr(WAVE_MAP // 2 == 4):
            row_wave = (row_wave + fx.block_idx.x) % RW
        elif fx.const_expr(WAVE_MAP // 2 == 5):
            col_wave = (col_wave + fx.block_idx.x) % CW
        elif fx.const_expr(WAVE_MAP // 2 == 6):
            col_wave = CW - 1 - col_wave
        elif fx.const_expr(WAVE_MAP // 2 == 7):
            row_wave = (row_wave + RW // 2) % RW
        wave = row_wave * CW + col_wave
    half = lane // 16

    # Keep one wave per channel group when few rows are live.
    # A trimmed last fragment must never overwrite its neighbor.
    def height(rows):
        if fx.const_expr(FLEX == 3):
            current = (rows <= RW * 16).select(fx.Int32(16), fx.Int32(GM))
            if fx.const_expr(GM > 32):
                current = (rows <= RW * 32).select(
                    fx.min(current, fx.Int32(32)), current
                )
            return current
        return fx.Int32(GM)

    def begin(rows):
        if fx.const_expr(FLEX == 3):
            return wave // CW * height(rows)
        return wave // CW * GM

    n_base = wave % CW * GN
    if fx.const_expr(GRID):
        tile = fx.block_idx.y
    else:
        tile = fx.block_idx.x // (NC // BN)
    column_base = fx.block_idx.x * BN if GRID else fx.block_idx.x % (NC // BN) * BN
    if fx.const_expr(STATIC):
        NROWS = 2 * N if PAIR else N * WINDOWS
        WIDTH = 2 * N if PAIR else N
        E = fx.get_scalar(factors.shape)
        w = fx.make_view(
            fx.get_iter(w),
            fx.make_layout((E, WIDTH, K // 2), (NROWS * (K // 2), K // 2, 1)),
        )
        scales = fx.make_view(
            fx.get_iter(scales),
            fx.make_layout((E, WIDTH, K // 16), (NROWS * (K // 16), K // 16, 1)),
        )
        a = fx.make_view(
            fx.get_iter(a), fx.make_layout((fx.get_scalar(a.shape[0]), K), (K, 1))
        )
        WOUT = N
        out = fx.make_view(
            fx.get_iter(out),
            fx.make_layout((fx.get_scalar(out.shape[0]), WOUT), (WOUT, 1)),
        )
        tiles = fx.make_view(
            fx.get_iter(tiles),
            fx.make_layout((fx.get_scalar(tiles.shape[0]), 3), (3, 1)),
        )

    def broadcast(value, slot):
        if fx.const_expr(FETCH == 1):
            remote = value.ir_value()
            pattern = 286331153 * (slot % 16)
            code = fx.Int32(
                pattern if pattern < 2147483648 else pattern - 4294967296
            ).ir_value()
            return fx.Int32(
                fx.rocdl.permlanex16(
                    remote.type, remote, remote, code, code, True, False
                )
            )
        return fx.shuffle_idx(value, half * 16 + slot % 16, WAVE)

    def token(route):
        return (
            route >> TOP.bit_length() - 1
            if SHIFT and TOP & TOP - 1 == 0
            else route // TOP
        )

    def route_values(pos):
        pair = fx.make_rmem_tensor(2, fx.Float32)
        refs = fx.flat_divide(scale_a, (2,))
        fx.copy(
            fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32),
            fx.slice(refs, (None, pos)),
            pair,
        )
        return (pair[0], pair[1])

    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 16))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(w, max_size=False), (1, 1, 16))
    sv = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, SCALE_WIDTH)
    )
    read_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(APOL), fx.Float8E4M3FN)
    read_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(WPOL), fx.Uint8)
    read_s = fx.make_copy_atom(
        fx.rocdl.BufferCopy16b(SPOL)
        if GROUPS == 2
        else fx.rocdl.BufferCopy32b(SPOL)
        if SCALE_WIDTH == 4
        else fx.rocdl.BufferCopy64b(SPOL)
        if SCALE_WIDTH == 8
        else fx.rocdl.BufferCopy128b(SPOL),
        fx.Uint8,
    )
    # A single vector of adjacent scale groups serves several K stages.
    if fx.const_expr(CACHE):
        span = UNROLL * GROUPS
        reserved = fx.make_rmem_tensor(span * S_LOADS, fx.Uint8)
        full_scales = fx.flat_divide(reserved, (span,))
        scaled = fx.flat_divide(reserved, (GROUPS,))
        sv_pack = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, span)
        )
        scale_load = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b(SPOL)
            if span == 8
            else fx.rocdl.BufferCopy128b(SPOL),
            fx.Uint8,
        )
    copy_a = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN)
    copy_b = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Uint8)
    if fx.const_expr(WIDE):
        store_a = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float8E4M3FN)
        store_b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8)
    copy_s = fx.make_copy_atom(fx.UniversalCopy(GROUPS * 8), fx.Uint8)
    alloc = fx.SharedAllocator()

    def panel_layout(rows, width, transposed, gap):
        if fx.const_expr(transposed):
            return fx.make_layout((rows, (8, width // 8)), (8, (1, (rows + gap) * 8)))
        return fx.make_layout((rows, width), (width + PAD, 1))

    lhs = (
        alloc.allocate(fx.Array[fx.Float8E4M3FN, STRIDE_A * BUFFERS, 16])
        .peek()
        .view(panel_layout(BM, BK, TRANS_A, GAP_A))
    )
    rhs = (
        alloc.allocate(fx.Array[fx.Uint8, STRIDE_B * BUFFERS, 16])
        .peek()
        .view(panel_layout(BN * REPS, WIDTH_B, TRANS_B, GAP_B))
    )
    lhs = _swizzle(lhs, BK, 4 if WIDE else 3, XOR and (not TRANS_A), 7)
    rhs = _swizzle(rhs, WIDTH_B, 4 if WIDE else 3, XOR and (not TRANS_B), 7)
    a_indices = fx.make_rmem_tensor(A_LOADS, fx.Int32)
    buf_a = fx.make_rmem_tensor(A_LOADS * 16, fx.Float8E4M3FN)
    buf_b = fx.make_rmem_tensor(B_LOADS * 16, fx.Uint8)
    buf_s = fx.make_rmem_tensor(S_LOADS * GROUPS, fx.Uint8)
    active_s = fx.make_rmem_tensor(COLS * REPS * GROUPS, fx.Uint8)
    dst_a = fx.flat_divide(buf_a, (16,))
    dst_b = fx.flat_divide(buf_b, (16,))
    dst_s = fx.flat_divide(buf_s, (GROUPS,))
    if fx.const_expr(AHEAD):
        incoming_a = fx.make_rmem_tensor(A_LOADS * 16, fx.Float8E4M3FN)
        target_a = fx.flat_divide(incoming_a, (16,))
        if fx.const_expr(AHEAD == 2):
            middle_a = fx.make_rmem_tensor(A_LOADS * 16, fx.Float8E4M3FN)
        incoming_b = fx.make_rmem_tensor(B_LOADS * 16, fx.Uint8)
        target_b = fx.flat_divide(incoming_b, (16,))
        if fx.const_expr(AHEAD == 2):
            middle_b = fx.make_rmem_tensor(B_LOADS * 16, fx.Uint8)
        incoming_s = fx.make_rmem_tensor(S_LOADS * GROUPS, fx.Uint8)
        target_s = fx.flat_divide(incoming_s, (GROUPS,))
        if fx.const_expr(AHEAD == 2):
            middle_s = fx.make_rmem_tensor(S_LOADS * GROUPS, fx.Uint8)
    else:
        target_a, target_b, target_s = (dst_a, dst_b, dst_s)

    # Advance the register queue before the oldest panel reaches LDS.
    def advance():
        if fx.const_expr(AHEAD == 2):
            buf_a.store(middle_a.load())
            middle_a.store(incoming_a.load())
            buf_b.store(middle_b.load())
            middle_b.store(incoming_b.load())
            buf_s.store(middle_s.load())
            middle_s.store(incoming_s.load())
        elif fx.const_expr(AHEAD):
            buf_a.store(incoming_a.load())
            buf_b.store(incoming_b.load())
            buf_s.store(incoming_s.load())

    right = fx.make_view(fx.get_iter(a), fx.make_layout((16, 16), (16, 1)))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    b = thread.make_fragment_B(right)
    acc = fx.make_rmem_tensor(COLS * REPS * SLOTS, fx.Float32)

    def fetch(expert, stage, which, last=False):
        if fx.const_expr(STAGGER and (not last)):
            steps = K // BK
            shift = (STAGGER - 1) % 4
            policy = (STAGGER - 1) // 4
            q = column_base // BN
            if fx.const_expr(policy == 0):
                start = (q << shift) % steps
            elif fx.const_expr(policy == 1):
                start = (tile << shift) % steps
            elif fx.const_expr(policy == 2):
                start = (q + tile << shift) % steps
            elif fx.const_expr(policy == 3):
                start = ((q ^ expert << 1) << shift) % steps
            elif fx.const_expr(policy == 4):
                start = q % min(steps, 2 << shift)
            else:
                start = q % (2 << shift) * (steps // (2 << shift))
            raw = stage + start
            stage = (raw >= steps).select(raw - steps, raw)
        for j in fx.range_constexpr(B_LOADS):
            point = tid + j * NT
            row = point // B_GROUPS
            col = column_base + row % BN + row // BN * N
            chunk = stage * B_GROUPS + tid % B_GROUPS
            if fx.const_expr(last):
                chunk = fx.min(chunk, fx.Int32(K // 32 - 1))
            src = fx.slice(bv, (0, 0, None, expert, col, chunk))
            live = True if (j + 1) * NT <= B_COUNT else point < B_COUNT
            if live:
                fx.copy(read_b, src, fx.slice(target_b, (None, j)))
        if fx.const_expr(RESIDUE):
            chunks = fx.flat_divide(buf_s, (SCALE_WIDTH,))
            units = GROUPS // SCALE_WIDTH
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + n_base + lane % 16 + j % COLS * 16 + j // COLS * N
                for unit in fx.range_constexpr(units):
                    pos = stage * units + unit
                    if fx.const_expr(last and unit >= RESIDUE // (16 * SCALE_WIDTH)):
                        pos = K // (16 * SCALE_WIDTH) - 1
                    src = fx.slice(sv, (0, 0, None, expert, col, pos))
                    fx.copy(read_s, src, fx.slice(chunks, (None, j * units + unit)))
        elif fx.const_expr(CACHE):
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + n_base + lane % 16 + j % COLS * 16 + j // COLS * N
                if fx.const_expr(which % UNROLL == 0):
                    src = fx.slice(sv_pack, (0, 0, None, expert, col, stage // UNROLL))
                    fx.copy(scale_load, src, fx.slice(full_scales, (None, j)))
                fx.copy(
                    copy_s,
                    fx.slice(scaled, (None, j * UNROLL + which % UNROLL)),
                    fx.slice(target_s, (None, j)),
                )
        else:
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + n_base + lane % 16 + j % COLS * 16 + j // COLS * N
                src = fx.slice(sv, (0, 0, None, expert, col, stage))
                fx.copy(read_s, src, fx.slice(target_s, (None, j)))
        for j in fx.range_constexpr(A_LOADS):
            point = tid + j * NT
            chunk = stage * A_GROUPS + tid % A_GROUPS
            if fx.const_expr(last):
                chunk = fx.min(chunk, fx.Int32(K // 16 - 1))
            src = fx.slice(av, (0, None, a_indices[j], chunk))
            live = True if (j + 1) * NT <= A_COUNT else point < A_COUNT
            if live:
                fx.copy(read_a, src, fx.slice(target_a, (None, j)))

    def publish_b(target, j, point):
        row = point // B_GROUPS
        chunk = point % B_GROUPS
        if fx.const_expr(PAIRS & 2):
            words = buf_b.load().bitcast(fx.Uint32)
            for word in fx.range_constexpr(2):
                pack = fx.make_rmem_tensor(4, fx.Uint32)
                pack[0], pack[1] = _lookup(fx.Uint32(words[j * 4 + word]))
                pack[2], pack[3] = _lookup(fx.Uint32(words[j * 4 + word + 2]))
                codes = fx.make_rmem_tensor(16, fx.Uint8)
                codes.store(pack.load().bitcast(fx.Uint8))
                fx.copy(
                    store_b, codes, fx.slice(target, (0, None, row, chunk * 2 + word))
                )
        elif fx.const_expr(WIDE):
            words = buf_b.load().bitcast(fx.Uint32)
            for word in fx.range_constexpr(2):
                pack = fx.make_rmem_tensor(4, fx.Uint32)
                pack[0], pack[1] = _lookup(fx.Uint32(words[j * 4 + word * 2]))
                pack[2], pack[3] = _lookup(fx.Uint32(words[j * 4 + word * 2 + 1]))
                codes = fx.make_rmem_tensor(16, fx.Uint8)
                codes.store(pack.load().bitcast(fx.Uint8))
                fx.copy(
                    store_b, codes, fx.slice(target, (0, None, row, chunk * 2 + word))
                )
        else:
            words = buf_b.load().bitcast(fx.Uint32)
            for word in fx.range_constexpr(4):
                pair = fx.make_rmem_tensor(2, fx.Uint32)
                pair[0], pair[1] = _lookup(fx.Uint32(words[j * 4 + word]))
                codes = fx.make_rmem_tensor(8, fx.Uint8)
                codes.store(pair.load().bitcast(fx.Uint8))
                fx.copy(
                    copy_b, codes, fx.slice(target, (0, None, row, chunk * 4 + word))
                )

    def publish_a(target, j, point):
        if fx.const_expr(WIDE):
            src = fx.slice(dst_a, (None, j))
            dst = fx.slice(target, (0, None, point // A_GROUPS, point % A_GROUPS))
            fx.copy(store_a, src, dst)
        else:
            source = fx.flat_divide(buf_a, (8,))
            for word in fx.range_constexpr(16 // 8):
                src = fx.slice(source, (None, j * (16 // 8) + word))
                dst = fx.slice(
                    target,
                    (0, None, point // A_GROUPS, point % A_GROUPS * (16 // 8) + word),
                )
                fx.copy(copy_a, src, dst)

    def publish(which, finish):
        active_s.store(buf_s.load())
        target_b = fx.flat_divide(_stage(rhs, which, STRIDE_B), (1, 16 if WIDE else 8))
        for j in fx.range_constexpr(B_LOADS):
            point = tid + j * NT
            live = True if (j + 1) * NT <= B_COUNT else point < B_COUNT
            if live:
                publish_b(target_b, j, point)
        target_a = fx.flat_divide(_stage(lhs, which, STRIDE_A), (1, 16 if WIDE else 8))
        for j in fx.range_constexpr(A_LOADS):
            point = tid + j * NT
            live = True if (j + 1) * NT <= A_COUNT else point < A_COUNT
            if live:
                publish_a(target_a, j, point)
        if fx.const_expr(finish):
            sync()

    def group_sums(sums, first, count):
        for group in fx.range_constexpr(count // BIND_WIDTH):
            values = fx.make_rmem_tensor(BIND_WIDTH, fx.Float32)
            offset = first + group * BIND_WIDTH
            for j in fx.range_constexpr(BIND_WIDTH):
                values[j] = sums[offset + j]
            regs = values.load()
            values.store(
                llvm.inline_asm(regs.type, [regs], "", "=v,0", has_side_effects=True)
            )
            for j in fx.range_constexpr(BIND_WIDTH):
                sums[offset + j] = values[j]

    def multiply(which, base, live, sums, end=GROUPS):
        if fx.const_expr(BIND and BIND_WHERE == 0):
            group_sums(sums, 0, SLOTS * COLS * REPS)
        model = fx.make_view(fx.get_iter(a), fx.make_layout((live, 16), (16, 1)))
        left = thread.make_fragment_A(model)
        partial = thread.make_fragment_C(model)
        source_a = fx.flat_divide(
            _stage(lhs, which, STRIDE_A), (1, 16 if PAIRS & 1 else 8)
        )
        source_b = fx.flat_divide(
            _stage(rhs, which, STRIDE_B), (1, 16 if PAIRS & 2 else 8)
        )
        # The low two bits group adjacent K16 fragments of A and B
        # into 16-byte reads. Each dot still consumes its own scale.
        if fx.const_expr(PAIRS):
            for pair in fx.range_constexpr(GROUPS // 2):
                if fx.const_expr(PAIRS & 1):
                    both_a = fx.make_rmem_tensor(live, fx.Float8E4M3FN)
                    full_a = fx.flat_divide(both_a, (16,))
                    halves_a = fx.flat_divide(both_a, (8,))
                    for band in fx.range_constexpr(live // 16):
                        chunk = pair // 2 * 4 + half * 2 + pair % 2
                        src = fx.slice(
                            source_a, (0, None, base + lane % 16 + band * 16, chunk)
                        )
                        fx.copy(store_a, src, fx.slice(full_a, (None, band)))
                if fx.const_expr(PAIRS & 2):
                    both_b = fx.make_rmem_tensor(COLS * REPS * 16, fx.Uint8)
                    full_b = fx.flat_divide(both_b, (16,))
                    halves_b = fx.flat_divide(both_b, (8,))
                    for col in fx.range_constexpr(COLS * REPS):
                        n = n_base + lane % 16 + col % COLS * 16 + col // COLS * BN
                        src = fx.slice(source_b, (0, None, n, pair * 2 + half))
                        fx.copy(store_b, src, fx.slice(full_b, (None, col)))
                for odd in fx.range_constexpr(2):
                    step = pair * 2 + odd
                    for band in fx.range_constexpr(live // 16):
                        if fx.const_expr(PAIRS & 1):
                            fx.copy(
                                copy_a,
                                fx.slice(halves_a, (None, band * 2 + odd)),
                                fx.slice(left, (None, band, 0)),
                            )
                        else:
                            src = fx.slice(
                                source_a,
                                (
                                    0,
                                    None,
                                    base + lane % 16 + band * 16,
                                    step * 2 + half,
                                ),
                            )
                            fx.copy(copy_a, src, fx.slice(left, (None, band, 0)))
                    for col in fx.range_constexpr(COLS * REPS):
                        n = n_base + lane % 16 + col % COLS * 16 + col // COLS * BN
                        if fx.const_expr(PAIRS & 2):
                            data = fx.make_rmem_tensor(8, fx.Uint8)
                            fx.copy(
                                copy_b, fx.slice(halves_b, (None, col * 2 + odd)), data
                            )
                            b.store(data.load().bitcast(fx.Float8E4M3FN))
                        else:
                            src = fx.slice(source_b, (0, None, n, step * 2 + half))
                            data = fx.make_rmem_tensor(8, fx.Uint8)
                            fx.copy(copy_b, src, data)
                            b.store(data.load().bitcast(fx.Float8E4M3FN))
                        if fx.const_expr(LANES):
                            sw = active_s.load().bitcast(fx.Uint32)
                            scale = _scale_lane(
                                fx.Uint32(sw[(col * GROUPS + step) // 4]),
                                (col * GROUPS + step) % 4,
                            )
                        else:
                            scale = _scale_value(
                                active_s[col * GROUPS + step].to(fx.Int32)
                            )
                        partial.fill(0)
                        fx.gemm(atom, partial, left, b, partial)
                        for slot in fx.range_constexpr(live // 2):
                            index = col * SLOTS + slot
                            sums[index] = _fma(partial[slot], scale, sums[index])
        else:
            for step in fx.range_constexpr(end):
                for band in fx.range_constexpr(live // 16):
                    src = fx.slice(
                        source_a,
                        (0, None, base + lane % 16 + band * 16, step * 2 + half),
                    )
                    fx.copy(copy_a, src, fx.slice(left, (None, band, 0)))
                for col in fx.range_constexpr(COLS * REPS):
                    n = n_base + lane % 16 + col % COLS * 16 + col // COLS * BN
                    src = fx.slice(source_b, (0, None, n, step * 2 + half))
                    data = fx.make_rmem_tensor(8, fx.Uint8)
                    fx.copy(copy_b, src, data)
                    b.store(data.load().bitcast(fx.Float8E4M3FN))
                    if fx.const_expr(LANES):
                        sw = active_s.load().bitcast(fx.Uint32)
                        scale = _scale_lane(
                            fx.Uint32(sw[(col * GROUPS + step) // 4]),
                            (col * GROUPS + step) % 4,
                        )
                    else:
                        scale = _scale_value(active_s[col * GROUPS + step].to(fx.Int32))
                    partial.fill(0)
                    fx.gemm(atom, partial, left, b, partial)
                    for slot in fx.range_constexpr(live // 2):
                        index = col * SLOTS + slot
                        sums[index] = _fma(partial[slot], scale, sums[index])
                    if fx.const_expr(BIND and BIND_WHERE == 1):
                        group_sums(sums, col * SLOTS, live // 2)
                if fx.const_expr(BIND and BIND_WHERE == 2):
                    group_sums(sums, 0, SLOTS * COLS * REPS)
            if fx.const_expr(BIND and BIND_WHERE == 3):
                group_sums(sums, 0, SLOTS * COLS * REPS)

    def compute(which, rows, sums):
        base = begin(rows)
        count = height(rows) if FLEX == 3 else rows - base
        if fx.const_expr(FLEX >= 2 and GM > 32):
            if count <= 16:
                multiply(which, base, 16, sums)
            elif count <= 32:
                multiply(which, base, 32, sums)
            else:
                multiply(which, base, GM, sums)
        elif fx.const_expr(FLEX and GM > 16):
            if count <= 16:
                multiply(which, base, 16, sums)
            else:
                multiply(which, base, GM, sums)
        else:
            multiply(which, base, GM, sums)

    # Fetch the next stage before computing on the current one.
    # Inactive waves can still own input vectors and must synchronize.
    def step_panel(expert, rows, stage, which, more=True):
        if fx.const_expr(AHEAD):
            advance()
            if fx.const_expr(more):
                # Select the scale bytes for the prefetched panel.
                fetch(expert, stage + AHEAD, which + AHEAD)
                if fx.const_expr(DISTANCE == 3):
                    fx.rocdl.sched_barrier(0)
        else:
            fetch(expert, stage, which)
        # Save the last K16 fragments to registers before the barrier.
        # Their multiply can overlap the next LDS publication.
        if fx.const_expr(LAG):
            length = (0, 1, 2, GROUPS)[LAG]
            start = GROUPS - length
            base = begin(rows)
            active = base < rows
            if fx.const_expr(start):  # noqa: SIM102 - compile out the empty K range
                if active:
                    multiply(0, base, GM, acc, start)
            source_a = fx.flat_divide(lhs, (1, 8))
            source_b = fx.flat_divide(rhs, (1, 8))
            old_s = fx.make_rmem_tensor(COLS * REPS * GROUPS, fx.Uint8)
            old_s.store(active_s.load())
            last_a = fx.make_rmem_tensor(length * BANDS * 8, fx.Float8E4M3FN)
            last_b = fx.make_rmem_tensor(length * COLS * REPS * 8, fx.Uint8)
            words_a = fx.flat_divide(last_a, (8,))
            words_b = fx.flat_divide(last_b, (8,))
            for slot in fx.range_constexpr(length):
                for band in fx.range_constexpr(BANDS):
                    src = fx.slice(
                        source_a,
                        (
                            0,
                            None,
                            base + lane % 16 + band * 16,
                            (start + slot) * 2 + half,
                        ),
                    )
                    fx.copy(copy_a, src, fx.slice(words_a, (None, slot * BANDS + band)))
                for col in fx.range_constexpr(COLS * REPS):
                    n = n_base + lane % 16 + col % COLS * 16 + col // COLS * BN
                    src = fx.slice(source_b, (0, None, n, (start + slot) * 2 + half))
                    fx.copy(
                        copy_b, src, fx.slice(words_b, (None, slot * COLS * REPS + col))
                    )
            sync()
            if fx.const_expr(PLACE % 2 == 0):
                publish(0, False)

            def delayed(sums):
                model = fx.make_view(fx.get_iter(a), fx.make_layout((GM, 16), (16, 1)))
                left = thread.make_fragment_A(model)
                partial = thread.make_fragment_C(model)
                for slot in fx.range_constexpr(length):
                    for band in fx.range_constexpr(BANDS):
                        fx.copy(
                            copy_a,
                            fx.slice(words_a, (None, slot * BANDS + band)),
                            fx.slice(left, (None, band, 0)),
                        )
                    for col in fx.range_constexpr(COLS * REPS):
                        vals = fx.make_rmem_tensor(8, fx.Uint8)
                        fx.copy(
                            copy_b,
                            fx.slice(words_b, (None, slot * COLS * REPS + col)),
                            vals,
                        )
                        b.store(vals.load().bitcast(fx.Float8E4M3FN))
                        step = start + slot
                        if fx.const_expr(LANES):
                            sw = old_s.load().bitcast(fx.Uint32)
                            scale = _scale_lane(
                                fx.Uint32(sw[(col * GROUPS + step) // 4]),
                                (col * GROUPS + step) % 4,
                            )
                        else:
                            scale = _scale_value(
                                old_s[col * GROUPS + step].to(fx.Int32)
                            )
                        partial.fill(0)
                        fx.gemm(atom, partial, left, b, partial)
                        for j in fx.range_constexpr(SLOTS):
                            index = col * SLOTS + j
                            sums[index] = _fma(partial[j], scale, sums[index])

            live = True if PLACE > 1 else active
            if live:
                delayed(acc)
            if fx.const_expr(PLACE % 2 == 1):
                publish(0, False)
            sync()
        else:
            if begin(rows) < rows:
                compute((which - 1) % BUFFERS, rows, acc)
            if fx.const_expr(not DOUBLE):
                sync()
            publish(which % BUFFERS, True)
            if fx.const_expr(BIND and BIND_WHERE == 4):
                group_sums(acc, 0, SLOTS * COLS * REPS)

    active = tile < total[0 if PAIR else 1]
    if active:
        expert, first, rows = (tiles[tile, 0], tiles[tile, 1], tiles[tile, 2])
        m_base = begin(rows)
        limit = fx.min(m_base + height(rows), rows) if FLEX == 3 else rows
        factor = factors[expert]
        for j in fx.range_constexpr(A_LOADS):
            row = (tid + j * NT) // A_GROUPS
            pos = first + fx.min(row, rows - 1)
            index = token(order[pos]) if PAIR else pos
            a_indices[j] = index
        copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        writer = fx.make_tiled_copy_C(copy, mma).get_slice(lane)
        coords = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((GM, 16))
        )
        owned = writer.partition_D(coords)
        if fx.const_expr(FETCH):
            count = (SLOTS + 15) // 16
            routes = fx.make_rmem_tensor(count, fx.Int32)
            row_factors = fx.make_rmem_tensor(count, fx.Float32)
            mixing = fx.make_rmem_tensor(count, fx.Float32)

            def gather(routes, row_factors, mixing):
                stride = fx.get_scalar(owned[1][0]) - fx.get_scalar(owned[0][0])
                base = fx.get_scalar(owned[0][0])
                if fx.const_expr(FETCH == 1):
                    base = fx.shuffle_xor(base, 16, WAVE)
                for batch in fx.range_constexpr(count):
                    step = 16 * batch + lane % 16
                    row = m_base + base + step // 8 * 16 + step % 8 * stride
                    pos = first + fx.min(row, rows - 1)
                    route = order[pos]
                    routes[batch] = route
                    row_factors[batch] = scale_a[token(route) if PAIR else pos]
                    if fx.const_expr(not PAIR):
                        mixing[batch] = weights[route]

            if fx.const_expr(EARLY):
                gather(routes, row_factors, mixing)
        elif fx.const_expr(EARLY):
            routed = fx.make_rmem_tensor(SLOTS, fx.Int32)
            row_scales = fx.make_rmem_tensor(SLOTS, fx.Float32)
            route_weights = fx.make_rmem_tensor(SLOTS, fx.Float32)
            for slot in fx.range_constexpr(SLOTS):
                local_row = m_base + fx.get_scalar(owned[slot][0])
                position = first + fx.min(local_row, rows - 1)
                idx = order[position]
                routed[slot] = idx
                if fx.const_expr(META):
                    row_scales[slot], route_weights[slot] = route_values(position)
                else:
                    row_scales[slot] = scale_a[token(idx) if PAIR else position]
                    if fx.const_expr(not PAIR):
                        route_weights[slot] = weights[idx]
        acc.fill(0)
        fetch(expert, 0, 0)
        if fx.const_expr(AHEAD):
            advance()
            if fx.const_expr(AHEAD == 2):
                advance()
            publish(0, True)
            fetch(expert, 1, 1)
            if fx.const_expr(AHEAD == 2):
                advance()
                fetch(expert, 2, 2)
            for loop in range((K // BK - 1 - AHEAD) // UNROLL):
                for off in fx.range_constexpr(UNROLL):
                    step_panel(expert, rows, loop * UNROLL + off + 1, off + 1)
            for off in fx.range_constexpr((K // BK - 1 - AHEAD) % UNROLL):
                step_panel(
                    expert,
                    rows,
                    (K // BK - 1 - AHEAD) // UNROLL * UNROLL + off + 1,
                    off + 1,
                )
            for off in fx.range_constexpr(AHEAD):
                step_panel(
                    expert, rows, K // BK - AHEAD + off, K // BK - AHEAD + off, False
                )
        else:
            publish(0, True)
            for loop in range((K // BK - 1) // UNROLL):
                for off in fx.range_constexpr(UNROLL):
                    step_panel(expert, rows, loop * UNROLL + off + 1, off + 1)
            for off in fx.range_constexpr((K // BK - 1) % UNROLL):
                step_panel(
                    expert, rows, (K // BK - 1) // UNROLL * UNROLL + off + 1, off + 1
                )
        if fx.const_expr(RESIDUE):
            if fx.const_expr(FRINGE & 6):
                last_b = RESIDUE // 32 if FRINGE & 2 else B_GROUPS
                last_a = RESIDUE // 16 if FRINGE & 4 else A_GROUPS
                count_b = BN * last_b
                count_a = BM * last_a
                read_rows = (count_a + NT - 1) // NT
                read_cols = (count_b + NT - 1) // NT
                for j in fx.range_constexpr(read_cols):
                    point = tid + j * NT
                    live = True if (j + 1) * NT <= count_b else point < count_b
                    if live:
                        col = column_base + point // last_b
                        word = point % last_b
                        if fx.const_expr(not FRINGE & 2):
                            word = fx.min(word, fx.Int32(RESIDUE // 32 - 1))
                        chunk = (K - RESIDUE) // 32 + word
                        src = fx.slice(bv, (0, 0, None, expert, col, chunk))
                        fx.copy(read_b, src, fx.slice(target_b, (None, j)))
                groups = RESIDUE // (SCALE_WIDTH * 16)
                chunks = fx.flat_divide(buf_s, (SCALE_WIDTH,))
                for j in fx.range_constexpr(S_LOADS):
                    col = column_base + n_base + lane % 16 + j * 16
                    for unit in fx.range_constexpr(groups):
                        pos = (K - RESIDUE) // (16 * SCALE_WIDTH) + unit
                        src = fx.slice(sv, (0, 0, None, expert, col, pos))
                        fx.copy(
                            read_s,
                            src,
                            fx.slice(
                                chunks, (None, j * (GROUPS // SCALE_WIDTH) + unit)
                            ),
                        )
                for j in fx.range_constexpr(read_rows):
                    point = tid + j * NT
                    live = True if (j + 1) * NT <= count_a else point < count_a
                    if live:
                        pos = first + fx.min(point // last_a, rows - 1)
                        word = point % last_a
                        if fx.const_expr(not FRINGE & 4):
                            word = fx.min(word, fx.Int32(RESIDUE // 16 - 1))
                        chunk = (K - RESIDUE) // 16 + word
                        src = fx.slice(av, (0, None, pos, chunk))
                        fx.copy(read_a, src, fx.slice(target_a, (None, j)))
                if begin(rows) < rows:
                    compute(0, rows, acc)
                sync()
                active_s.store(buf_s.load())
                short_w = fx.flat_divide(rhs, (1, 16 if WIDE else 8))
                short_x = fx.flat_divide(lhs, (1, 16 if WIDE else 8))
                for j in fx.range_constexpr(read_cols):
                    point = tid + j * NT
                    live = True if (j + 1) * NT <= count_b else point < count_b
                    if live:
                        publish_b(
                            short_w, j, point // last_b * B_GROUPS + point % last_b
                        )
                for j in fx.range_constexpr(read_rows):
                    point = tid + j * NT
                    live = True if (j + 1) * NT <= count_a else point < count_a
                    if live:
                        publish_a(
                            short_x, j, point // last_a * A_GROUPS + point % last_a
                        )
                sync()
            else:
                fetch(expert, K // BK, 0, True)
                if begin(rows) < rows:
                    compute(0, rows, acc)
                sync()
                publish(0, True)
            if begin(rows) < rows:
                multiply(0, begin(rows), GM, acc, RESIDUE // 16)
        elif begin(rows) < rows:
            compute((K // BK - 1) % BUFFERS, rows, acc)
        # A tied vector requests adjacent accumulators for dual-issue
        # FMAs. The empty assembly preserves the register contents.
        if fx.const_expr(TIE):
            PACK = TIE
            for i in fx.range_constexpr(COLS * REPS * SLOTS // PACK):
                z = fx.make_rmem_tensor(PACK, fx.Float32)
                for j in fx.range_constexpr(PACK):
                    z[j] = acc[i * PACK + j]
                v = z.load()
                z.store(llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True))
                for j in fx.range_constexpr(PACK):
                    acc[i * PACK + j] = z[j]
        if fx.const_expr(ZIP):
            if fx.const_expr(MASKED):
                paired_output = fx.flat_divide(
                    fx.rocdl.make_buffer_tensor(out, max_size=False), (1, 2)
                )
                pair_store = fx.make_copy_atom(
                    fx.rocdl.BufferCopy32b(DPOL), fx.BFloat16
                )
            else:
                paired_output = fx.flat_divide(out, (1, 2))
                pair_store = fx.make_copy_atom(fx.UniversalCopy32b(), fx.BFloat16)
        elif fx.const_expr(MASKED):
            result = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(out, max_size=False), (1, 1)
            )
            store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(DPOL), fx.BFloat16)
        if fx.const_expr(FETCH and (not EARLY)):
            gather(routes, row_factors, mixing)

        def emit(slot, row, complete):
            pos = first + row if complete else first + fx.min(row, rows - 1)
            if fx.const_expr(FETCH):
                route = broadcast(routes[slot // 16], slot)
                multiplier = broadcast(
                    row_factors[slot // 16].bitcast(fx.Int32), slot
                ).bitcast(fx.Float32)
                if fx.const_expr(not PAIR):
                    coefficient = broadcast(
                        mixing[slot // 16].bitcast(fx.Int32), slot
                    ).bitcast(fx.Float32)
            else:
                route = routed[slot] if EARLY else order[pos]
                if fx.const_expr(META):
                    if fx.const_expr(EARLY):
                        multiplier, coefficient = (
                            row_scales[slot],
                            route_weights[slot],
                        )
                    else:
                        multiplier, coefficient = route_values(pos)
            # Lane n owns n and n + 16. Store both as one 32-bit word.
            if fx.const_expr(ZIP):
                position = pos if SORTED else route
                a_scale = (
                    multiplier
                    if FETCH or META
                    else row_scales[slot]
                    if EARLY
                    else scale_a[pos]
                )
                weight = (
                    coefficient
                    if FETCH or META
                    else route_weights[slot]
                    if EARLY
                    else weights[route]
                )
                for col in fx.range_constexpr(COLS // 2):
                    pair = fx.make_rmem_tensor(2, fx.BFloat16)
                    for j in fx.range_constexpr(2):
                        value = acc[(2 * col + j) * SLOTS + slot] * factor * a_scale
                        pair[j] = _store_bf16(value * weight, PACK_OUT)
                    index = (column_base + n_base) // 2 + col * 16 + lane % 16
                    dest = position
                    if fx.const_expr(MASKED and (not complete)):
                        dest = (row < limit).select(dest, fx.Int32(-1))
                    fx.copy(
                        pair_store,
                        pair,
                        fx.slice(paired_output, (0, None, dest, index)),
                    )
            else:
                for col in fx.range_constexpr(COLS):
                    index = col * SLOTS + slot
                    channel = column_base + n_base + col * 16 + lane % 16
                    if fx.const_expr(PAIR):
                        x_scale = (
                            multiplier
                            if FETCH or META
                            else row_scales[slot]
                            if EARLY
                            else scale_a[token(route)]
                        )
                        g = acc[index] * factor * x_scale
                        u = acc[COLS * SLOTS + index] * factor * x_scale
                        answer = _optimized_activation(g, u, ACT, FAST, ROUND, PACK_OUT)
                        dest = pos
                    else:
                        value = (
                            acc[index]
                            * factor
                            * (
                                multiplier
                                if FETCH or META
                                else row_scales[slot]
                                if EARLY
                                else scale_a[pos]
                            )
                        )
                        weighted = value * (
                            coefficient
                            if FETCH or META
                            else route_weights[slot]
                            if EARLY
                            else weights[route]
                        )
                        answer = _store_bf16(weighted, PACK_OUT)
                        dest = pos if SORTED else route
                    if fx.const_expr(MASKED):
                        at = (
                            dest
                            if complete
                            else (row < limit).select(dest, fx.Int32(-1))
                        )
                        reg = fx.make_rmem_tensor(1, fx.BFloat16)
                        reg[0] = answer
                        fx.copy(store, reg, fx.slice(result, (0, None, at, channel)))
                    else:
                        out[dest, channel] = answer

        def output(complete):
            for slot in fx.range_constexpr(SLOTS):
                row = m_base + fx.get_scalar(owned[slot][0])
                live = True if complete or MASKED else row < limit
                if live:
                    emit(slot, row, complete)

        if fx.const_expr(WHOLE):
            if m_base + GM <= limit:
                output(True)
            else:
                output(False)
        else:
            output(False)


@flyc.jit
def _launch_panel_impl(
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
    stream: fx.Stream,
):
    (
        BM,
        BN,
        _,
        GM,
        GN,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        GRID,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = LAYOUT
    NC = N
    EXTENT = fx.get_scalar(tiles.shape[0])
    GROUPS = EXTENT
    POINTS = NC // BN
    _panel_impl(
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
    ).launch(
        grid=(POINTS, GROUPS, 1) if GRID else (GROUPS * POINTS, 1, 1),
        block=(32 * (BM // GM) * (BN // GN), 1, 1),
        stream=stream,
    )


# Measured layouts for each full call. Use the same label for both projections.

_FIRST, _LAST = 256, 8192
_MODELS = {
    (2048, 256, 512, 8): "Qwen4",
    (2048, 128, 768, 8): "Qwen3",
    (2560, 512, 640, 10): "Qwen3.8",
    (2304, 128, 1152, 8): "Inkling",
    (2816, 128, 704, 8): "Gemma4",
}


class _Panel(NamedTuple):
    """Workgroup tile, wave tile and placement of each operand."""

    bm: int
    bn: int
    bk: int
    gm: int
    gn: int
    xor: bool = True
    masked: bool = False
    tie: int = 0
    wide: bool = False
    lane_scale: bool = False
    sorted_rows: bool = False
    windows: int = 1
    input_policy: int = 0
    weight_policy: int = 0
    scale_policy: int = 0
    unroll: int = 1
    double: bool = False
    reciprocal: bool = False
    rne: bool = False
    fixed_stride: bool = False
    grid_2d: bool = False
    gather: bool = False
    shift: bool = False
    short_store: bool = False
    trim: int = 0
    pairs: int = 0
    lag: int = 0
    placement: int = 0
    fetch: int = 0
    whole: bool = False
    paired_store: bool = False
    cache_scales: bool = False
    ahead: int = 0
    metadata: bool = False
    trans_a: int = 0
    trans_b: int = 0
    stagger: int = 0
    store_policy: int = 0
    extra_buffers: int = 0
    binding: int = 0
    wave_map: int = 0
    short_k: int = 0


class _Split(NamedTuple):
    """Share K64 chunks among waves and combine the partial sums locally."""

    bm: int
    mode: int
    split: int
    tie: bool = False
    share: bool = False
    contiguous: bool = False
    adaptive: bool = False
    fixed_stride: bool = False
    local_fence: bool = False
    load: int = 0


# Measure a whole graph, including both dynamic conversions and reduction.
# Direct and grouped dots use (rows, K16 groups, lanes, strip).
# A wave layout contains (rows, K16 groups, load method, waves).
# The third entry holds both encodings, the final sum and the worklist launch.
# None selects the standard conversion or a stage already fused in the dot.
# fmt: off
_PRESETS = {
    # Qwen4
    "Qwen4-m256": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=3
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, weight_policy=5,
            fixed_stride=True, gather=True, short_store=True, store_policy=3, binding=10
        )),
        ((128, False, False), (64, True, False), (2, 32, False), (512, True, True)),
    ),
    "Qwen4-m512": (
        ("striped", _Split(
            48, 2, 2, tie=True, share=True, contiguous=True, adaptive=True,
            fixed_stride=True, local_fence=True, load=6
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, fixed_stride=True, gather=True, short_store=True,
            store_policy=7, binding=10
        )),
        ((96, True, False), (64, True, False), (2, 64, True), (512, True, True)),
    ),
    "Qwen4-m1024": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, unroll=2, reciprocal=True, rne=True, grid_2d=True, gather=True,
            short_store=True, cache_scales=True, stagger=16, store_policy=7
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            input_policy=5, weight_policy=5, gather=True, fetch=2, store_policy=7
        )),
        ((192, False, False), (32, False, False, 4, 1), (2, 64, True, 7), (512, True, True)),
    ),
    "Qwen4-m2048": (
        ("panel", _Panel(
            128, 64, 128, 32, 16, xor=False, tie=4, weight_policy=5, reciprocal=True,
            rne=True, grid_2d=True, shift=True, short_store=True, lag=1
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, weight_policy=5, scale_policy=5,
            gather=True, fetch=2, whole=True, store_policy=2
        )),
        ((256, False, False), (64, True, False), (4, 32, True), (512, True, True)),
    ),
    "Qwen4-m4096": (
        ("panel", _Panel(
            144, 64, 128, 48, 16, tie=8, lane_scale=True, reciprocal=True, rne=True,
            fixed_stride=True, short_store=True, trans_a=2, trans_b=2
        )),
        ("panel", _Panel(
            64, 128, 64, 16, 64, masked=True, lane_scale=True, windows=4, weight_policy=5,
            fixed_stride=True, gather=True, short_store=True, store_policy=4, binding=12
        )),
        ((256, False, False), (64, False, False), (2, 32, False), (512, False, True, 81920)),
    ),
    "Qwen4-m8192": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, tie=8, lane_scale=True, reciprocal=True, rne=True,
            fixed_stride=True, grid_2d=True, shift=True, short_store=True, trim=2
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, sorted_rows=True, windows=8,
            weight_policy=5, scale_policy=5, gather=True, fetch=1, whole=True,
            paired_store=True, store_policy=4
        )),
        (None, (32, False, False), (4, 32, False), (1024, False, True, 81920)),
    ),
    # Qwen3
    "Qwen3-m256": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=7
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, lane_scale=True, sorted_rows=True,
            weight_policy=5, fixed_stride=True, gather=True, short_store=True,
            store_policy=7, binding=14
        )),
        ((96, True, False), (96, False, False), (2, 32, True), (512, True, True)),
    ),
    "Qwen3-m512": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=3
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, lane_scale=True, sorted_rows=True,
            weight_policy=5, fixed_stride=True, gather=True, short_store=True,
            store_policy=3, binding=11
        )),
        ((256, True, False), (96, False, False), (2, 32, False), (512, True, True)),
    ),
    "Qwen3-m1024": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, tie=8, lane_scale=True, weight_policy=5, reciprocal=True,
            rne=True, fixed_stride=True, short_store=True, stagger=2
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
            short_store=True, trim=1, metadata=True
        )),
        ((256, False, False), (96, False, False), (2, 32, False), (512, False, True)),
    ),
    "Qwen3-m2048": (
        ("panel", _Panel(
            144, 64, 128, 48, 16, tie=8, wide=True, weight_policy=5, reciprocal=True,
            rne=True, fixed_stride=True, grid_2d=True, gather=True, shift=True,
            short_store=True, pairs=3
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, tie=8, lane_scale=True, windows=2, weight_policy=5,
            fixed_stride=True, grid_2d=True, gather=True, short_store=True
        )),
        ((128, True, True), (96, False, False), (4, 32, False), (512, True, True)),
    ),
    "Qwen3-m4096": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            shift=True, short_store=True, store_policy=2
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, windows=4, gather=True,
            fetch=1, whole=True, store_policy=2
        )),
        ((256, True, False), (64, True, False), (4, 32, False), (1024, False, True, 81920)),
    ),
    "Qwen3-m8192": (
        ("panel", _Panel(
            128, 64, 128, 64, 16, tie=8, wide=True, lane_scale=True, unroll=2,
            reciprocal=True, rne=True, fixed_stride=True, grid_2d=True, shift=True,
            short_store=True, pairs=3
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, windows=8, gather=True,
            fetch=1, paired_store=True
        )),
        ((256, False, True), (64, True, False), (4, 64, False), (512, False, True, 81920)),
    ),
    # Qwen3.8
    "Qwen3.8-m256": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, lane_scale=True, weight_policy=5, scale_policy=5, unroll=2,
            fixed_stride=True, gather=True, cache_scales=True
        )),
        ("panel", _Panel(
            48, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            windows=2, weight_policy=5, gather=True, short_store=True, store_policy=3
        )),
        ((320, True, False), (96, False, False), (2, 32, False), (1024, False, True)),
    ),
    "Qwen3.8-m512": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, unroll=2, fixed_stride=True, gather=True, cache_scales=True,
            store_policy=7
        )),
        ("panel", _Panel(
            32, 64, 128, 16, 16, masked=True, tie=8, sorted_rows=True, windows=2,
            weight_policy=5, scale_policy=5, fixed_stride=True, grid_2d=True, ahead=2,
            store_policy=7
        )),
        ((320, True, False), (96, False, False), (4, 32, True), (512, True, True)),
    ),
    "Qwen3.8-m1024": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, unroll=2, fixed_stride=True, gather=True, cache_scales=True,
            store_policy=3
        )),
        ("panel", _Panel(
            32, 64, 128, 16, 16, masked=True, tie=8, sorted_rows=True, windows=2,
            weight_policy=5, scale_policy=5, fixed_stride=True, grid_2d=True, ahead=2,
            metadata=True, store_policy=3
        )),
        ((320, True, False), (96, True, False), (4, 32, True), (1024, True, True)),
    ),
    "Qwen3.8-m2048": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, lane_scale=True, weight_policy=5, reciprocal=True, rne=True,
            fixed_stride=True, gather=True, short_store=True, binding=11
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, sorted_rows=True, windows=4, weight_policy=5,
            scale_policy=5, fetch=1, whole=True, paired_store=True, store_policy=7
        )),
        ((320, True, False), (96, False, False), (2, 64, True), (1024, False, True, 81920)),
    ),
    "Qwen3.8-m4096": (
        ("panel", _Panel(
            96, 64, 64, 96, 16, tie=8, lane_scale=True, reciprocal=True, rne=True,
            fixed_stride=True, grid_2d=True, short_store=True, lag=1
        )),
        ("panel", _Panel(
            96, 128, 128, 48, 32, masked=True, windows=5, gather=True, fetch=1, whole=True,
            store_policy=2, extra_buffers=2
        )),
        ((320, True, False), None, (4, 32, True), (1024, False, True, 81920)),
    ),
    "Qwen3.8-m8192": (
        ("panel", _Panel(
            96, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, reciprocal=True,
            rne=True, fixed_stride=True, short_store=True
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            windows=10, weight_policy=2, gather=True, fetch=2, whole=True, paired_store=True,
            store_policy=2
        )),
        ((320, True, False), (64, False, False), (4, 128, True), None),
    ),
    # Inkling
    "Inkling-m256": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, unroll=2, reciprocal=True, rne=True, grid_2d=True, gather=True,
            short_store=True, cache_scales=True, ahead=1, stagger=16, store_policy=7
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=3, short_k=7
        )),
        ((288, False, False), (160, False, False, 7, 2), (2, 64, True, 7), (512, True, True)),
    ),
    "Inkling-m512": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            shift=True, short_store=True, trim=1, store_policy=7
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, store_policy=7, wave_map=2
        )),
        ((288, True, False), (160, False, False), (2, 32, False), (512, True, True)),
    ),
    "Inkling-m1024": (
        ("panel", _Panel(
            64, 64, 64, 32, 16, tie=8, lane_scale=True, reciprocal=True, rne=True
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, tie=8, lane_scale=True, sorted_rows=True, weight_policy=5,
            fixed_stride=True, gather=True, paired_store=True, metadata=True
        )),
        ((288, False, False), (256, False, False), (2, 32, False), (512, False, True)),
    ),
    "Inkling-m2048": (
        ("panel", _Panel(
            192, 64, 128, 48, 16, tie=8, lane_scale=True, weight_policy=5, scale_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, grid_2d=True, shift=True,
            short_store=True
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, windows=2,
            weight_policy=5, gather=True, fetch=1, whole=True, store_policy=2, extra_buffers=1
        )),
        ((288, True, False), (160, False, False), (4, 32, True), (512, True, True)),
    ),
    "Inkling-m4096": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, tie=8, lane_scale=True, reciprocal=True, rne=True,
            fixed_stride=True, shift=True, short_store=True
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, windows=3,
            weight_policy=5, gather=True, fetch=1, store_policy=2
        )),
        ((288, False, False), (160, True, False), (4, 32, True), (512, False, True, 81920)),
    ),
    "Inkling-m8192": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, tie=8, lane_scale=True, reciprocal=True, rne=True,
            fixed_stride=True, short_store=True, wave_map=12
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, tie=8, windows=9, weight_policy=5,
            scale_policy=5, fetch=2, paired_store=True, store_policy=2
        )),
        ((288, True, False), (96, False, False), (4, 32, True), (1024, False, True, 81920)),
    ),
    # Gemma4
    "Gemma4-m256": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, gather=True, short_store=True,
            store_policy=7, binding=12
        )),
        ("panel", _Panel(
            32, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            windows=2, weight_policy=5, gather=True, short_store=True, store_policy=7
        )),
        ((352, True, False), (96, False, False), (4, 32, True), (512, True, True)),
    ),
    "Gemma4-m512": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, gather=True, short_store=True,
            store_policy=7, binding=10
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            windows=2, weight_policy=5, fixed_stride=True, grid_2d=True, store_policy=7
        )),
        ((352, True, False), (96, False, False), (2, 64, True), (512, True, True)),
    ),
    "Gemma4-m1024": (
        ("panel", _Panel(
            64, 64, 64, 32, 16, masked=True, tie=8, lane_scale=True, fetch=1, store_policy=2
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=4, sorted_rows=True, weight_policy=5,
            fixed_stride=True, gather=True, short_store=True, metadata=True, store_policy=2
        )),
        ((352, True, False), (96, True, False), (8, 32, False), (512, True, True)),
    ),
    "Gemma4-m2048": (
        ("panel", _Panel(
            192, 64, 128, 48, 16, tie=8, lane_scale=True, weight_policy=1, scale_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, grid_2d=True, shift=True,
            short_store=True, lag=1, placement=2
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, sorted_rows=True, windows=2,
            weight_policy=5, scale_policy=5, gather=True, fetch=2, whole=True,
            paired_store=True, store_policy=2, extra_buffers=1
        )),
        ((352, False, False), (96, True, False), (4, 64, False), (512, True, True)),
    ),
    "Gemma4-m4096": (
        ("panel", _Panel(
            128, 64, 128, 64, 16, tie=8, wide=True, lane_scale=True, weight_policy=1,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            shift=True, short_store=True, pairs=3
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, tie=8, windows=11, unroll=2, double=True,
            gather=True, fetch=2, whole=True, paired_store=True, store_policy=4
        )),
        ((160, False, True), None, (4, 32, True), None),
    ),
    "Gemma4-m8192": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, tie=8, lane_scale=True, reciprocal=True, rne=True,
            fixed_stride=True, short_store=True, wave_map=12
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, tie=8, windows=11, unroll=2, double=True,
            gather=True, fetch=2, whole=True, store_policy=6, extra_buffers=2
        )),
        ((352, False, False), (64, False, False), (4, 32, False), (512, False, True, 81920)),
    ),
}
# fmt: on


def _generic(t, h, e, i, top):
    tile = ("panel", _Panel(32, 32, 64, 16, 16, masked=True, tie=8))
    return tile, tile, (None, None, (min(8, (h & -h) // 32), 0, False), None)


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
    t, h, e, i, top = shape
    r = t * top
    (_, g), (down, d), post = _preset(shape)
    windows = d.windows if down == "panel" else 1
    spec = [
        ("x8", (t, h), torch.float8_e4m3fn),
        ("sx", (t,), torch.float32),
        ("mid", (r, i), torch.bfloat16),
        ("mid8", (r, i), torch.float8_e4m3fn),
        ("sm", (2 * r if down == "panel" and d.metadata else r,), torch.float32),
        ("parts", (r, h // windows), torch.bfloat16),
    ]
    gm, dm = g[0], d[0]
    if (
        (r > 1024 or e >= 1024)
        and not (post[3] and r <= (post[3][3] if len(post[3]) > 3 else 16384))
    ) or (down == "panel" and d.sorted_rows):
        spec.extend(
            [
                ("counts", (e,), torch.int32),
                ("offsets", (e,), torch.int32),
                ("ordinals", (r,), torch.int32),
            ]
        )
    spec.extend(
        [
            ("order", (r,), torch.int32),
            ("total", (3,), torch.int32),
            ("gate", (tile_capacity(r, e, gm), 3), torch.int32),
        ]
    )
    if gm != dm:
        spec.append(("down", (tile_capacity(r, e, dm), 3), torch.int32))
    if down == "panel":
        for slot in range(d.extra_buffers):
            spec.append((f"back{slot}", (r, h // windows), torch.bfloat16))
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
    if kind == "panel":
        _launch_panel_impl(*operands, stream)
    elif kind == "striped":
        _launch_stripe_impl(*operands, stream)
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
    gate, down, (before, between, reduction, setup) = _preset(shape)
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
        merged = False
        if setup and t * top <= (setup[3] if len(setup) > 3 else 16384):
            nt, retain, merged = setup[:3]
            inverse = down[0] == "panel" and down[1].sorted_rows
            gt = storage["gate"]
            dt = storage.get("down", gt)
            style = (16 * int(before[2]) + 8 * int(before[1])) if before else 8
            _launch_front_impl(
                x,
                storage["x8"],
                storage["sx"],
                ids,
                storage["order"],
                gt,
                dt,
                storage["total"],
                storage.get("ordinals", ids),
                t * top,
                e,
                gate[1][0],
                down[1][0],
                h,
                style,
                nt,
                retain and t * top <= nt * 32,
                merged,
                inverse,
                stream,
            )
        else:
            gt, dt = _schedule(
                storage,
                ids,
                e,
                gate[1][0],
                down[1][0],
                stream,
                down[0] == "panel" and down[1].sorted_rows,
            )
        order, total = storage["order"], storage["total"]
        a, sa = storage["x8"], storage["sx"]
        if not merged:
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
        b, sb = storage["mid8"], storage["sm"]
        if down[0] == "panel" and down[1].metadata:
            _launch_metadata_impl(mid, b, sb, order, weights, total, i, between, stream)
        else:
            _convert(mid, b, sb, i, between, stream)
        parts = storage["parts"]
        if len(reduction) == 3:
            reduction = (*reduction, 0)
        width, threads, _, _ = reduction
        windows = down[1].windows if down[0] == "panel" else 1
        sorted_rows = down[0] == "panel" and down[1].sorted_rows
        stripe = 0
        locations = storage["ordinals"] if sorted_rows else ids
        paired = down[0] == "panel" and down[1].paired_store
        reduction = (*reduction, sorted_rows, stripe, paired)
        # Reduce a contiguous set of channels before reusing the
        # same route scratch for the next set.
        span = h // windows
        extra = down[1].extra_buffers if down[0] == "panel" else 0
        if extra:
            # Let the next down slice overlap this reduction. Keep its storage
            # live until the reduction has signalled completion on the side stream.
            primary = torch.cuda.current_stream()
            reducer = torch.cuda.Stream(device=x.device)
            finish = fx.Stream(reducer)
            completed = [None] * (1 + extra)
            targets = [parts] + [storage[f"back{index}"] for index in range(extra)]
        else:
            finish = stream
        for start in range(0, h, span):
            stop = start + span
            if extra:
                slot = (start // span) % (1 + extra)
                parts = targets[slot]
                if completed[slot] is not None:
                    primary.wait_event(completed[slot])
            _project(
                down,
                b,
                sb,
                w2[:, start:stop],
                s2[:, start:stop],
                g2,
                order,
                dt,
                total,
                weights,
                parts,
                span,
                i,
                top,
                DOWN,
                e,
                stream,
            )
            if threads:
                if extra:
                    reducer.wait_stream(primary)
                _launch_finish_impl(
                    parts,
                    locations,
                    out[:, start:stop],
                    e,
                    span,
                    top,
                    reduction,
                    finish,
                )
                if extra:
                    completed[slot] = reducer.record_event()
            else:
                _launch_reduce_impl(parts, ids, out, e, h, top, width, stream)
        if extra:
            primary.wait_stream(reducer)
    if supplied:
        torch.autograd.graph.increment_version(out)
    return out


def solve():
    args = make_inputs(173, 256, 4, 128, 2)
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
