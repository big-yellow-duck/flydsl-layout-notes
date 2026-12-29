# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 4 · compute a complete gated layer with FP8 operands and NVFP4 checkpoints."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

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
    if 2 * experts * hidden * intermediate >= 2**31:
        raise ValueError(
            "Expanded gate/up projection must fit a signed 32-bit byte offset"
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
    # Each workgroup converts one BF16 row to FP8 in increasing K order.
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
            start = j * 4
            step = 1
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
        # TODO 1. Find the flattened router slot for this token.
        route = None
        if route is None:
            raise NotImplementedError("Fill in route.")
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
            order[offsets[expert] + ordinals[route]] = route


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


def _schedule(storage, ids, e, gm, dm, stream):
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


LANE_K = 8


@flyc.kernel
def _expand_impl(packed: fx.Tensor, out: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr):
    src = fx.make_view(fx.get_iter(packed), fx.make_layout((n, k // 2), (k // 2, 1)))
    dst = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    inputs = fx.flat_divide(src, (1, LANE_K // 2))
    outputs = fx.flat_divide(dst, (1, LANE_K))
    row = fx.block_idx.x
    lane = fx.block_idx.y * 32 + fx.thread_idx.x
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
    blocks = fx.ceildiv(k, 32 * LANE_K).value
    _expand_impl(packed, out, n, k).launch(
        grid=(n, blocks, 1), block=(32, 1, 1), stream=stream
    )


@flyc.kernel
def _wave_impl(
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
    BM: fx.Constexpr,
):
    # Each wave reads the same K16 scale for both halves of a channel.
    STEPS = 4
    PAIR = ACT != DOWN
    BANDS = BM // 16
    COLS = 2 if PAIR else 1
    tile = fx.block_idx.x // (N // 16)
    lane = fx.thread_idx.x
    half = lane // 16
    if tile < total[0 if PAIR else 1]:
        expert, first, rows = tiles[tile, 0], tiles[tile, 1], tiles[tile, 2]
        channel = (fx.block_idx.x % (N // 16)) * 16 + lane % 16
        factor = factors[expert]
        a_words = fx.flat_divide(a, (1, 8))
        b_words = fx.flat_divide(w, (1, 1, 8))
        sa = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN)
        sb = sa
        # A model determines the fragment layout, without reading its storage.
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
        for stage in range(K // (16 * STEPS)):
            for j in fx.range_constexpr(STEPS):
                group = stage * STEPS + j
                word = 2 * group + half
                for band in fx.range_constexpr(BANDS):
                    src = fx.slice(a_words, (0, None, indices[band], word))
                    fx.copy(sa, src, fx.slice(left, (None, band, 0)))
                for col in fx.range_constexpr(COLS):
                    n = channel + col * N
                    src_b = fx.slice(b_words, (0, 0, None, expert, n, word))
                    fx.copy(sb, src_b, b)
                    partial.fill(0)
                    fx.gemm(atom, partial, left, b, partial)
                    scale = _scale_value(scales[expert, n, group].to(fx.Int32))
                    for slot in fx.range_constexpr(8 * BANDS):
                        index = col * 8 * BANDS + slot
                        acc[index] = _fma(partial[slot], scale, acc[index])

        # The output lane owns eight rows in each band of sixteen.
        copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        writer = fx.make_tiled_copy_C(copy, mma).get_slice(lane)
        coords = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((BM, 16))
        )
        owned = writer.partition_D(coords)
        for slot in fx.range_constexpr(8 * BANDS):
            row = fx.get_scalar(owned[slot][0])
            if row < rows:
                pos = first + row
                route = order[pos]
                if fx.const_expr(PAIR):
                    x_scale = scale_a[route // TOP]
                    g = acc[slot] * factor * x_scale
                    u = acc[8 * BANDS + slot] * factor * x_scale
                    out[pos, channel] = _activate_and_mul(g, u, ACT)
                else:
                    value = acc[slot] * factor * scale_a[pos]
                    out[route, channel] = (value * weights[route]).to(fx.BFloat16)


@flyc.jit
def _launch_wave_impl(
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
    BM: fx.Constexpr,
    stream: fx.Stream,
):
    _wave_impl(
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
        BM,
    ).launch(
        grid=(fx.get_scalar(tiles.shape[0]) * (N // 16), 1, 1),
        block=(32, 1, 1),
        stream=stream,
    )


def _rows(routes, experts):
    return 16 if routes <= 16 * experts else 32 if routes <= 32 * experts else 64


def _workspace_spec(shape):
    t, h, e, i, top = shape
    r = t * top
    rows = _rows(r, e)
    return [
        ("x8", (t, h), torch.float8_e4m3fn),
        ("sx", (t,), torch.float32),
        ("mid", (r, i), torch.bfloat16),
        ("mid8", (r, i), torch.float8_e4m3fn),
        ("sm", (r,), torch.float32),
        ("parts", (r, h), torch.bfloat16),
        ("counts", (e,), torch.int32),
        ("offsets", (e,), torch.int32),
        ("ordinals", (r,), torch.int32),
        ("order", (r,), torch.int32),
        ("total", (3,), torch.int32),
        ("gate", (tile_capacity(r, e, rows), 3), torch.int32),
        ("w1", (e, 2 * i, h), torch.float8_e4m3fn),
        ("w2", (e, h, i), torch.float8_e4m3fn),
    ]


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
    """Run two routed W8A8 projections, weight the slots and sum in FP32."""
    supplied = out is not None
    s1 = s1.view(torch.uint8) if s1.dtype == torch.float8_e4m3fn else s1
    s2 = s2.view(torch.uint8) if s2.dtype == torch.float8_e4m3fn else s2
    out, shape, workspace, buffers = prepare(
        x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, workspace
    )
    t, h, e, i, top = shape
    if not t:
        return out
    act = _gate_activation(activation)
    rows = _rows(t * top, e)
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream())
        storage = scratch(_workspace_spec(shape), x.device, workspace, buffers)
        for name, tensor in buffers.items():
            if tensor.data_ptr() % 16:
                raise ValueError(f"{name} must be 16-byte aligned")
        a, sa = storage["x8"], storage["sx"]
        mid, b, sb = storage["mid"], storage["mid8"], storage["sm"]
        parts = storage["parts"]
        gate, down = _schedule(storage, ids, e, rows, rows, stream)
        order, total = storage["order"], storage["total"]
        _launch_expand_impl(
            w1.view(e * 2 * i, h // 2),
            storage["w1"].view(torch.uint8).view(e * 2 * i, h),
            e * 2 * i,
            h,
            stream,
        )
        _launch_expand_impl(
            w2.view(e * h, i // 2),
            storage["w2"].view(torch.uint8).view(e * h, i),
            e * h,
            i,
            stream,
        )
        w1, w2 = storage["w1"], storage["w2"]
        _launch_quantize_impl(x, a, sa, h, stream)
        _launch_wave_impl(
            a,
            sa,
            w1,
            s1,
            g1,
            order,
            gate,
            total,
            weights,
            mid,
            i,
            h,
            top,
            act,
            rows,
            stream,
        )
        _launch_quantize_impl(mid, b, sb, i, stream)
        _launch_wave_impl(
            b,
            sb,
            w2,
            s2,
            g2,
            order,
            down,
            total,
            weights,
            parts,
            h,
            i,
            top,
            DOWN,
            rows,
            stream,
        )
        width = min(8, (h & -h) // 32)
        _launch_reduce_impl(parts, ids, out, e, h, top, width, stream)
    if supplied:
        torch.autograd.graph.increment_version(out)
    return out


def solve():
    args = make_inputs(21, 256, 4, 128, 2)
    args[-1][:18, 0] = 1
    args[-1][-1, :] = -1
    args[-1][1, 1] = 4
    args[0][2] = 0
    out = torch.empty_like(args[0])
    for activation in ("silu", "gelu_tanh", ("situ", 7.0, 7.0)):
        expected = reference(*args, activation=activation)
        result = moe_nvfp4(*args, out=out, activation=activation)
        assert result is out
        torch.testing.assert_close(out, expected, atol=0.008, rtol=0.018)
        assert (out[-1] == 0).all() and (out[2] == 0).all()
    return "Checked both W8A8 projections, a zero token and invalid slots."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
