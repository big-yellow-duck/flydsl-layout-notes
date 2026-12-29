# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Two-launch RDNA 4 decode with optional persistent palettes for frozen NVFP4 experts."""

import math
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from palettes import MODES, validate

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


def _insert_sign(source, magnitude):
    mask = fx.Uint32(0x80808080)
    return fx.Uint32(
        llvm.inline_asm(
            fx.Uint32.ir_type,
            [mask.ir_value(), source.ir_value(), magnitude.ir_value()],
            "v_bfi_b32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _weight_codes(word, method):
    # With the binary point moved by six places the eight magnitudes
    # 0, 1/2, 1, 3/2, 2, 3, 4, 6 map to 0x00, 0x04, ..., 0x1c.
    # Preserve the sign bit (including signed zero) and restore the six
    # exponent bits in FP32 only after accumulating the K16 partials.
    if method == 0:
        return _lookup(word)
    if method == 3:
        low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
        even = fx.Uint32(fx.rocdl.perm_b32(high, low, word & 0x07070707))
        odd = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707))
        return _insert_sign(word << 4, even), _insert_sign(word, odd)
    if method in (4, 7):
        even = (word & 0x07070707) << 2
        odd = (word & 0x70707070) >> 2
        return even | ((word & 0x08080808) << 4), odd | (word & fx.Uint32(0x80808080))
    even = (word << 2) & 0x1C1C1C1C
    odd = (word >> 2) & 0x1C1C1C1C
    if method in (2, 6):
        return _insert_sign(word << 4, even), _insert_sign(word, odd)
    return even | ((word << 4) & fx.Uint32(0x80808080)), odd | (
        word & fx.Uint32(0x80808080)
    )


def _restore_value(val, method):
    if method in (1, 2, 4):
        return val * 64.0
    return val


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


def _pack_fp8(a, b, c, d):
    pair = fx.Uint32(
        fx.rocdl.cvt_pk_fp8_f32(fx.Uint32.ir_type, a, b, fx.Uint32(0), False)
    )
    return fx.Uint32(fx.rocdl.cvt_pk_fp8_f32(fx.Uint32.ir_type, c, d, pair, True))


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


def _subgroup_peer(x, step, style):
    if step < 16:
        bits = x.bitcast(fx.Int32).ir_value()
        mask = 0x160 + step
        peer = fx.rocdl.update_dpp(bits.type, bits, bits, mask, 15, 15, True)
        return fx.Int32(peer).bitcast(fx.Float32)
    if style & 4:
        bits = x.bitcast(fx.Int32).ir_value()
        low = fx.Int32(0x76543210).ir_value()
        high = fx.Int32(-0x01234568).ir_value()
        peer = fx.rocdl.permlanex16(bits.type, bits, bits, low, high, True, False)
        return fx.Int32(peer).bitcast(fx.Float32)
    return fx.shuffle_xor(x, step, WAVE)


def _subgroup_sum(x, sub, style):
    for bit in fx.range_constexpr(sub.bit_length() - 1):
        x = x + _subgroup_peer(x, 1 << bit, style)
    return x


def _peak_pair(x, y):
    return fx.Uint32(
        llvm.inline_asm(
            fx.Uint32.ir_type,
            [x.ir_value(), y.ir_value()],
            "v_pk_max_u16 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _reciprocal(value):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type, "llvm.amdgcn.rcp.f32", [value.ir_value()], [], []
        )
    )


def _rne_bits(value):
    bits = value.bitcast(fx.Uint32)
    return bits + 0x7FFF + ((bits >> 16) & 1)


def _rounded(value, short):
    if short:
        return (_rne_bits(value) & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)
    return value.to(fx.BFloat16).to(fx.Float32)


def _store_bf16(value, short):
    if short:
        return (_rne_bits(value) >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
    return value.to(fx.BFloat16)


def _fast_cap(x, beta):
    z = fx.absf(x) * (1.0 / beta)
    v = fx.exp2(z * (-2.0 * math.log2(math.e)))
    capped = fx.copysign((1.0 - v) * _reciprocal(1.0 + v) * beta, x)
    return (z < 2.0**-12).select(x, capped)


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


def _rescale(val, expert, scale, policy):
    if policy & 1:
        return val * (expert * scale)
    return val * expert * scale


def _weighted(val, expert, scale, wt, policy):
    if policy < 2:
        return _rescale(val, expert, scale, policy) * wt
    if policy == 2:
        return val * (expert * scale * wt)
    if policy == 3:
        return (val * expert) * (scale * wt)
    return val * (expert * (scale * wt))


def _capped(x, beta, positive):
    # beta*tanh(x/beta) = beta*(2*sigmoid(2*x/beta)-1).
    # At small x the linear term avoids cancellation.
    a = fx.absf(x) if positive else x
    denom = 1.0 + fx.exp2(a * (-2.0 * math.log2(math.e) / beta))
    value = _fma(_reciprocal(denom), fx.Float32(2.0 * beta), fx.Float32(-beta))
    if positive:
        value = fx.copysign(value, x)
    return (fx.absf(x) < beta * (2.0**-12)).select(x, value)


def _output_pair(g, u, act, fast, short, store, policy):
    kind, beta, linear = act
    mode = policy >> 1
    if mode == 0 or kind == "silu":
        return _optimized_activation(g, u, act, fast, short, store)
    gate = _rounded(g, short)
    up = _rounded(u, short)
    if kind == "situ":
        if not (2.0**-60 <= beta <= 2.0**60) or (
            linear > 0 and not (2.0**-60 <= linear <= 2.0**60)
        ):
            return _optimized_activation(g, u, act, fast, short, store)
        denom = 1.0 + fx.exp2(gate * (-math.log2(math.e)))
        clipped = _capped(gate, beta, mode == 2)
        if linear > 0:
            up = _capped(up, linear, mode == 2)
        return _store_bf16(clipped * _reciprocal(denom) * up, store)
    constant = -math.log2(math.e) * math.sqrt(8.0 / math.pi)
    if mode == 1:
        arg = gate * _fma(
            gate * gate, fx.Float32(constant * 0.044715), fx.Float32(constant)
        )
    else:
        arg = (gate * constant) * _fma(
            gate * gate, fx.Float32(0.044715), fx.Float32(1.0)
        )
    result = gate * _reciprocal(1.0 + fx.exp2(arg))
    return _store_bf16(_rounded(result, short) * up, store)


def _read_row(table, expert, key, buffer):
    # Four words. Magnitudes 0–3, magnitudes 4–7, block residual,
    # and a second residual with the expert multiplier already applied.
    if buffer:
        table = fx.rocdl.make_buffer_tensor(table, max_size=False)
    atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if buffer else fx.UniversalCopy128b(), fx.Int32
    )
    src = fx.slice(table, (expert, key, None))
    entry = fx.make_rmem_tensor(4, fx.Int32)
    fx.copy(atom, src, entry)
    return entry.load()


def _map_fp8(word, low, high):
    # A sign bit is independent of the power of two used by this row.
    even = fx.Uint32(fx.rocdl.perm_b32(high, low, word & 0x07070707))
    odd = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707))
    return _insert_sign(word << 4, even), _insert_sign(word, odd)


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
    table: fx.Tensor,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
):
    _, VEC, SUB, MODE, KIND, USE_BUFFER = LAYOUT
    PAIR = ACT != DOWN
    POLICY = (-MODE if PAIR else MODE) - 1
    SUBGROUP = (POLICY >> 34) & 31
    TAIL = (POLICY >> 31) & 7
    CODE = (POLICY >> 28) & 7 if KIND in (0, 3) else 0
    MULT = 1 << (POLICY // 64 % 4)
    SHORT = POLICY // 256 % 2
    INTERLEAVE = POLICY // 512 % 2
    STATIC = POLICY // 65536 % 2
    GRID = POLICY // 131072 % 2
    PREFETCH = POLICY // 262144 % 2
    W_FIRST = POLICY // 524288 % 2
    BARRIER = POLICY // 1048576 % 2
    NEXT = POLICY // 2097152 % 8
    EARLY = POLICY // 16777216 % 2
    RANGES = 1 << (POLICY // 33554432 % 4)
    LATE = POLICY // 134217728 % 2
    COLS = MULT * (2 if PAIR else 1)
    WPOL = POLICY // 1024 % 8
    SPOL = POLICY // 8192 % 8
    BUFFER = POLICY & 1 != 0
    REPEAT = (1 << (POLICY // 2 % 4)) if PAIR else 1
    STRIP = (0, 8, 32, 128)[POLICY // 8 % 4] if PAIR else 0
    GROUP = WAVE // SUB
    PEERS = SUBGROUP & 7
    CHAINS = 1 << (SUBGROUP >> 3)
    SLOTS = (
        1
        if PAIR
        else ((TOP + GROUP - 1) // GROUP) * GROUP
        if POLICY & 32
        else (1 << (TOP - 1).bit_length())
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
    limb = tid % SUB
    slot = tid // SUB % SLOTS
    BASE = N // MULT
    work = fx.block_idx.x * REPEAT + thread // (WAVE * WAVES)
    if fx.const_expr(GRID):
        row = fx.block_idx.y
        channel = work * CHANNELS + tid // WIDTH
    elif fx.const_expr(STRIP > 0):
        R = fx.get_scalar(ids.shape)
        span = min(STRIP, (BASE // CHANNELS) & -(BASE // CHANNELS))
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
    # In expert mode the table is uniform across the entire K loop.
    if fx.const_expr(KIND == 4):
        header = _read_row(table, expert, fx.Int32(0), USE_BUFFER)
        factor = fx.Int32(header[3]).bitcast(fx.Float32)
    elif fx.const_expr(KIND in (2, 3)):
        factor = fx.Float32(1.0)
    else:
        factor = factors[expert]
    if fx.const_expr(CODE >= 5):
        factor = factor * 64.0
    coeff = weights[route]

    def prefetch():
        # Read a prefix of the next matrix for this same expert.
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
        LIMIT = min(CHUNKS, 256 << (NEXT - 1))
        WAVE_COUNT = BASE * SUB
        for j in fx.range_constexpr((LIMIT + WAVE_COUNT - 1) // WAVE_COUNT):
            rank = j * WAVE_COUNT + channel * SUB + limb
            live = True if WAVE_COUNT * (j + 1) <= LIMIT else rank < LIMIT
            if fx.const_expr(LATE and WAVE_COUNT > LIMIT):
                rank = channel * SUB + limb - (WAVE_COUNT - LIMIT)
                live = rank >= 0
            if live:
                loc = (rank // (LIMIT // RANGES)) * START + rank % (LIMIT // RANGES)
                reg = fx.make_rmem_tensor(16, fx.Uint8)
                fx.copy(atom, fx.slice(vector, (0, None, expert, loc)), reg)
                v = reg.load().bitcast(fx.Uint32)
                llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True)

    if fx.const_expr(NEXT and EARLY):
        prefetch()
    if fx.const_expr(STATIC):
        ROWS = 2 * N if PAIR else N
        w = fx.make_view(
            fx.get_iter(w),
            fx.make_layout((E, ROWS, K // 2), (ROWS * (K // 2), K // 2, 1)),
        )
        scales = fx.make_view(
            fx.get_iter(scales),
            fx.make_layout((E, ROWS, K // 16), (ROWS * (K // 16), K // 16, 1)),
        )
        a = fx.make_view(
            fx.get_iter(a), fx.make_layout((fx.get_scalar(a.shape[0]), K), (K, 1))
        )
        out = fx.make_view(
            fx.get_iter(out), fx.make_layout((fx.get_scalar(out.shape[0]), N), (N, 1))
        )
    if fx.const_expr(BUFFER):
        av = fx.flat_divide(a, (1, 16))
        bv = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(w, max_size=False), (1, 1, 8 * VEC)
        )
        sv = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, VEC)
        )
        read_a = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        read_w = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(WPOL) if VEC > 1 else fx.rocdl.BufferCopy64b(WPOL),
            fx.Uint8,
        )
        read_s = fx.make_copy_atom(
            fx.rocdl.BufferCopy8b(SPOL)
            if VEC == 1
            else fx.rocdl.BufferCopy16b(SPOL)
            if VEC == 2
            else fx.rocdl.BufferCopy32b(SPOL),
            fx.Uint8,
        )
    else:
        av = fx.flat_divide(a, (1, 16))
        bv = fx.flat_divide(w, (1, 1, 8 * VEC))
        sv = fx.flat_divide(scales, (1, 1, VEC))
        read_a = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        read_w = fx.make_copy_atom(fx.UniversalCopy(128 if VEC > 1 else 64), fx.Uint8)
        read_s = fx.make_copy_atom(fx.UniversalCopy(8 * VEC), fx.Uint8)

    def output_col(num):
        return channel * MULT + num if INTERLEAVE else channel + BASE * num

    if fx.const_expr(PREFETCH):
        raw = fx.make_rmem_tensor(STEPS * COLS * 8 * VEC, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS * COLS * VEC, fx.Uint8)
        rb = fx.flat_divide(raw, (8 * VEC,))
        rs = fx.flat_divide(codes, (VEC,))
        for phase in fx.range_constexpr(2 if W_FIRST else 1):
            for chunk in fx.range_constexpr(STEPS):
                safe = fx.min(chunk * SUB + limb, fx.Int32(GROUPS - 1))
                for col in fx.range_constexpr(COLS):
                    where = (
                        0,
                        0,
                        None,
                        expert,
                        output_col(col % MULT) + N * (col // MULT),
                        safe,
                    )
                    if fx.const_expr(phase == 0):
                        fx.copy(
                            read_w,
                            fx.slice(bv, where),
                            fx.slice(rb, (None, chunk * COLS + col)),
                        )
                    if fx.const_expr(not W_FIRST or phase == 1):
                        fx.copy(
                            read_s,
                            fx.slice(sv, where),
                            fx.slice(rs, (None, chunk * COLS + col)),
                        )
    a_reg = fx.make_rmem_tensor(ITEMS * 16, fx.BFloat16)
    reg = fx.flat_divide(a_reg, (16,))
    top = fx.Float32(0)
    packed = fx.Uint32(0)
    if fx.const_expr(CHAINS > 1):
        if fx.const_expr(SHORT):
            peaks = fx.make_rmem_tensor(CHAINS, fx.Uint32)
        else:
            peaks = fx.make_rmem_tensor(CHAINS, fx.Float32)
        peaks.fill(0)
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
                words = a_reg.load().bitcast(fx.Uint32)
                for q in fx.range_constexpr(8):
                    val = fx.Uint32(words[item * 8 + q]) & 0x7FFF7FFF
                    if fx.const_expr(CHAINS > 1):
                        peaks[q % CHAINS] = _peak_pair(peaks[q % CHAINS], val)
                    else:
                        packed = _peak_pair(packed, val)
            else:
                for q in fx.range_constexpr(16):
                    value = fx.absf(a_reg[item * 16 + q].to(fx.Float32))
                    if fx.const_expr(CHAINS > 1):
                        peaks[q % CHAINS] = fx.maximumf(peaks[q % CHAINS], value)
                    else:
                        top = fx.maximumf(top, value)
    if fx.const_expr(CHAINS > 1):
        for level in fx.range_constexpr(CHAINS.bit_length() - 1):
            delta = CHAINS >> (level + 1)
            for q in fx.range_constexpr(delta):
                if fx.const_expr(SHORT):
                    peaks[q] = _peak_pair(peaks[q], peaks[q + delta])
                else:
                    peaks[q] = fx.maximumf(peaks[q], peaks[q + delta])
        if fx.const_expr(SHORT):
            packed = peaks[0]
        else:
            top = peaks[0]
    if fx.const_expr(SHORT):
        peak = fx.make_rmem_tensor(1, fx.Uint32)
        peak[0] = packed
        pair = fx.make_rmem_tensor(2, fx.BFloat16)
        pair.store(peak.load().bitcast(fx.BFloat16))
        top = fx.maximumf(pair[0].to(fx.Float32), pair[1].to(fx.Float32))
    for bit in fx.range_constexpr(SUB.bit_length() - 1):
        if fx.const_expr(PEERS & 1):
            top = fx.maximumf(top, _subgroup_peer(top, 1 << bit, PEERS))
        else:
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
            if fx.const_expr(PREFETCH):
                for v in fx.range_constexpr(8 * VEC):
                    b[v] = raw[(chunk * COLS + col) * 8 * VEC + v]
                for v in fx.range_constexpr(VEC):
                    s[v] = codes[(chunk * COLS + col) * VEC + v]
            else:
                fx.copy(read_w, fx.slice(bv, where), b)
                fx.copy(read_s, fx.slice(sv, where), s)
            words = b.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(VEC):
                key = s[j].to(fx.Int32)
                # Keep the high and low nibbles in the same K order as the
                # activation. Each K16 group still produces one FP32 partial.
                if fx.const_expr(KIND in (1, 2, 5)):
                    owner = fx.Int32(0) if KIND == 5 else expert
                    entry = _read_row(table, owner, key, USE_BUFFER)
                    left = fx.Uint32(entry[0])
                    right = fx.Uint32(entry[1])
                    residual = fx.Int32(entry[3 if KIND == 2 else 2]).bitcast(
                        fx.Float32
                    )
                elif fx.const_expr(KIND == 4):
                    left = fx.Uint32(header[0])
                    right = fx.Uint32(header[1])
                    residual = _scale_value(key)
                elif fx.const_expr(KIND == 3):
                    if fx.const_expr(USE_BUFFER):
                        sv_table = fx.rocdl.make_buffer_tensor(table, max_size=False)
                        scalar = fx.make_rmem_tensor(1, fx.Float32)
                        sr = fx.slice(
                            fx.flat_divide(sv_table, (1, 1)), (0, None, expert, key)
                        )
                        fx.copy(
                            fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Float32),
                            sr,
                            scalar,
                        )
                        residual = scalar[0]
                    else:
                        residual = table[expert, key]
                else:
                    residual = _scale_value(key)
                if fx.const_expr(KIND in (0, 3)):
                    w0, w1 = _weight_codes(fx.Uint32(words[2 * j]), CODE)
                    w2, w3 = _weight_codes(fx.Uint32(words[2 * j + 1]), CODE)
                else:
                    w0, w1 = _map_fp8(fx.Uint32(words[2 * j]), left, right)
                    w2, w3 = _map_fp8(fx.Uint32(words[2 * j + 1]), left, right)
                value = _dot4(inputs[4 * j], w0, fx.Float32(0))
                value = _dot4(inputs[4 * j + 1], w1, value)
                value = _dot4(inputs[4 * j + 2], w2, value)
                value = _dot4(inputs[4 * j + 3], w3, value)
                acc[col] = _fma(value, residual, acc[col])
    if fx.const_expr(NEXT and not EARLY):
        prefetch()
    totals = fx.make_rmem_tensor(MULT, fx.Float32)
    for c in fx.range_constexpr(MULT):
        dot = _subgroup_sum(acc[c], SUB, PEERS) if PEERS & 2 else _dot_add(acc[c], SUB)
        if fx.const_expr(PAIR):
            up = (
                _subgroup_sum(acc[c + MULT], SUB, PEERS)
                if PEERS & 2
                else _dot_add(acc[c + MULT], SUB)
            )
            if limb == 0:
                out[route, output_col(c)] = _output_pair(
                    _rescale(_restore_value(dot, CODE), factor, scale, TAIL),
                    _rescale(_restore_value(up, CODE), factor, scale, TAIL),
                    ACT,
                    False,
                    False,
                    False,
                    TAIL,
                )
        else:
            answer = (
                (_weighted(_restore_value(dot, CODE), factor, scale, coeff, TAIL))
                .to(fx.BFloat16)
                .to(fx.Float32)
            )
            total = valid.select(answer, fx.Float32(0))
            for bit in fx.range_constexpr(ACTIVE.bit_length() - 1):
                if fx.const_expr(PEERS & 2):
                    total = total + _subgroup_peer(total, SUB << bit, PEERS)
                else:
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
    table,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    stream: fx.Stream,
):
    PAIR = ACT != DOWN
    POLICY = (-LAYOUT[3] if PAIR else LAYOUT[3]) - 1
    REPEAT = (1 << (POLICY // 2 % 4)) if PAIR else 1
    MULT = 1 << (POLICY // 64 % 4)
    GROUP = WAVE // LAYOUT[2]
    SLOTS = (
        1
        if PAIR
        else ((TOP + GROUP - 1) // GROUP) * GROUP
        if POLICY & 32
        else (1 << (TOP - 1).bit_length())
    )
    WIDTH = LAYOUT[2] * SLOTS
    GRID = POLICY // 131072 % 2
    X = N // max(1, WAVE // WIDTH) // REPEAT // MULT
    R = fx.get_scalar(out.shape[0])
    _native_impl(
        a,
        w,
        scales,
        factors,
        ids,
        weights,
        out,
        other,
        table,
        E,
        N,
        K,
        TOP,
        ACT,
        LAYOUT,
    ).launch(
        grid=(X, R, 1) if GRID else (R * X, 1, 1),
        block=(max(WAVE, WIDTH) * REPEAT, 1, 1),
        stream=stream,
    )


class Plan(NamedTuple):
    gate: tuple
    down: tuple
    direct: bool = True
    reduce: int = 0


def _workspace_spec(shape):
    t, _, _, i, k = shape
    return [("mid", (t * k, i), torch.bfloat16)]


def _bind(palette, expert_count, second, buffer, tile):
    if palette is None:
        return (*tile, 0, False), None
    table = palette.entries
    if palette.kind != "shared":
        start = expert_count if second else 0
        table = table[start : start + expert_count]
    kind = "scale" if palette.kind == "gate" else palette.kind
    return (*tile, MODES.index(kind), buffer), table


def _compatible(plan, h, i):
    if not plan.direct or plan.reduce:
        return False
    for gate, tile, k, n in [(True, plan.gate, h, i), (False, plan.down, i, h)]:
        if len(tile) != 4:
            return False
        stage, vec, sub, mode = tile
        if stage != int(gate) or (mode >= 0 if gate else mode <= 0):
            return False
        policy = abs(mode) - 1
        repeat = 1 << (policy >> 1 & 3) if gate else 1
        channels = 32 // sub if gate else 1
        mult = 1 << (policy >> 6 & 3)
        if (
            vec not in (1, 2, 4)
            or sub not in (4, 8, 16, 32)
            or k % (16 * vec)
            or n % (mult * repeat * channels)
            or policy >> 39
        ):
            return False
    return True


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
    config,
    palette=None,
    projections="both",
    buffer=False,
    out=None,
    workspace=None,
    activation="silu",
):
    """Evaluate a native two-launch plan. The caller owns any prepared table."""
    s1 = s1.view(torch.uint8) if s1.dtype == torch.float8_e4m3fn else s1
    s2 = s2.view(torch.uint8) if s2.dtype == torch.float8_e4m3fn else s2
    out, shape, workspace, buffers = prepare(
        x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, workspace
    )
    t, h, e, i, top = shape
    if not t:
        return out
    if not _compatible(config, h, i):
        raise ValueError("Use a native direct-decode pair for this geometry")
    if projections not in ("both", "gate", "down"):
        raise ValueError("Expected gate, down or both")
    if palette is not None:
        if palette.kind == "gate":
            if projections == "down":
                raise ValueError("A gate-only table has no down coefficients")
            projections = "gate"
        validate(palette, x.device, e)
        check_buffer(
            "palette",
            palette.entries,
            palette.entries.shape,
            palette.entries.dtype,
            x.device,
            buffers,
        )
        buffers["palette"] = palette.entries
    act = _gate_activation(activation)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream())
        mid = scratch(_workspace_spec(shape), x.device, workspace, buffers)["mid"]
        for name, tensor in buffers.items():
            if tensor.data_ptr() % 16:
                raise ValueError(f"{name} must be 16-byte aligned")
        ids, weights = topk_ids.view(-1), topk_weights.view(-1)
        gate, p1 = _bind(
            palette if projections != "down" else None, e, False, buffer, config.gate
        )
        down, p2 = _bind(
            palette if projections != "gate" else None, e, True, buffer, config.down
        )
        _launch_native_impl(
            x,
            w1,
            s1,
            g1,
            ids,
            weights,
            mid,
            w2,
            g1 if p1 is None else p1,
            e,
            i,
            h,
            top,
            act,
            gate,
            stream,
        )
        _launch_native_impl(
            mid,
            w2,
            s2,
            g2,
            ids,
            weights,
            out,
            w1,
            g2 if p2 is None else p2,
            e,
            h,
            i,
            top,
            DOWN,
            down,
            stream,
        )
    return out
