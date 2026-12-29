# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 4 · Select a complete NVFP4 W8A8 layer from measured presets.

Call select_schedule to inspect both projections for a host-side shape.
In moe_nvfp4, follow the chosen gate/up path, the fresh activation scale
for each route, then the down path that returns one BF16 vector per token.
The 70 presets cover five geometries and powers of two from 1 through 8192.
"""

import math
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.compiler.kernel_function import CompilationContext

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


def _swizzle(tile, width, shift, use, base):
    # Preserve the contiguous WMMA fragment. Permute K8 chunks by row.
    if fx.const_expr(use):
        bits = (width.bit_length() - 1) - shift
        xor = fx.static(
            fx.SwizzleType.get(min(bits, base - shift), shift, base - shift)
        )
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
    if activation == "silu":
        # For a positive gate, SiLU(g) = g - g * sigmoid(-g). This keeps
        # the small tail when sigmoid(g) is close to one and SiLU(g) is
        # within a float32 ulp of a BF16 rounding boundary.
        decay = fx.exp2(fx.absf(gate) * -math.log2(math.e))
        denom = 1.0 + decay
        tail = gate * (decay * _reciprocal(denom) if fast else decay / denom)
        value = (gate > 0.0).select(gate - tail, tail)
        return _store_bf16(_rounded(value, short) * up, store)
    # Approximate GELU using (1 + tanh(x)) / 2 = sigmoid(2x).
    arg = (gate + gate * gate * gate * 0.044715) * math.sqrt(8.0 / math.pi)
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


def _sweep_order(t, q, total, cols, policy):
    if not policy:
        return t, q
    if policy <= 14:
        # Complete rectangles change column after a fixed number of rows.
        # Finish the shorter last rectangle in row-major order.
        height = 16 << ((policy - 1) % 7)
        linear = q * total + t
        first = (linear // (height * cols)) * height
        inside = linear % (height * cols)
        row = inside % height
        group = inside // height
        if policy >= 8:
            row = ((group & 1) == 1).select(height - 1 - row, row)
        whole = first + height <= total
        return (
            whole.select(first + row, first + inside // cols),
            whole.select(group, inside % cols),
        )
    if policy <= 21:
        return t, (q + t // (4 << (policy - 15))) % cols
    if policy <= 28:
        return (t + q * (4 << (policy - 22))) % total, q
    if policy == 29:
        return ((q & 1) == 1).select(total - 1 - t, t), q
    if policy == 30:
        return total - 1 - t, q
    return total - 1 - t, cols - 1 - q


def _visit(tile, q, tiles, cols, policy):
    if not policy:
        return tile, q
    if policy <= 3:
        return tile, (q + tile * (2 * policy - 1)) % cols
    if policy == 4:
        return tile, ((tile & 1) == 1).select(cols - 1 - q, q)
    if policy <= 8:
        span = 2 << (policy - 5)
        return tile, (q % span) * (cols // span) + q // span
    if policy <= 12:
        span = 2 << (policy - 9)
        return tile, q ^ (tile % span)
    # A complete rectangle changes only the order of dispatches.
    # The last, possibly partial group keeps its ordinary order.
    level = policy - 13
    height = 2 << (level // 4)
    width = 1 << (level % 4)
    base = tile // height * height
    linear = (tile % height) * cols + q
    updated_row = base + (linear // width) % height
    updated_col = linear // (width * height) * width + linear % width
    inside = base + height <= tiles
    return inside.select(updated_row, tile), inside.select(updated_col, q)


def _neighbor(word, step, quad):
    if quad and step <= 2:
        pat = 0xB1 if step == 1 else 0x4E
        bits = word.ir_value()
        return fx.Uint32(fx.rocdl.update_dpp(bits.type, bits, bits, pat, 15, 15, True))
    return fx.shuffle_xor(word, step, 32)


def _transpose(data, lane, width, quad):
    # The even lane takes both low halves. The odd lane takes both high
    # halves. The next exchange doubles the span of each stored vector.
    words = data.load().bitcast(fx.Uint32)
    regs = fx.make_rmem_tensor(width // 2, fx.Uint32)
    select = (lane % 2 == 0).select(fx.Int32(0x05040100), fx.Int32(0x03020706))
    for j in fx.range_constexpr(width // 2):
        mine = fx.Uint32(words[j])
        other = _neighbor(mine, 1, quad)
        regs[j] = fx.Uint32(fx.rocdl.perm_b32(other, mine, select))
    for stage in fx.range_constexpr(1, width.bit_length() - 1):
        distance = 1 << stage
        upper = (lane & distance) != 0
        for base in fx.range_constexpr(0, width // 2, distance):
            for j in fx.range_constexpr(distance // 2):
                start = base + j
                low = regs[start]
                high = regs[start + distance // 2]
                incoming = _neighbor(upper.select(low, high), distance, quad)
                regs[start] = upper.select(incoming, low)
                regs[start + distance // 2] = upper.select(high, incoming)
    result = fx.make_rmem_tensor(width, fx.BFloat16)
    result.store(regs.load().bitcast(fx.BFloat16))
    return result


def _plane_factors(bk, rule, policy):
    small = min(bk // 16, 1 << ((rule - 1) % 4))
    bits = (rule - 1) // 4
    count = max(1 << bits, 1 + ((policy - 1) & 1))
    assert small % count == 0
    return small, bits, count


def _matrix_schedule(
    rows,
    cols,
    repeat,
    width,
    bk,
    rule,
    full_rows=0,
    first_row=0,
    plane=0,
    bm=0,
    batch=0,
):
    # The two sources for K16 have rows and (repeat * cols) lanes of
    # eight FP8 values per thread. Overlap the read of the next group
    # with the current matrix instructions and their independent FMAs.
    n = cols * repeat
    products = rows * n
    # Tie the complete register tuple on every path, including a
    # partial wave. Only the active range receives new products.
    pitch = full_rows or rows
    assert first_row + rows <= pitch
    size = pitch * n * 8
    steps = bk // 16
    style = rule - 1
    dual = style % 2
    kind = style // 2 % 4
    issue = style // 8 % 4
    begin = (0, 16, 0, 16)[style // 32 % 4]
    offset = (0, 0, 2, 2)[style // 32 % 4]
    stride = 2 * (rows + n)
    width_a = (rows + 1) // 2 if dual else rows
    width_b = (n + 1) // 2 if dual else n
    depth = 3 if issue == 3 else 2
    span = 1
    if batch:
        assert batch in (2, 3)
        span = 1 << (batch - 1)
        assert steps % span == 0 and products * span <= 8
        chunk = products * span
        depth = span if issue == 3 else min(2 * span, steps)
    elif products in (6, 12):
        chunk = 3 if kind & 2 else 6
    elif products == 16:
        chunk = 4 if kind & 2 else 8
    else:
        chunk = min(products, 4) if kind & 2 else products
    acc = begin
    work = acc + size + offset
    buf = work + chunk * 8
    end = buf + depth * stride
    length = 16 if size == 48 else min(size, 32)
    assert size % length == 0
    items = [
        f"=&{{v[{r}:{r + length - 1}]}}" for r in range(begin, begin + size, length)
    ]
    first = 2 * len(items)
    binding = ",".join(items + [str(index) for index in range(len(items))])
    small, _, bases = _plane_factors(bk, plane, rule) if plane else (0, 0, steps)
    binding += ",v" * (steps * n + 2 * bases)
    binding += ",~{memory}" + "".join(f",~{{v{j}}}" for j in range(work, end))

    def address(t):
        if plane:
            return first + 2 * (t % bases)
        return first + t * (n + 2)

    def operand(t):
        return buf + (t % depth) * stride

    def lines_for_load(t):
        start = operand(t)
        result = []
        for side, length in ((0, rows), (1, n)):
            ptr = address(t) + side
            for j in range(0, length, 2 if dual else 1):
                index = start + 2 * j

                def distance(h, side=side):
                    row = h * 16 if not side else h % cols * 16 + h // cols * width
                    if plane:
                        extent = width * repeat if side else bm
                        return (
                            row * 16 * small
                            + (t % small - t % bases) * 256
                            + t // small * 16 * small * extent
                        )
                    return row * bk

                if dual and j + 1 < length:
                    a, b = distance(j) // 512, distance(j + 1) // 512
                    result.append(
                        f"ds_load_2addr_stride64_b64 v[{index}:{index + 3}], $"
                        + str(ptr)
                        + f" offset0:{a} offset1:{b}"
                    )
                else:
                    result.append(
                        f"ds_load_b64 v[{index}:{index + 1}], $"
                        + str(ptr)
                        + f" offset:{distance(j)}"
                    )
            start += length * 2
        return result

    def emit_compute(t):
        # A short wave may have only two independent products at a
        # given K. Bring in the next step before reading the first WMMA.
        pairs = []
        for k in range(t, t + span):
            for j in range(products):
                if kind & 1:
                    row, col = divmod(j, n)
                else:
                    col, row = divmod(j, rows)
                pairs.append((k, row, col))
        block = []
        for j in range(0, len(pairs), chunk):
            group = pairs[j : j + chunk]
            for i, (k, row, col) in enumerate(group):
                a = operand(k) + 2 * row
                b = operand(k) + 2 * (rows + col)
                w = work + 8 * i
                block.append(
                    f"v_wmma_f32_16x16x16_fp8_fp8 v[{w}:{w + 7}], v[{a}:{a + 1}], v[{b}:{b + 1}], 0"
                )
            # Each accumulator sees the same K16 order, including when
            # we retire the same component of every product together.
            for pos in range(len(group) * 4):
                if batch and kind & 2:
                    pair, i = divmod(pos, len(group))
                else:
                    i, pair = divmod(pos, 4)
                k, row, col = group[i]
                scale = (
                    first + 2 * bases + k * n + col if plane else address(k) + 2 + col
                )
                c = acc + 8 * (col * pitch + first_row + row) + 2 * pair
                r = work + 8 * i + 2 * pair
                block.append(
                    f"v_dual_fmac_f32 v{c}, v{r}, $"
                    + str(scale)
                    + f" :: v_dual_fmac_f32 v{c + 1}, v{r + 1}, $"
                    + str(scale)
                )
        return block

    if batch:

        def inputs(start):
            lines = []
            for step in range(start, min(start + span, steps)):
                lines.extend(lines_for_load(step))
            return lines

        result = [] if issue == 3 else inputs(0)
        for t in range(0, steps, span):
            if issue == 3:
                result.extend(inputs(t))
            ahead = inputs(t + span) if issue != 3 else []
            if issue == 0:
                result.extend(ahead)
                result.append(f"s_wait_dscnt {len(ahead)}")
                ahead = []
            else:
                result.append("s_wait_dscnt 0")
            if issue == 1:
                result.extend(ahead)
                ahead = []
            for index, line in enumerate(emit_compute(t)):
                result.append(line)
                if ahead and index % 2 == 0:
                    result.append(ahead.pop(0))
            result.extend(ahead)
        return "\n".join(result), binding
    result = []
    for t in range(depth - 1):
        result.extend(lines_for_load(t))
    for t in range(steps):
        ahead = t + depth - 1
        load = lines_for_load(ahead) if ahead < steps else []
        if issue == 0:
            result.extend(load)
            load = []
            keep = min(depth - 1, steps - 1 - t)
        else:
            keep = min(depth - 2, steps - 1 - t)
        result.append(f"s_wait_dscnt {keep * (width_a + width_b)}")
        part = emit_compute(t)
        if issue == 1:
            result.extend(load)
            load = []
        for i, line in enumerate(part):
            result.append(line)
            if load and i % 2 == 0:
                result.append(load.pop(0))
        result.extend(load)
    return "\n".join(result), binding


def _slab_view(tensor, K, MODE):
    rows = fx.get_scalar(tensor.shape[0])
    width = (64, 128, 256, 512, 32)[(MODE - 1) % 5]
    return fx.make_view(
        fx.get_iter(tensor), fx.make_layout((rows * (K // width), width), (width, 1))
    )


def _slab_pos(row, col, rows, K, LANES, MODE):
    span = (64, 128, 256, 512, 32)[(MODE - 1) % 5]
    n = span // LANES
    if MODE <= 5:
        return col // n * rows + row, col % n
    if MODE <= 10:
        # Rotate within complete groups of K slices. A 64B slice still
        # contains exactly four distinct K16 groups.
        slices = K // span
        mask = (slices & (-slices)) - 1
        return (col // n ^ (row & mask)) * rows + row, col % n
    # Group 16 contiguous rows. Pack the final partial group without padding.
    first = row // 16 * 16
    batch = fx.min(rows - first, fx.Int32(16))
    return first * (K // span) + col // n * batch + row % 16, col % n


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
    counts: fx.Tensor,
    out: fx.Tensor,
    E: fx.Constexpr,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    STYLE: fx.Constexpr,
):
    WIDTH, NT, BUFFER, VARIANT, SORTED, STRIPE, ZIP = STYLE
    CHECK = 10 <= VARIANT < 21
    OOB = VARIANT >= 21
    MODE = (
        (0, 1, 4, 5, 6, 7, 8, 0)[VARIANT - 21]
        if OOB
        else (0, 0, 0, 1, 1, 4, 4, 4, 5, 7, 7)[VARIANT - 10]
        if CHECK
        else VARIANT
    )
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

    def accumulate(full):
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
            if fx.const_expr(full):
                pos = ids[route] if SORTED else route
            else:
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
            if fx.const_expr(OOB and not full):
                # Select the offset after adding any stripe displacement.
                # The descriptor ends before the unsigned offset of row -1.
                src = live.select(src, fx.Int32(-1))
            fx.copy(load, fx.slice(inputs, (0, None, src, segment)), regs)
            for j in fx.range_constexpr(WIDTH):
                if fx.const_expr(full or OOB):
                    total[j] = total[j] + regs[j].to(fx.Float32)
                else:
                    total[j] = total[j] + live.select(
                        regs[j].to(fx.Float32), fx.Float32(0)
                    )

    # The GPU scheduler already records the number of live routes.
    # Test it at replay time so invalid slots continue to be masked.
    if row < fx.get_scalar(out.shape[0]):
        if fx.const_expr(CHECK):
            if counts[2] == fx.get_scalar(ids.shape):
                accumulate(True)
            else:
                accumulate(False)
        else:
            accumulate(False)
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
    counts,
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
    _finish_impl(parts, ids, counts, out, E, H, TOP, STYLE).launch(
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
    ids: fx.Tensor,
    factors: fx.Tensor,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    META: fx.Constexpr,
    FOLD: fx.Constexpr,
    SLAB: fx.Constexpr,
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
    # Interleave equal-width K intervals across independent rows.
    if fx.const_expr(SLAB):
        dst = fx.flat_divide(_slab_view(codes, K, SLAB), (1, 8))
    else:
        if fx.const_expr(WRITE_HINT):
            dst = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(codes, max_size=False), (1, 8)
            )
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
        # Keep both factors or fold the coefficient into the activation scale.
        if (tid == 0) & (row < total[2]):
            if fx.const_expr(FOLD):
                route = order[row]
                wt = weights[route]
                if fx.const_expr(FOLD == 1):
                    scales[row] = scale * wt
                elif fx.const_expr(FOLD == 2):
                    scales[row] = (scale * factors[ids[route]]) * wt
                else:
                    scales[row] = factors[ids[route]] * (scale * wt)
            else:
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
            if fx.const_expr(SLAB):
                r, c = _slab_pos(row, dest, fx.get_scalar(codes.shape[0]), K, 8, SLAB)
                fx.copy(write, out, fx.slice(dst, (0, None, r, c)))
            else:
                fx.copy(write, out, fx.slice(dst, (0, None, row, dest)))


@flyc.jit
def _launch_encode_impl(
    x,
    codes,
    scales,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    SLAB: fx.Constexpr,
    stream: fx.Stream,
):
    NT = STYLE[0]
    _encode_impl(x, codes, scales, x, x, x, x, x, K, STYLE, False, 0, SLAB).launch(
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
    ids,
    factors,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    FOLD: fx.Constexpr,
    stream: fx.Stream,
):
    NT = STYLE[0]
    _encode_impl(
        x, codes, scales, order, weights, total, ids, factors, K, STYLE, True, FOLD, 0
    ).launch(grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream)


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
    gate_acc: fx.Tensor,
    down_acc: fx.Tensor,
    slots: fx.Tensor,
    answers: fx.Tensor,
    CLEAR: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    TOP: fx.Constexpr,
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
        STRATEGY = FORMAT // 32
        # Bound the sum of descriptor counts even if every slot
        # goes to a different expert. Allow a signed 31-bit prefix.
        ACTIVE = min(E, R)
        RB = R.bit_length()
        GB = (ACTIVE + (R - ACTIVE) // GM).bit_length()
        DB = 0 if GM == DM else (ACTIVE + (R - ACTIVE) // DM).bit_length()
        COMPACT = STRATEGY & 1 and (RB + GB + DB <= 31)
        FLAT = STRATEGY & 2
        FIRST = STRATEGY & 4
        TOKEN = STRATEGY & 8

        def location(group):
            return tid * GROUPS + group if TOKEN else group * NT + tid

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
                route = location(group)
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
                route = location(group)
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
            if fx.const_expr(COMPACT):
                counts = size + (ng << RB)
                if fx.const_expr(GM != DM):
                    counts = counts + (nd << (RB + GB))
                rows = _wave_sum(counts, lane)
            else:
                rows = _wave_sum(size, lane)
                tiles = _wave_sum(ng + 65536 * nd, lane)
            if lane == 31:
                ends[wave] = rows
                if fx.const_expr(not COMPACT):
                    ends[wave + WAVES] = tiles
        sync()

        def emit(view, start, first, count, num, height):
            if fx.const_expr(FIRST):
                has_tile = count > 0
                if has_tile:
                    view[start, 0] = tid
                    view[start, 1] = first
                    view[start, 2] = fx.min(height, num)
            for j in range(1 if FIRST else 0, count):
                view[start + j, 0] = tid
                view[start + j, 1] = first + j * height
                view[start + j, 2] = fx.min(height, num - j * height)

        if tid < PADDED:
            if fx.const_expr(FLAT):
                for j in fx.range_constexpr(WAVES - 1):
                    rows = rows + (wave > j).select(ends[j], fx.Int32(0))
                    if fx.const_expr(not COMPACT):
                        tiles = tiles + (wave > j).select(ends[j + WAVES], fx.Int32(0))
            else:
                for j in range(wave):
                    rows = rows + ends[j]
                    if fx.const_expr(not COMPACT):
                        tiles = tiles + ends[j + WAVES]
            if fx.const_expr(COMPACT):
                gates = (rows >> RB) & ((1 << GB) - 1)
                downs = gates if GM == DM else rows >> (RB + GB)
                rows = rows & ((1 << RB) - 1)
            else:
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
                route = location(group)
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
                route = location(group)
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
    def prepare_token(row, tid, counts, rows, slots, answers):
        if fx.const_expr(CLEAR):
            point = row * NT + tid
            if point < fx.get_scalar(counts.shape):
                counts[point] = fx.Int32(0)
        if fx.const_expr(BLOCKS):
            # Start with one credit for each missing expert. Empty tokens
            # never get a producer. Clear only their final rows.
            zero = fx.make_rmem_tensor(8, fx.BFloat16)
            zero.fill(0)
            store = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
            partial = fx.flat_divide(slots, (1, 8))
            result = fx.flat_divide(answers, (1, 8))
            inactive = fx.Int32(0)
            for position in fx.range_constexpr(TOP):
                index = ids[row * TOP + position]
                invalid = (index < 0) | (index >= E)
                inactive = inactive + invalid.to(fx.Int32)
                if invalid & (tid < K // 8):
                    span = fx.get_scalar(slots.shape[1]) // 8
                    location = tid // span * R + row * TOP + position
                    fx.copy(
                        store, zero, fx.slice(partial, (0, None, location, tid % span))
                    )
            if tid < BLOCKS:
                rows[row * BLOCKS + tid] = inactive
            if (inactive == TOP) & (tid < K // 8):
                fx.copy(store, zero, fx.slice(result, (0, None, row, tid)))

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
            if fx.const_expr(CLEAR or BLOCKS):
                prepare_token(
                    fx.block_idx.x - 1,
                    fx.thread_idx.x,
                    gate_acc,
                    down_acc,
                    slots,
                    answers,
                )
            _front_token(
                x,
                codes,
                scales,
                K,
                NT,
                FORMAT % 32,
                fx.block_idx.x - 1,
                fx.thread_idx.x,
            )
    else:
        _front_schedule(
            ids, order, gate, down, total, reverse, R, E, GM, DM, NT, RETAIN, INVERSE
        )


@flyc.jit
def _launch_armed_impl(
    x,
    codes,
    scales,
    ids,
    order,
    gate,
    down,
    total,
    reverse,
    gate_acc,
    down_acc,
    slots,
    answers,
    CLEAR: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    TOP: fx.Constexpr,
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
        gate_acc,
        down_acc,
        slots,
        answers,
        CLEAR,
        BLOCKS,
        TOP,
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
        total,
        total,
        x,
        x,
        False,
        0,
        0,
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
def _batch_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
):
    # A wave owns a row. Pair two adjacent output groups in a dwordx4 store.
    _, _, WIDE, ROWS, WIDTH, SHORT = STYLE
    PAIRS = WIDTH // 8
    GROUPS = K // WIDTH
    REPS = (GROUPS + WAVE - 1) // WAVE
    row = fx.block_idx.x * ROWS + fx.thread_idx.x // WAVE
    lane = fx.thread_idx.x % WAVE
    src = fx.flat_divide(x, (1, 8))
    dst = fx.flat_divide(codes, (1, WIDTH))
    regs = fx.make_rmem_tensor(REPS * WIDTH, fx.BFloat16)
    chunks = fx.flat_divide(regs, (8,))
    read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    write = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 8), fx.Float8E4M3FN)
    if row < fx.get_scalar(x.shape[0]):
        regs.fill(0)
        for rep in fx.range_constexpr(REPS):
            group = lane + rep * WAVE
            if group < GROUPS:
                for q in fx.range_constexpr(PAIRS):
                    if fx.const_expr(WIDE and PAIRS == 2):
                        source = (
                            group // 4 * 8 + 4 * (group % 2) + group % 4 // 2 + 2 * q
                        )
                    else:
                        source = group * PAIRS + q
                    fx.copy(
                        read,
                        fx.slice(src, (0, None, row, source)),
                        fx.slice(chunks, (None, rep * PAIRS + q)),
                    )
        if fx.const_expr(SHORT):
            # BF16 magnitudes are ordered by their unsigned fields.
            packed = fx.Uint32(0)
            words = regs.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(REPS * WIDTH // 2):
                val = fx.Uint32(words[j]) & 0x7FFF7FFF
                packed = fx.Uint32(
                    llvm.inline_asm(
                        fx.Uint32.ir_type,
                        [packed.ir_value(), val.ir_value()],
                        "v_pk_max_u16 $0, $1, $2",
                        "=v,v,v",
                        has_side_effects=False,
                    )
                )
            word = fx.make_rmem_tensor(1, fx.Uint32)
            word[0] = packed
            pair = fx.make_rmem_tensor(2, fx.BFloat16)
            pair.store(word.load().bitcast(fx.BFloat16))
            peak = fx.maximumf(pair[0].to(fx.Float32), pair[1].to(fx.Float32))
        else:
            peak = fx.Float32(0)
            for j in fx.range_constexpr(REPS * WIDTH):
                peak = fx.maximumf(peak, fx.absf(regs[j].to(fx.Float32)))
        peak = _wave_max(peak)
        scale = (peak == 0.0).select(fx.Float32(1.0), peak * (1.0 / 448.0))
        if lane == 0:
            scales[row] = scale
        inv = 1.0 / scale
        for rep in fx.range_constexpr(REPS):
            group = lane + rep * WAVE
            if group < GROUPS:
                result = fx.make_rmem_tensor(2 * PAIRS, fx.Uint32)
                for j in fx.range_constexpr(2 * PAIRS):
                    base = rep * WIDTH + j // 2 * 8 + j % 2
                    result[j] = _pack_fp8(
                        regs[base].to(fx.Float32) * inv,
                        regs[base + 2].to(fx.Float32) * inv,
                        regs[base + 4].to(fx.Float32) * inv,
                        regs[base + 6].to(fx.Float32) * inv,
                    )
                out = fx.make_rmem_tensor(WIDTH, fx.Float8E4M3FN)
                out.store(result.load().bitcast(fx.Float8E4M3FN))
                dest = (
                    group // 8 * 8 + group % 2 * 4 + group % 8 // 2
                    if WIDE and PAIRS == 1
                    else group
                )
                fx.copy(write, out, fx.slice(dst, (0, None, row, dest)))


@flyc.jit
def _launch_batch_impl(
    x, codes, scales, K: fx.Constexpr, STYLE: fx.Constexpr, stream: fx.Stream
):
    ROWS = STYLE[3]
    _batch_impl(x, codes, scales, K, STYLE).launch(
        grid=(fx.ceildiv(fx.get_scalar(x.shape[0]), ROWS), 1, 1),
        block=(32 * ROWS, 1, 1),
        stream=stream,
    )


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


def _scale_pair(word, index):
    # Each word has four adjacent K16 scales. One conversion returns two
    # FP32 numbers and the neighboring K16 steps share that instruction.
    values = fx.make_rmem_tensor(2, fx.Float32)
    if fx.const_expr(index < 2):
        asm = "v_cvt_pk_f32_fp8_e64 $0, $1 op_sel:[0,0]"
    else:
        asm = "v_cvt_pk_f32_fp8_e64 $0, $1 op_sel:[1,0]"
    pair = llvm.inline_asm(
        ir.VectorType.get([2], fx.Float32.ir_type),
        [word.ir_value()],
        asm,
        "=v,v",
        has_side_effects=False,
    )
    values.store(pair)
    return values[index % 2]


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
    (
        CAP,
        MODE,
        SPLIT,
        WIDE,
        TIE,
        SHARE,
        BUFFER,
        PACK,
        FLEX,
        STATIC,
        FENCE,
        LOAD,
        ROLLS,
        CODE,
    ) = LAYOUT
    PAIR = ACT != DOWN
    COLS = 2 if PAIR else 1
    BLOCKS = COLS // 2 if PAIR else COLS
    STRIDE = 16
    SPAN = 16 * BLOCKS
    tile = fx.block_idx.x // (N // SPAN)
    ordinal = fx.block_idx.x % (N // SPAN)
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
        channel = ordinal * (16 if STRIDE != 16 else SPAN) + lane % 16
        factor = factors[expert]
        if fx.const_expr(CODE >= 5):
            factor = factor * 64.0
        AW = 16 if WIDE else 8
        if fx.const_expr(BUFFER):
            a_words = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(a, max_size=False), (1, AW)
            )
            sa = fx.make_copy_atom(
                fx.rocdl.BufferCopy128b(0) if WIDE else fx.rocdl.BufferCopy64b(0),
                fx.Float8E4M3FN,
            )
        else:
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

        # Each split sees every SPLIT-th K64 packet of this route.
        def update(acc, b, partial, left, part, all_live):
            stage = part * SPLIT + split
            useful = True if DEPTH % SPLIT == 0 or all_live else stage < DEPTH
            if useful:
                blocks = fx.make_rmem_tensor(COLS * 4, fx.Uint32)
                scales4 = fx.make_rmem_tensor(COLS * 4, fx.Uint8)
                for col in fx.range_constexpr(COLS):
                    if fx.const_expr(PAIR):
                        group = col % BLOCKS
                        upper = col // BLOCKS
                        idx = channel + STRIDE * group + N * upper
                    else:
                        idx = channel + STRIDE * col
                    data, codes = _read_k64(
                        b_words, scale_words, expert, idx, stage, half, MODE, LOAD
                    )
                    for j in fx.range_constexpr(4):
                        blocks[4 * col + j] = data[j]
                        scales4[4 * col + j] = codes[j]
                if fx.const_expr(WIDE):
                    registers = fx.make_rmem_tensor(BANDS * 32, fx.Float8E4M3FN)
                    chunks = fx.flat_divide(registers, (16,))
                    for band in fx.range_constexpr(BANDS):
                        for chunk in fx.range_constexpr(2):
                            src = fx.slice(
                                a_words,
                                (0, None, indices[band], 4 * stage + 2 * half + chunk),
                            )
                            fx.copy(sa, src, fx.slice(chunks, (None, 2 * band + chunk)))
                    fragments = fx.flat_divide(registers, (8,))
                for j in fx.range_constexpr(4):
                    for band in fx.range_constexpr(BANDS):
                        if fx.const_expr(WIDE):
                            src = fx.slice(fragments, (None, 4 * band + j))
                            fx.copy(
                                fx.make_copy_atom(
                                    fx.UniversalCopy64b(), fx.Float8E4M3FN
                                ),
                                src,
                                fx.slice(left, (None, band, 0)),
                            )
                        else:
                            src = fx.slice(
                                a_words,
                                (0, None, indices[band], 8 * stage + 2 * j + half),
                            )
                            fx.copy(sa, src, fx.slice(left, (None, band, 0)))
                    for col in fx.range_constexpr(COLS):
                        pair = fx.make_rmem_tensor(2, fx.Uint32)
                        pair[0], pair[1] = _weight_codes(blocks[4 * col + j], CODE)
                        b.store(pair.load().bitcast(fx.Float8E4M3FN))
                        partial.fill(0)
                        fx.gemm(atom, partial, left, b, partial)
                        if fx.const_expr(PACK):
                            scale = _scale_lane(
                                fx.Uint32(scales4.load().bitcast(fx.Uint32)[col]), j
                            )
                        else:
                            scale = _scale_value(scales4[4 * col + j].to(fx.Int32))
                        for row in fx.range_constexpr(WIDTH):
                            index = col * WIDTH + row
                            acc[index] = _fma(partial[row], scale, acc[index])

        if fx.const_expr(ROLLS == 0):
            for part in range(PARTS):
                update(acc, b, partial, left, part, False)
        else:
            main = DEPTH // SPLIT
            unroll_steps = PARTS if ROLLS == 3 else ROLLS + 1
            if fx.const_expr(main > unroll_steps):
                for block in range(main // unroll_steps):
                    for j in fx.range_constexpr(unroll_steps):
                        update(acc, b, partial, left, block * unroll_steps + j, True)
                for j in fx.range_constexpr(main - main % unroll_steps, main):
                    update(acc, b, partial, left, j, True)
            else:
                for j in fx.range_constexpr(main):
                    update(acc, b, partial, left, j, True)
            if fx.const_expr(main < PARTS):
                update(acc, b, partial, left, PARTS - 1, False)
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

            def write(row, dest, index, answer):
                out[dest, index] = answer

            for slot in fx.range_constexpr(OUTPUTS):
                row = fx.get_scalar(owned[slot * GROUP][0])
                if fx.const_expr(SHARE):
                    row = row + split * stride
                live = row < rows
                if live:
                    pos = first + row
                    route = order[pos]
                    mult = scale_a[route // TOP if PAIR else pos]
                    if fx.const_expr(not PAIR):
                        weight = weights[route]
                    if fx.const_expr(PAIR):
                        for group in fx.range_constexpr(BLOCKS):
                            lo = group
                            hi = group + BLOCKS
                            g = (
                                _restore_value(values[lo * OUTPUTS + slot], CODE)
                                * factor
                                * mult
                            )
                            u = (
                                _restore_value(values[hi * OUTPUTS + slot], CODE)
                                * factor
                                * mult
                            )
                            dest = pos
                            answer = _activate_and_mul(g, u, ACT)
                            write(row, dest, channel + STRIDE * group, answer)
                    else:
                        for col in fx.range_constexpr(COLS):
                            value = (
                                _restore_value(values[slot + col * OUTPUTS], CODE)
                                * factor
                                * mult
                                * weight
                            )
                            write(
                                row,
                                route,
                                channel + STRIDE * col,
                                value.to(fx.BFloat16),
                            )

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
    _, _, SPLIT, _, _, _, _, _, _, _, _, _, _, _ = LAYOUT
    COLS = 2 if ACT != DOWN else 1
    SPAN = 8 * COLS if ACT != DOWN else 16 * COLS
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
        CODE,
        TAIL,
    ) = LAYOUT
    PAIR = ACT != DOWN
    COLS = MULT * (2 if PAIR else 1)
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
    limb = tid % SUB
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
    if fx.const_expr(CODE >= 5):
        factor = factor * 64.0
    coeff = weights[route]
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
                words = a_reg.load().bitcast(fx.Uint32)
                for q in fx.range_constexpr(8):
                    val = fx.Uint32(words[item * 8 + q]) & 2147450879
                    packed = _peak_pair(packed, val)
            else:
                for q in fx.range_constexpr(16):
                    value = fx.absf(a_reg[item * 16 + q].to(fx.Float32))
                    top = fx.maximumf(top, value)
    if fx.const_expr(SHORT):
        peak = fx.make_rmem_tensor(1, fx.Uint32)
        peak[0] = packed
        pair = fx.make_rmem_tensor(2, fx.BFloat16)
        pair.store(peak.load().bitcast(fx.BFloat16))
        top = fx.maximumf(pair[0].to(fx.Float32), pair[1].to(fx.Float32))
    for bit in fx.range_constexpr(SUB.bit_length() - 1):
        top = fx.maximumf(top, fx.shuffle_xor(top, 1 << bit, WAVE))
    scale = (top == 0.0).select(fx.Float32(1.0), top * 0.002232142857142857)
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
                w0, w1 = _weight_codes(fx.Uint32(words[2 * j]), CODE)
                w2, w3 = _weight_codes(fx.Uint32(words[2 * j + 1]), CODE)
                value = _dot4(inputs[4 * j], w0, fx.Float32(0))
                value = _dot4(inputs[4 * j + 1], w1, value)
                value = _dot4(inputs[4 * j + 2], w2, value)
                value = _dot4(inputs[4 * j + 3], w3, value)
                acc[col] = _fma(value, _scale_value(s[j].to(fx.Int32)), acc[col])
    totals = fx.make_rmem_tensor(MULT, fx.Float32)
    for c in fx.range_constexpr(MULT):
        dot = _dot_add(acc[c], SUB)
        if fx.const_expr(PAIR):
            up = _dot_add(acc[c + MULT], SUB)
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
                _weighted(_restore_value(dot, CODE), factor, scale, coeff, TAIL)
                .to(fx.BFloat16)
                .to(fx.Float32)
            )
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
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB, _, _, COMPACT, MULT, _, _, _, GRID, _, _, _ = LAYOUT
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
        a, w, scales, factors, ids, weights, out, E, N, K, TOP, ACT, LAYOUT
    ).launch(
        grid=(X, R, 1) if GRID else (R * X, 1, 1),
        block=(max(WAVE, WIDTH) * 1, 1, 1),
        stream=stream,
    )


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
    arrivals: fx.Tensor,
    encoded: fx.Tensor,
    dynamic: fx.Tensor,
    route_ids: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
):
    TILE, PERMUTE, METADATA = LAYOUT
    (
        BM,
        BN,
        BK,
        GM,
        GN,
        MASKED,
        TIE,
        LANES,
        SORTED,
        STRIPE,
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
        SKIP,
        FLEX,
        TRANSFER,
        FETCH,
        WHOLE,
        CACHE,
        DISTANCE,
        META,
        STAGGER,
        DPOL,
        WAVE_MAP,
        BANK,
        ISSUE,
        _,
        CVT_PAIR,
        CODE,
        VECTOR,
        TAIL,
        VISIT,
        SLAB,
        FOLD,
        OFFSET,
        FRINGE,
        MODE,
        SPLIT_BANDS,
        HEIGHT_TAG,
        READ_ORDER,
    ) = TILE
    DISTRIBUTE = (SPLIT_BANDS - 1) // 4
    MERGE = (SPLIT_BANDS - 1) % 4
    AHEAD = 1 if DISTANCE == 3 else DISTANCE
    PAIR = ACT != DOWN
    REPS = 2 if PAIR else 1
    NC = N
    CW, RW = (BN // GN, BM // GM)
    NT = CW * RW * WAVE
    GROUPS = BK // 16
    RESIDUE = K % BK
    SCALE_WIDTH = (8 if FRINGE & 1 else 4) if RESIDUE else GROUPS
    B_GROUPS = BK // 32
    A_GROUPS = BK // 16
    A_COUNT = BM * A_GROUPS
    B_COUNT = BN * REPS * B_GROUPS
    A_LOADS = (A_COUNT + NT - 1) // NT
    B_LOADS = (B_COUNT + NT - 1) // NT
    S_COUNT = BN * REPS
    COLS = GN // 16
    BANDS = GM // 16
    SLOTS = GM // 2
    S_LOADS = COLS * REPS
    PAD = 0
    WIDTH_B = BK
    GAP_A = 0
    GAP_B = 0
    STRIDE_A = BM * (BK + PAD)
    STRIDE_B = BN * REPS * (WIDTH_B + PAD)
    BUFFERS = 2 if DOUBLE else 1
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    STEPS = K // BK // 1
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

    def height(rows):
        if fx.const_expr(SPLIT_BANDS):
            if fx.const_expr(DISTRIBUTE == 0):
                return fx.Int32(GM)
            elif fx.const_expr(DISTRIBUTE == 2):
                return fx.ceildiv(rows, RW * 16) * 16
            else:
                group = wave // CW
                if fx.const_expr(DISTRIBUTE == 3):
                    group = RW - 1 - group
                bands = fx.ceildiv(rows, 16)
                return (
                    bands // RW + (group < bands % RW).select(fx.Int32(1), fx.Int32(0))
                ) * 16
        if fx.const_expr(FLEX == 3):
            current = (rows <= RW * 16).select(fx.Int32(16), fx.Int32(GM))
            if fx.const_expr(GM > 32):
                current = (rows <= RW * 32).select(
                    fx.min(current, fx.Int32(32)), current
                )
            return current
        return fx.Int32(GM)

    def begin(rows):
        if fx.const_expr(SPLIT_BANDS):
            if fx.const_expr(DISTRIBUTE in (0, 2)):
                return wave // CW * height(rows)
            else:
                group = wave // CW
                if fx.const_expr(DISTRIBUTE == 3):
                    group = RW - 1 - group
                bands = fx.ceildiv(rows, 16)
                return (bands // RW * group + fx.min(group, bands % RW)) * 16
        if fx.const_expr(FLEX == 3):
            return wave // CW * height(rows)
        return wave // CW * GM

    n_base = wave % CW * GN

    def scale_col(num):
        return n_base + lane % 16 + num % COLS * 16

    def operand_col(num):
        return n_base + lane % 16 + num % COLS * 16

    if fx.const_expr(GRID):
        tile = fx.block_idx.y * 1 + fx.block_idx.x % 1
    else:
        tile = fx.block_idx.x // (NC // BN * 1) * 1 + fx.block_idx.x % 1
    ordinal = fx.block_idx.x // 1 if GRID else fx.block_idx.x // 1 % (NC // BN)
    extent = fx.get_scalar(tiles.shape[0])
    if fx.const_expr(PAIR or MODE <= 8):
        tile, ordinal = _visit(tile, ordinal, extent, NC // BN, VISIT)
    COMPACT = MODE > 4 and (not PAIR)
    SWEEP = MODE > 8 and (not PAIR)
    ROLL = max(1, STRIPE // BN)
    if fx.const_expr(SWEEP):
        tile, group_index = _sweep_order(
            fx.block_idx.x // ROLL, fx.block_idx.y, extent, NC // (BN * ROLL), VISIT
        )
        ordinal = group_index * ROLL + fx.block_idx.x % ROLL
    column_base = ordinal * BN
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
        WOUT = STRIPE if STRIPE else N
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
        if fx.const_expr(FOLD):
            mult = scale_a[pos]
            coeff = fx.Float32(1.0)
        else:
            pair = fx.make_rmem_tensor(2, fx.Float32)
            refs = fx.flat_divide(scale_a, (2,))
            fx.copy(
                fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32),
                fx.slice(refs, (None, pos)),
                pair,
            )
            mult = pair[0]
            coeff = pair[1]
        return (mult, coeff)

    if fx.const_expr(SLAB):
        activations = _slab_view(a, K, SLAB)
    else:
        activations = a
    av = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(activations, max_size=False), (1, 16)
    )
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
    if fx.const_expr(CACHE):
        span = UNROLL * GROUPS
        reserved = fx.make_rmem_tensor(span * S_LOADS, fx.Uint8)
        full_scales = fx.flat_divide(reserved, (span,))
        scaled = fx.flat_divide(reserved, (GROUPS,))
        if fx.const_expr(CACHE and STEPS % UNROLL):
            sw = fx.make_view(
                fx.get_iter(scales),
                fx.make_layout(
                    (E, WIDTH, STEPS - UNROLL + 1, span),
                    (NROWS * (K // 16), K // 16, GROUPS, 1),
                ),
            )
            sv_pack = fx.rocdl.make_buffer_tensor(sw, max_size=False)
        else:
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
    copy_s = fx.make_copy_atom(fx.UniversalCopy(GROUPS * 8), fx.Uint8)
    alloc = fx.SharedAllocator()

    def plane_shape(rows, width, rule):
        levels = width // 16
        small = min(levels, 1 << (rule - 1) % 4)
        return fx.make_layout(
            ((16, rows // 16), (8, 2, small, levels // small)),
            ((8, 256 * small), (1, 128, 256, 16 * rows * small)),
        )

    def panel_layout(rows, width, transposed, gap, rule):
        if fx.const_expr(rule):
            return plane_shape(rows, width, rule)
        if fx.const_expr(transposed):
            return fx.make_layout((rows, (8, width // 8)), (8, (1, (rows + gap) * 8)))
        return fx.make_layout((rows, width), (width + PAD, 1))

    lhs = (
        alloc.allocate(fx.Array[fx.Float8E4M3FN, STRIDE_A * BUFFERS * 1, 16])
        .peek()
        .view(panel_layout(BM, BK, 0, GAP_A, 0))
    )
    rhs = (
        alloc.allocate(fx.Array[fx.Uint8, STRIDE_B * BUFFERS * 1, 16])
        .peek()
        .view(panel_layout(BN * REPS, WIDTH_B, 0, GAP_B, 0))
    )
    lhs = _swizzle(lhs, BK, 3, True, 7)
    rhs = _swizzle(rhs, WIDTH_B, 3, True, 7)
    length = 1 + NT // 32 if PAIR else BM + 1 if COMPACT else BM
    finished = (
        alloc.allocate(fx.Array[fx.Int32, length, 16])
        .peek()
        .view(fx.make_layout(length, 1))
        if MODE
        else arrivals
    )
    storage_spaces = ir.ArrayAttr.get(
        [
            ir.Attribute.parse("#gpu.address_space<global>"),
            ir.Attribute.parse("#gpu.address_space<workgroup>"),
        ]
    )

    def publish_global():
        fx.barrier(address_spaces=storage_spaces, scope=gpu.BarrierScope.Workgroup)

    A_ROWS = A_LOADS
    a_indices = fx.make_rmem_tensor(A_ROWS, fx.Int32)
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
    else:
        target_a = dst_a
    if fx.const_expr(AHEAD):
        incoming_b = fx.make_rmem_tensor(B_LOADS * 16, fx.Uint8)
        target_b = fx.flat_divide(incoming_b, (16,))
        if fx.const_expr(AHEAD == 2):
            middle_b = fx.make_rmem_tensor(B_LOADS * 16, fx.Uint8)
    else:
        target_b = dst_b
    if fx.const_expr(AHEAD):
        incoming_s = fx.make_rmem_tensor(S_LOADS * GROUPS, fx.Uint8)
        target_s = fx.flat_divide(incoming_s, (GROUPS,))
        if fx.const_expr(AHEAD == 2):
            middle_s = fx.make_rmem_tensor(S_LOADS * GROUPS, fx.Uint8)
    else:
        target_s = dst_s

    def advance():
        if fx.const_expr(AHEAD):
            if fx.const_expr(AHEAD == 2):
                buf_a.store(middle_a.load())
                middle_a.store(incoming_a.load())
            else:
                buf_a.store(incoming_a.load())
        if fx.const_expr(AHEAD):
            if fx.const_expr(AHEAD == 2):
                buf_b.store(middle_b.load())
                middle_b.store(incoming_b.load())
            else:
                buf_b.store(incoming_b.load())
        if fx.const_expr(AHEAD):
            if fx.const_expr(AHEAD == 2):
                buf_s.store(middle_s.load())
                middle_s.store(incoming_s.load())
            else:
                buf_s.store(incoming_s.load())

    right = fx.make_view(fx.get_iter(a), fx.make_layout((16, 16), (16, 1)))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    b = thread.make_fragment_B(right)
    acc = fx.make_rmem_tensor(COLS * REPS * SLOTS, fx.Float32)
    if fx.const_expr(BANK):
        bank_levels = K // BK
        bank_span = (1, 2, 4, 1)[TRANSFER % 4]
        bank_vector = bank_span * GROUPS
        bank_gap = 1 if TRANSFER % 4 == 3 else 0
        if fx.const_expr(TRANSFER < 4):
            bank_size = (S_COUNT + bank_gap) * bank_levels * GROUPS
            bank_stride = (GROUPS, (S_COUNT + bank_gap) * GROUPS, 1)
        else:
            bank_size = S_COUNT * (bank_levels + bank_gap) * GROUPS
            bank_stride = ((bank_levels + bank_gap) * GROUPS, GROUPS, 1)
        bank = (
            alloc.allocate(fx.Array[fx.Uint8, bank_size, 16])
            .peek()
            .view(fx.make_layout((S_COUNT, bank_levels, GROUPS), bank_stride))
        )
        scale_rows = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, bank_vector)
        )
        scale_read = fx.make_copy_atom(
            fx.rocdl.BufferCopy32b(SPOL)
            if bank_vector == 4
            else fx.rocdl.BufferCopy64b(SPOL)
            if bank_vector == 8
            else fx.rocdl.BufferCopy128b(SPOL),
            fx.Uint8,
        )

    def place(row, stage):
        return row

    def load_bank(expert):
        count = S_COUNT * (bank_levels // bank_span)

        def put(point):
            row = point // (bank_levels // bank_span)
            chunk = point % (bank_levels // bank_span)
            column = column_base + row % BN + row // BN * N
            packed = fx.make_rmem_tensor(bank_vector, fx.Uint8)
            source = fx.slice(scale_rows, (0, 0, None, expert, column, chunk))
            fx.copy(scale_read, source, packed)
            pieces = fx.flat_divide(packed, (GROUPS,))
            for off in fx.range_constexpr(bank_span):
                target = fx.slice(
                    bank,
                    (
                        place(row, chunk * bank_span + off),
                        chunk * bank_span + off,
                        None,
                    ),
                )
                fx.copy(copy_s, fx.slice(pieces, (None, off)), target)

        for j in fx.range_constexpr((count + NT - 1) // NT):
            point = tid + j * NT
            if True if (j + 1) * NT <= count else point < count:
                put(point)

    def rotate(expert, stage):
        if fx.const_expr(STAGGER):
            steps = K // BK
            shift = (STAGGER - 1) % 4
            policy = (STAGGER - 1) // 4
            q = column_base // BN
            if fx.const_expr(STAGGER >= 32):
                dx = (STAGGER - 32) % 16
                dy = (STAGGER - 32) // 16 % 16
                order = (STAGGER - 32) // 256
                if fx.const_expr(order == 0):
                    start = (q * dx + tile * dy) % steps
                elif fx.const_expr(order == 1):
                    start = (q * dx + expert * dy) % steps
                else:
                    mask = (1 << steps.bit_length() - 1) - 1
                    start = (q * dx ^ tile * dy) & mask
            elif fx.const_expr(policy == 0):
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
        return stage

    def read_bank(expert, stage):
        if fx.const_expr(STAGGER):
            stage = rotate(expert, stage)
        codes = fx.flat_divide(active_s, (GROUPS,))
        for j in fx.range_constexpr(COLS * REPS):
            row = scale_col(j) + j // COLS * BN
            fx.copy(
                copy_s,
                fx.slice(bank, (place(row, stage), stage, None)),
                fx.slice(codes, (None, j)),
            )

    def offset_copy(view, target, row, col, vector, scalar, width, policy, split):
        if fx.const_expr(split):
            point = fx.make_coord(row, column_base, 0)
            base = fx.get_scalar(fx.crd2idx(point, view.layout))
            step = fx.get_scalar(
                fx.crd2idx(fx.make_coord(0, col - column_base, 0), view.layout)
            )
            address = step + vector
            common = base + scalar
        else:
            point = fx.make_coord(row, col, 0)
            address = fx.get_scalar(fx.crd2idx(point, view.layout)) + vector
            common = scalar
        data = fx.rocdl.make_buffer_tensor(view, max_size=False)
        resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(data))
        if fx.const_expr(width == 4):
            word = fx.rocdl.raw_ptr_buffer_load(
                fx.Uint32.ir_type,
                resource,
                fx.Int32(address),
                fx.Int32(common),
                aux=policy,
            )
            words = fx.make_rmem_tensor(1, fx.Uint32)
            words[0] = fx.Uint32(word)
        else:
            words = fx.make_rmem_tensor(width // 4, fx.Uint32)
            value = fx.rocdl.raw_ptr_buffer_load(
                words.load().type,
                resource,
                fx.Int32(address),
                fx.Int32(common),
                aux=policy,
            )
            words.store(value)
        target.store(words.load().bitcast(fx.Uint8))

    def offset_input(target, row, chunk, stage):
        data = fx.rocdl.make_buffer_tensor(a, max_size=False)
        resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(data))
        point = fx.make_coord(row, chunk * 16)
        address = fx.get_scalar(fx.crd2idx(point, a.layout))
        width = 4
        words = fx.make_rmem_tensor(width, fx.Uint32)
        value = fx.rocdl.raw_ptr_buffer_load(
            words.load().type,
            resource,
            fx.Int32(address),
            fx.Int32(stage * BK),
            aux=APOL,
        )
        words.store(value)
        target.store(words.load().bitcast(fx.Float8E4M3FN))

    # Read a K panel of checkpoint bytes, matching scales and routed FP8 rows.
    def fetch(expert, stage, which, last=False):
        if fx.const_expr(STAGGER and (not last)):
            stage = rotate(expert, stage)
        for j in fx.range_constexpr(B_LOADS):
            point = tid + j * NT
            row = point // B_GROUPS
            col = column_base + row % BN + row // BN * N
            chunk = stage * B_GROUPS + tid % B_GROUPS
            if fx.const_expr(last):
                chunk = fx.min(chunk, fx.Int32(K // 32 - 1))
            src = fx.slice(bv, (0, 0, None, expert, col, chunk))
            if True if (j + 1) * NT <= B_COUNT else point < B_COUNT:
                if fx.const_expr(OFFSET & 2):
                    offset_copy(
                        w,
                        fx.slice(target_b, (None, j)),
                        expert,
                        col,
                        tid % B_GROUPS * 16,
                        stage * (BK // 2),
                        16,
                        WPOL,
                        OFFSET & 8,
                    )
                else:
                    fx.copy(read_b, src, fx.slice(target_b, (None, j)))
        if fx.const_expr(RESIDUE):
            chunks = fx.flat_divide(buf_s, (SCALE_WIDTH,))
            units = GROUPS // SCALE_WIDTH
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + scale_col(j) + j // COLS * N
                for unit in fx.range_constexpr(units):
                    pos = stage * units + unit
                    if fx.const_expr(last and unit >= RESIDUE // (16 * SCALE_WIDTH)):
                        pos = K // (16 * SCALE_WIDTH) - 1
                    src = fx.slice(sv, (0, 0, None, expert, col, pos))
                    fx.copy(read_s, src, fx.slice(chunks, (None, j * units + unit)))
        elif fx.const_expr(CACHE):
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + scale_col(j) + j // COLS * N
                if fx.const_expr(which % UNROLL == 0):
                    if fx.const_expr(STEPS % UNROLL):
                        src = fx.slice(sv_pack, (expert, col, stage, None))
                    else:
                        src = fx.slice(
                            sv_pack, (0, 0, None, expert, col, stage // UNROLL)
                        )
                    if fx.const_expr(OFFSET & 4):
                        offset_copy(
                            scales,
                            fx.slice(full_scales, (None, j)),
                            expert,
                            col,
                            0,
                            stage * GROUPS,
                            span,
                            SPOL,
                            OFFSET & 8,
                        )
                    else:
                        fx.copy(scale_load, src, fx.slice(full_scales, (None, j)))
                fx.copy(
                    copy_s,
                    fx.slice(scaled, (None, j * UNROLL + which % UNROLL)),
                    fx.slice(target_s, (None, j)),
                )
        elif fx.const_expr(not BANK):
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + scale_col(j) + j // COLS * N
                src = fx.slice(sv, (0, 0, None, expert, col, stage))
                if fx.const_expr(OFFSET & 4):
                    offset_copy(
                        scales,
                        fx.slice(target_s, (None, j)),
                        expert,
                        col,
                        0,
                        stage * GROUPS,
                        GROUPS,
                        SPOL,
                        OFFSET & 8,
                    )
                else:
                    fx.copy(read_s, src, fx.slice(target_s, (None, j)))
        for j in fx.range_constexpr(A_LOADS):
            point = tid + j * NT
            chunk = stage * A_GROUPS + tid % A_GROUPS
            if fx.const_expr(last):
                chunk = fx.min(chunk, fx.Int32(K // 16 - 1))
            if fx.const_expr(SLAB):
                r, c = _slab_pos(
                    a_indices[j], chunk, fx.get_scalar(a.shape[0]), K, 16, SLAB
                )
                if fx.const_expr(SKIP == 1):
                    r = (a_indices[j] >= 0).select(r, fx.Int32(-1))
                src = fx.slice(av, (0, None, r, c))
            else:
                src = fx.slice(av, (0, None, a_indices[j], chunk))
            if fx.const_expr(SKIP >= 2):
                if a_indices[j] >= 0:
                    if fx.const_expr(OFFSET & 1):
                        offset_input(
                            fx.slice(target_a, (None, j)),
                            a_indices[j],
                            tid % A_GROUPS,
                            stage,
                        )
                    else:
                        fx.copy(read_a, src, fx.slice(target_a, (None, j)))
            elif True if (j + 1) * NT <= A_COUNT else point < A_COUNT:
                if fx.const_expr(OFFSET & 1):
                    offset_input(
                        fx.slice(target_a, (None, j)),
                        a_indices[j],
                        tid % A_GROUPS,
                        stage,
                    )
                else:
                    fx.copy(read_a, src, fx.slice(target_a, (None, j)))

    def publish_b(target, j, point):
        row = point // B_GROUPS
        chunk = point % B_GROUPS
        words = buf_b.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(4):
            pair = fx.make_rmem_tensor(2, fx.Uint32)
            pair[0], pair[1] = _weight_codes(fx.Uint32(words[j * 4 + word]), CODE)
            codes = fx.make_rmem_tensor(8, fx.Uint8)
            codes.store(pair.load().bitcast(fx.Uint8))
            fx.copy(copy_b, codes, fx.slice(target, (0, None, row, chunk * 4 + word)))

    def publish_a(target, j, point):
        source = fx.flat_divide(buf_a, (8,))
        for word in fx.range_constexpr(2):
            src = fx.slice(source, (None, j * 2 + word))
            dst = fx.slice(
                target, (0, None, point // A_GROUPS, point % A_GROUPS * 2 + word)
            )
            fx.copy(copy_a, src, dst)

    def put_weights(which):
        target_b = fx.flat_divide(_stage(rhs, which, STRIDE_B), (1, 8))
        for j in fx.range_constexpr(B_LOADS):
            point = tid + j * NT
            if True if (j + 1) * NT <= B_COUNT else point < B_COUNT:
                publish_b(target_b, j, point)

    def put_rows(which):
        target_a = fx.flat_divide(_stage(lhs, which, STRIDE_A), (1, 8))
        for j in fx.range_constexpr(A_LOADS):
            point = tid + j * NT
            if fx.const_expr(SKIP == 3):
                if a_indices[j] >= 0:
                    publish_a(target_a, j, point)
            elif True if (j + 1) * NT <= A_COUNT else point < A_COUNT:
                publish_a(target_a, j, point)

    def publish(which, finish):
        if fx.const_expr(not BANK):
            active_s.store(buf_s.load())
        put_weights(which)
        put_rows(which)
        if fx.const_expr(finish):
            sync()

    def read_scale(word, index):
        if fx.const_expr(CVT_PAIR):
            return _scale_pair(word, index)
        else:
            return _scale_lane(word, index)

    # Accumulate each group of 16 with its own scale before advancing K.
    def multiply(which, base, live, sums, end=GROUPS, first=0, write_next=False):
        model = fx.make_view(fx.get_iter(a), fx.make_layout((live, 16), (16, 1)))
        left = thread.make_fragment_A(model)
        partial = thread.make_fragment_C(model)
        source_a = fx.flat_divide(_stage(lhs, which, STRIDE_A), (1, 8))
        source_b = fx.flat_divide(_stage(rhs, which, STRIDE_B), (1, 8))
        if fx.const_expr(
            READ_ORDER
            and end == GROUPS
            and (READ_ORDER >= 128 or (live == GM and first == 0))
        ):
            COUNT_REGS = SLOTS * COLS * REPS
            LENGTH = 16 if COUNT_REGS == 48 else min(32, COUNT_REGS)
            PORTIONS = COUNT_REGS // LENGTH
            split_regs = fx.flat_divide(sums, (LENGTH,))
            args = []
            for block in fx.range_constexpr(PORTIONS):
                args.append(fx.slice(split_regs, (None, block)).load())
            x_base = fx.Uint32(fx.ptrtoint(fx.get_iter(_stage(lhs, which, STRIDE_A))))
            w_base = fx.Uint32(fx.ptrtoint(fx.get_iter(_stage(rhs, which, STRIDE_B))))
            x_row = (base + lane % 16) * BK
            w_row = (n_base + lane % 16) * BK
            x_shift = x_row >> 4 & BK - 8 ^ half * 8
            w_shift = w_row >> 4 & BK - 8 ^ half * 8
            for step in fx.range_constexpr(GROUPS):
                args.append(
                    (x_base + fx.Uint32(x_row + (x_shift ^ step * 16))).ir_value()
                )
                args.append(
                    (w_base + fx.Uint32(w_row + (w_shift ^ step * 16))).ir_value()
                )
                for col in fx.range_constexpr(COLS * REPS):
                    if fx.const_expr(LANES):
                        sw = active_s.load().bitcast(fx.Uint32)
                        scale = read_scale(
                            fx.Uint32(sw[(col * GROUPS + step) // 4]),
                            (col * GROUPS + step) % 4,
                        )
                    else:
                        scale = _scale_value(active_s[col * GROUPS + step].to(fx.Int32))
                    args.append(scale.ir_value())
            asm, bindings = _matrix_schedule(
                live // 16, COLS, REPS, BN, BK, READ_ORDER, BANDS, first // 16, 0, BM, 0
            )
            if fx.const_expr(PORTIONS == 1):
                sums.store(
                    llvm.inline_asm(
                        args[0].type, args, asm, bindings, has_side_effects=True
                    )
                )
            else:
                if fx.const_expr(PORTIONS == 4):
                    result_type = ir.Type.parse(
                        "!llvm.struct<(vector<32xf32>, vector<32xf32>, vector<32xf32>, vector<32xf32>)>"
                    )
                elif fx.const_expr(PORTIONS == 3 and LENGTH == 32):
                    result_type = ir.Type.parse(
                        "!llvm.struct<(vector<32xf32>, vector<32xf32>, vector<32xf32>)>"
                    )
                elif fx.const_expr(PORTIONS == 3):
                    result_type = ir.Type.parse(
                        "!llvm.struct<(vector<16xf32>, vector<16xf32>, vector<16xf32>)>"
                    )
                else:
                    result_type = ir.Type.parse(
                        "!llvm.struct<(vector<32xf32>, vector<32xf32>)>"
                    )
                result = llvm.inline_asm(
                    result_type, args, asm, bindings, has_side_effects=True
                )
                for block in fx.range_constexpr(PORTIONS):
                    fx.slice(split_regs, (None, block)).store(
                        llvm.extractvalue(args[0].type, result, [block])
                    )
        else:
            for step in fx.range_constexpr(end):
                for band in fx.range_constexpr(live // 16):
                    src = fx.slice(
                        source_a,
                        (0, None, base + lane % 16 + band * 16, step * 2 + half),
                    )
                    fx.copy(copy_a, src, fx.slice(left, (None, band, 0)))
                for col in fx.range_constexpr(COLS * REPS):
                    n = operand_col(col) + col // COLS * BN
                    src = fx.slice(source_b, (0, None, n, step * 2 + half))
                    data = fx.make_rmem_tensor(8, fx.Uint8)
                    fx.copy(copy_b, src, data)
                    b.store(data.load().bitcast(fx.Float8E4M3FN))
                    if fx.const_expr(LANES):
                        sw = active_s.load().bitcast(fx.Uint32)
                        scale = read_scale(
                            fx.Uint32(sw[(col * GROUPS + step) // 4]),
                            (col * GROUPS + step) % 4,
                        )
                    else:
                        scale = _scale_value(active_s[col * GROUPS + step].to(fx.Int32))
                    partial.fill(0)
                    fx.gemm(atom, partial, left, b, partial)
                    for slot in fx.range_constexpr(live // 2):
                        index = col * SLOTS + slot + first // 2
                        sums[index] = _fma(partial[slot], scale, sums[index])

    def compute(which, rows, sums):
        base = begin(rows)
        count = (
            fx.min(rows - base, height(rows))
            if SPLIT_BANDS
            else height(rows)
            if FLEX == 3
            else rows - base
        )
        if fx.const_expr(SPLIT_BANDS):
            if fx.const_expr(MERGE == 0):
                if fx.const_expr(GM == 64):
                    if count > 48:
                        multiply(which, base, 64, sums)
                    elif count > 32:
                        multiply(which, base, 48, sums)
                    elif count > 16:
                        multiply(which, base, 32, sums)
                    else:
                        multiply(which, base, 16, sums)
                elif fx.const_expr(GM == 48):
                    if count > 32:
                        multiply(which, base, 48, sums)
                    elif count > 16:
                        multiply(which, base, 32, sums)
                    else:
                        multiply(which, base, 16, sums)
                elif count > 16:
                    multiply(which, base, 32, sums)
                else:
                    multiply(which, base, 16, sums)
            elif fx.const_expr(MERGE == 1):
                if fx.const_expr(GM == 64):
                    if count <= 16:
                        multiply(which, base, 16, sums)
                    elif count <= 32:
                        multiply(which, base, 32, sums)
                    elif count <= 48:
                        multiply(which, base, 48, sums)
                    else:
                        multiply(which, base, 64, sums)
                elif fx.const_expr(GM == 48):
                    if count <= 16:
                        multiply(which, base, 16, sums)
                    elif count <= 32:
                        multiply(which, base, 32, sums)
                    else:
                        multiply(which, base, 48, sums)
                elif count <= 16:
                    multiply(which, base, 16, sums)
                else:
                    multiply(which, base, 32, sums)
            elif fx.const_expr(MERGE == 2 and GM >= 48):
                if count > 16:
                    multiply(which, base, 32, sums)
                else:
                    multiply(which, base, 16, sums)
                if fx.const_expr(GM == 64):
                    if count > 48:
                        multiply(which, base + 32, 32, sums, GROUPS, 32)
                    elif count > 32:
                        multiply(which, base + 32, 16, sums, GROUPS, 32)
                elif count > 32:
                    multiply(which, base + 32, 16, sums, GROUPS, 32)
            else:
                multiply(which, base, 16, sums)
                for band in fx.range_constexpr(1, GM // 16):
                    if count > band * 16:
                        multiply(which, base + band * 16, 16, sums, GROUPS, band * 16)
        elif fx.const_expr(FLEX >= 4 and GM == 64):
            cap = 16 * (FLEX % 4 + 2)
            if fx.const_expr(FLEX >= 8):
                multiply(which, base, cap - 16, sums)
                if count > cap - 16:
                    multiply(which, base + cap - 16, 16, sums, GROUPS, cap - 16)
            else:
                multiply(which, base, cap, sums)
            if count > cap:
                multiply(which, base + cap, GM - cap, sums, GROUPS, cap)
        elif fx.const_expr(FLEX >= 4):
            cap = 16 * (FLEX % 4 + 2)
            if fx.const_expr(FLEX >= 8):
                if count <= cap - 16:
                    multiply(which, base, cap - 16, sums)
                elif count <= cap:
                    multiply(which, base, cap, sums)
                else:
                    multiply(which, base, GM, sums)
            elif count <= cap:
                multiply(which, base, cap, sums)
            else:
                multiply(which, base, GM, sums)
        elif fx.const_expr(FLEX >= 2 and GM > 32):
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

    # Overlap the next read with matrix work on the staged operands.
    def step_panel(expert, rows, stage, which, more=True, live=0):
        if fx.const_expr(AHEAD):
            advance()
            if fx.const_expr(more):
                # Select the scale bytes for the prefetched panel.
                fetch(expert, stage + AHEAD, which + AHEAD)
                if fx.const_expr(DISTANCE == 3):
                    fx.rocdl.sched_barrier(0)
        else:
            fetch(expert, stage, which)
        if fx.const_expr(BANK):
            read_bank(expert, stage - 1)
        if fx.const_expr(live):
            multiply((which - 1) % BUFFERS, begin(rows), live, acc)
        elif begin(rows) < rows:
            compute((which - 1) % BUFFERS, rows, acc)
        if fx.const_expr(ISSUE):
            width = 1 << (ISSUE - 1) % 4
            pattern = (ISSUE - 1) // 4
            calls = BANDS * COLS * REPS * GROUPS
            for slot in fx.range_constexpr(calls // width):
                if fx.const_expr(pattern == 5):
                    fx.rocdl.sched_group_barrier(8, width, 0)
                if fx.const_expr(pattern >= 2):
                    fx.rocdl.sched_group_barrier(256, width, 0)
                if fx.const_expr(pattern != 2):
                    count = (4, 8, 0, 4, 8, 6)[pattern]
                    fx.rocdl.sched_group_barrier(2, width * count, 0)
                if fx.const_expr(pattern != 5):
                    fx.rocdl.sched_group_barrier(8, width, 0)
        if fx.const_expr(not DOUBLE):
            sync()
        publish(which % BUFFERS, True)

    active = tile < total[0 if PAIR else 1]
    if active:
        expert, first, rows = (tiles[tile, 0], tiles[tile, 1], tiles[tile, 2])
        m_base = begin(rows)
        limit = (
            fx.min(m_base + height(rows), rows) if FLEX == 3 or SPLIT_BANDS else rows
        )
        factor = fx.Float32(1.0) if FOLD >= 2 else factors[expert]
        if fx.const_expr(CODE >= 5):
            factor = factor * 64.0
        for j in fx.range_constexpr(A_ROWS):
            row = (tid + j * NT) // A_GROUPS
            pos = first + fx.min(row, rows - 1)
            index = token(order[pos]) if PAIR else pos
            if fx.const_expr(SKIP):
                a_indices[j] = (row < rows).select(index, fx.Int32(-1))
            else:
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
                    one_scale = scale_a[token(route) if PAIR else pos]
                    if fx.const_expr(PAIR):
                        row_factors[batch] = one_scale
                    else:
                        one_weight = weights[route]
                        row_factors[batch] = one_scale
                        mixing[batch] = one_weight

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
        if fx.const_expr(BANK):
            load_bank(expert)
        fetch(expert, 0, 0)
        if fx.const_expr(HEIGHT_TAG):

            def fixed_loop(live):
                if fx.const_expr(CACHE and STEPS % UNROLL):
                    prefix = STEPS % UNROLL
                    for off in fx.range_constexpr(1, prefix):
                        step_panel(expert, rows, off, off, True, live)
                    for loop in range(STEPS // UNROLL):
                        for off in fx.range_constexpr(UNROLL):
                            step_panel(
                                expert,
                                rows,
                                prefix + loop * UNROLL + off,
                                off,
                                True,
                                live,
                            )
                else:
                    for loop in range((STEPS - 1) // UNROLL):
                        for off in fx.range_constexpr(UNROLL):
                            step_panel(
                                expert,
                                rows,
                                loop * UNROLL + off + 1,
                                off + 1,
                                True,
                                live,
                            )
                    for off in fx.range_constexpr((STEPS - 1) % UNROLL):
                        step_panel(
                            expert,
                            rows,
                            (STEPS - 1) // UNROLL * UNROLL + off + 1,
                            off + 1,
                            True,
                            live,
                        )

            publish(0, True)
            if fx.const_expr(HEIGHT_TAG <= 4):
                spare = (16, 32, GM, GM * 2)[HEIGHT_TAG - 1]
                if rows > BM - spare:
                    fixed_loop(GM)
                else:
                    fixed_loop(0)
            elif fx.const_expr(HEIGHT_TAG == 5):
                if rows <= RW * 16:
                    fixed_loop(16)
                else:
                    fixed_loop(GM)
            elif rows <= RW * 16:
                fixed_loop(16)
            elif rows <= RW * 32:
                fixed_loop(32)
            else:
                fixed_loop(GM)
        elif fx.const_expr(AHEAD):
            advance()
            if fx.const_expr(AHEAD == 2):
                advance()
            publish(0, True)
            fetch(expert, 1, 1)
            if fx.const_expr(AHEAD == 2):
                advance()
                fetch(expert, 2, 2)
            for loop in range((STEPS - 1 - AHEAD) // UNROLL):
                for off in fx.range_constexpr(UNROLL):
                    step_panel(expert, rows, loop * UNROLL + off + 1, off + 1)
            for off in fx.range_constexpr((STEPS - 1 - AHEAD) % UNROLL):
                step_panel(
                    expert,
                    rows,
                    (STEPS - 1 - AHEAD) // UNROLL * UNROLL + off + 1,
                    off + 1,
                )
            for off in fx.range_constexpr(AHEAD):
                step_panel(
                    expert, rows, STEPS - AHEAD + off, STEPS - AHEAD + off, False
                )
        else:
            publish(0, True)
            if fx.const_expr(CACHE and STEPS % UNROLL):
                prefix = STEPS % UNROLL
                for off in fx.range_constexpr(1, prefix):
                    step_panel(expert, rows, off, off)
                for loop in range(STEPS // UNROLL):
                    for off in fx.range_constexpr(UNROLL):
                        step_panel(expert, rows, prefix + loop * UNROLL + off, off)
            else:
                for loop in range((STEPS - 1) // UNROLL):
                    for off in fx.range_constexpr(UNROLL):
                        step_panel(expert, rows, loop * UNROLL + off + 1, off + 1)
                for off in fx.range_constexpr((STEPS - 1) % UNROLL):
                    step_panel(
                        expert, rows, (STEPS - 1) // UNROLL * UNROLL + off + 1, off + 1
                    )
        if fx.const_expr(BANK):
            read_bank(expert, STEPS - 1)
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
                short_w = fx.flat_divide(rhs, (1, 8))
                short_x = fx.flat_divide(lhs, (1, 8))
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
                fetch(expert, STEPS, 0, True)
                if begin(rows) < rows:
                    compute(0, rows, acc)
                sync()
                publish(0, True)
            if begin(rows) < rows:
                multiply(0, begin(rows), GM, acc, RESIDUE // 16)
        elif begin(rows) < rows:
            compute((STEPS - 1) % BUFFERS, rows, acc)

        # Return only the rows named by the worklist entry.
        def finish(acc, out, weights):
            if fx.const_expr(TIE):
                PACK = TIE
                for i in fx.range_constexpr(COLS * REPS * SLOTS // PACK):
                    z = fx.make_rmem_tensor(PACK, fx.Float32)
                    for j in fx.range_constexpr(PACK):
                        z[j] = acc[i * PACK + j]
                    v = z.load()
                    z.store(
                        llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True)
                    )
                    for j in fx.range_constexpr(PACK):
                        acc[i * PACK + j] = z[j]
            if fx.const_expr(VECTOR):
                V = 2 << (VECTOR - 1) % 3
                if fx.const_expr(MASKED):
                    result = fx.flat_divide(
                        fx.rocdl.make_buffer_tensor(out, max_size=False), (1, V)
                    )
                    store = fx.make_copy_atom(
                        fx.rocdl.BufferCopy32b(DPOL)
                        if V == 2
                        else fx.rocdl.BufferCopy64b(DPOL)
                        if V == 4
                        else fx.rocdl.BufferCopy128b(DPOL),
                        fx.BFloat16,
                    )
                else:
                    result = fx.flat_divide(out, (1, V))
                    store = fx.make_copy_atom(fx.UniversalCopy(V * 16), fx.BFloat16)
                if fx.const_expr(FETCH and (not EARLY)):
                    gather(routes, row_factors, mixing)

                def stripe_output(complete):
                    for group in fx.range_constexpr(SLOTS // V):
                        raw = fx.make_rmem_tensor(COLS * V, fx.BFloat16)
                        dest = fx.Int32(0)
                        for j in fx.range_constexpr(V):
                            slot = group * V + j
                            row = m_base + fx.get_scalar(owned[slot][0])
                            pos = (
                                first + row
                                if complete
                                else first + fx.min(row, rows - 1)
                            )
                            if fx.const_expr(FETCH):
                                route = broadcast(routes[slot // 16], slot)
                                mult = broadcast(
                                    row_factors[slot // 16].bitcast(fx.Int32), slot
                                ).bitcast(fx.Float32)
                                if fx.const_expr(not PAIR):
                                    wt = broadcast(
                                        mixing[slot // 16].bitcast(fx.Int32), slot
                                    ).bitcast(fx.Float32)
                            elif fx.const_expr(EARLY):
                                route = routed[slot]
                                mult = row_scales[slot]
                                if fx.const_expr(not PAIR):
                                    wt = route_weights[slot]
                            else:
                                route = order[pos]
                                if fx.const_expr(META):
                                    mult, wt = route_values(pos)
                                else:
                                    mult = scale_a[token(route) if PAIR else pos]
                                    if fx.const_expr(not PAIR):
                                        wt = weights[route]
                            to = pos if PAIR or SORTED else route
                            if fx.const_expr(not complete):
                                to = (row < limit).select(to, fx.Int32(-1))
                            dest = (lane % V == j).select(to, dest)
                            for col in fx.range_constexpr(COLS):
                                index = col * SLOTS + slot
                                if fx.const_expr(PAIR):
                                    g = _rescale(
                                        _restore_value(acc[index], CODE),
                                        factor,
                                        mult,
                                        TAIL,
                                    )
                                    u = _rescale(
                                        _restore_value(acc[COLS * SLOTS + index], CODE),
                                        factor,
                                        mult,
                                        TAIL,
                                    )
                                    raw[col * V + j] = _output_pair(
                                        g, u, ACT, FAST, ROUND, PACK_OUT, TAIL
                                    )
                                else:
                                    raw[col * V + j] = _store_bf16(
                                        _weighted(
                                            _restore_value(acc[index], CODE),
                                            factor,
                                            mult,
                                            wt,
                                            TAIL,
                                        ),
                                        PACK_OUT,
                                    )
                        for col in fx.range_constexpr(COLS):
                            channel = column_base + n_base + col * 16 + lane % 16
                            data = fx.make_rmem_tensor(V, fx.BFloat16)
                            for j in fx.range_constexpr(V):
                                data[j] = raw[col * V + j]
                            packed = _transpose(data, lane, V, VECTOR >= 4)
                            if fx.const_expr(STRIPE):
                                row = (dest >= 0).select(
                                    dest
                                    + channel // STRIPE * fx.get_scalar(order.shape),
                                    fx.Int32(-1),
                                )
                                channel = channel % STRIPE
                            else:
                                row = dest
                            if True if MASKED or complete else row >= 0:
                                fx.copy(
                                    store,
                                    packed,
                                    fx.slice(result, (0, None, row, channel // V)),
                                )

                if fx.const_expr(WHOLE):
                    if m_base + GM <= limit:
                        stripe_output(True)
                    else:
                        stripe_output(False)
                else:
                    stripe_output(False)
            else:
                if fx.const_expr(MASKED):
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
                            g = _rescale(
                                _restore_value(acc[index], CODE), factor, x_scale, TAIL
                            )
                            u = _rescale(
                                _restore_value(acc[COLS * SLOTS + index], CODE),
                                factor,
                                x_scale,
                                TAIL,
                            )
                            answer = _output_pair(
                                g, u, ACT, FAST, ROUND, PACK_OUT, TAIL
                            )
                            dest = pos
                        else:
                            scale = (
                                multiplier
                                if FETCH or META
                                else row_scales[slot]
                                if EARLY
                                else scale_a[pos]
                            )
                            coeff = (
                                coefficient
                                if FETCH or META
                                else route_weights[slot]
                                if EARLY
                                else weights[route]
                            )
                            weighted = _weighted(
                                _restore_value(acc[index], CODE),
                                factor,
                                scale,
                                coeff,
                                TAIL,
                            )
                            answer = _store_bf16(weighted, PACK_OUT)
                            dest = pos if SORTED else route
                            if fx.const_expr(STRIPE):
                                dest = dest + channel // STRIPE * fx.get_scalar(
                                    order.shape
                                )
                                channel = channel % STRIPE
                        if fx.const_expr(MASKED):
                            at = (
                                dest
                                if complete
                                else (row < limit).select(dest, fx.Int32(-1))
                            )
                            reg = fx.make_rmem_tensor(1, fx.BFloat16)
                            reg[0] = answer
                            fx.copy(
                                store, reg, fx.slice(result, (0, None, at, channel))
                            )
                        else:
                            out[dest, channel] = answer

                def output(complete):
                    for slot in fx.range_constexpr(SLOTS):
                        row = m_base + fx.get_scalar(owned[slot][0])
                        if True if complete or MASKED else row < limit:
                            emit(slot, row, complete)

                if fx.const_expr(WHOLE):
                    if m_base + GM <= limit:
                        output(True)
                    else:
                        output(False)
                else:
                    output(False)

        finish(acc, out, weights)
        if fx.const_expr(MODE):
            if tid == 0 if COMPACT else False:
                finished[BM] = fx.Int32(0)

            def finalize(finished, dynamic):
                publish_global()
                if fx.const_expr(PAIR):
                    GRAIN = (32, 16, 64)[(MODE - 1) % 3]
                    RECORD = (N // 8 + GRAIN - 1) // GRAIN
                    RING = NT // GRAIN
                    if tid == 0:
                        ticket = fx.atomic_add(
                            fx.get_iter(arrivals) + tile,
                            1,
                            ordering=fx.AtomicOrdering.AcqRel,
                            syncscope=fx.rocdl.SyncScope.Agent,
                        )
                        finished[0] = ticket
                    publish_global()
                    if finished[0] == N // BN - 1:
                        vec = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
                        write = fx.make_copy_atom(
                            fx.UniversalCopy64b(), fx.Float8E4M3FN
                        )
                        values = fx.flat_divide(out, (1, 8))
                        ROUTE_SLAB = PERMUTE >> 1
                        if fx.const_expr(ROUTE_SLAB):
                            codes = fx.flat_divide(
                                _slab_view(encoded, N, ROUTE_SLAB), (1, 8)
                            )
                        else:
                            codes = fx.flat_divide(encoded, (1, 8))
                        pos = tid // GRAIN
                        enc_lane = tid % GRAIN
                        ROWS_AHEAD = 1
                        END_ROW = BM
                        for start in range(0, END_ROW, RING * ROWS_AHEAD):
                            for turn in fx.range_constexpr(ROWS_AHEAD):
                                rel = pos + start + RING * turn
                                live = rel < rows
                                at = first + fx.min(rel, rows - 1)
                                vals = fx.make_rmem_tensor(8 * RECORD, fx.BFloat16)
                                vals.fill(0)
                                result_subview = fx.flat_divide(vals, (8,))
                                amax = fx.Float32(0)
                                if live:
                                    for rep in fx.range_constexpr(RECORD):
                                        g = enc_lane + GRAIN * rep
                                        if g < N // 8:
                                            fx.copy(
                                                vec,
                                                fx.slice(values, (0, None, at, g)),
                                                fx.slice(result_subview, (None, rep)),
                                            )
                                        if fx.const_expr(MODE <= 3):
                                            for octet in fx.range_constexpr(8):
                                                amax = fx.maximumf(
                                                    amax,
                                                    fx.absf(
                                                        vals[rep * 8 + octet].to(
                                                            fx.Float32
                                                        )
                                                    ),
                                                )
                                    if fx.const_expr(MODE > 3):
                                        pairbits = vals.load().bitcast(fx.Uint32)
                                        both = fx.Uint32(0)
                                        for item in fx.range_constexpr(4 * RECORD):
                                            val = fx.Uint32(pairbits[item]) & 2147450879
                                            both = fx.Uint32(
                                                llvm.inline_asm(
                                                    fx.Uint32.ir_type,
                                                    [both.ir_value(), val.ir_value()],
                                                    "v_pk_max_u16 $0, $1, $2",
                                                    "=v,v,v",
                                                    has_side_effects=False,
                                                )
                                            )
                                        amax = fx.maximumf(
                                            (both << 16).bitcast(fx.Float32),
                                            (both & fx.Uint32(4294901760)).bitcast(
                                                fx.Float32
                                            ),
                                        )
                                for bit in fx.range_constexpr(4 if GRAIN == 16 else 5):
                                    amax = fx.maximumf(
                                        amax, fx.shuffle_xor(amax, 1 << bit, WAVE)
                                    )
                                if fx.const_expr(GRAIN > 32):
                                    if lane == 0:
                                        finished[tid // WAVE + 1] = amax.bitcast(
                                            fx.Int32
                                        )
                                    sync()
                                    amax = fx.maximumf(
                                        amax,
                                        finished[(tid // WAVE ^ 1) + 1].bitcast(
                                            fx.Float32
                                        ),
                                    )
                                    sync()
                                factor_out = (amax == 0.0).select(
                                    fx.Float32(1.0), amax * 0.002232142857142857
                                )
                                inv = 1.0 / factor_out
                                if live:
                                    if enc_lane == 0:
                                        if fx.const_expr(METADATA):
                                            dynamic[2 * at] = factor_out
                                            dynamic[2 * at + 1] = weights[order[at]]
                                        else:
                                            dynamic[at] = factor_out
                                    for rep in fx.range_constexpr(RECORD):
                                        g = enc_lane + GRAIN * rep
                                        if g < N // 8:
                                            pair = fx.make_rmem_tensor(2, fx.Uint32)
                                            for parity in fx.range_constexpr(2):
                                                off = 8 * rep + parity
                                                pair[parity] = _pack_fp8(
                                                    vals[off].to(fx.Float32) * inv,
                                                    vals[off + 2].to(fx.Float32) * inv,
                                                    vals[off + 4].to(fx.Float32) * inv,
                                                    vals[off + 6].to(fx.Float32) * inv,
                                                )
                                            packed = fx.make_rmem_tensor(
                                                8, fx.Float8E4M3FN
                                            )
                                            packed.store(
                                                pair.load().bitcast(fx.Float8E4M3FN)
                                            )
                                            dst = (
                                                g // 8 * 8 + g % 2 * 4 + g % 8 // 2
                                                if PERMUTE & 1
                                                else g
                                            )
                                            if fx.const_expr(ROUTE_SLAB):
                                                route_line, route_position = _slab_pos(
                                                    at,
                                                    dst,
                                                    fx.get_scalar(encoded.shape[0]),
                                                    N,
                                                    8,
                                                    ROUTE_SLAB,
                                                )
                                                fx.copy(
                                                    write,
                                                    packed,
                                                    fx.slice(
                                                        codes,
                                                        (
                                                            0,
                                                            None,
                                                            route_line,
                                                            route_position,
                                                        ),
                                                    ),
                                                )
                                            else:
                                                fx.copy(
                                                    write,
                                                    packed,
                                                    fx.slice(codes, (0, None, at, dst)),
                                                )
                else:
                    for batch in fx.range_constexpr((BM + NT - 1) // NT):
                        row = tid + NT * batch
                        if row < rows:
                            route = order[first + row]
                            token_id = token(route)
                            offset = token_id * (N // BN) + column_base // BN
                            ticket_down = fx.atomic_add(
                                fx.get_iter(arrivals) + offset,
                                1,
                                ordering=fx.AtomicOrdering.AcqRel,
                                syncscope=fx.rocdl.SyncScope.Agent,
                            )
                            if fx.const_expr(COMPACT):
                                if ticket_down == TOP - 1:
                                    final_index = fx.atomic_add(
                                        fx.get_iter(finished) + BM,
                                        1,
                                        syncscope=fx.rocdl.SyncScope.Workgroup,
                                    )
                                    finished[final_index] = token_id
                            else:
                                finished[row] = (ticket_down == TOP - 1).select(
                                    token_id, fx.Int32(-1)
                                )
                    publish_global()
                    RESULT_VEC = 1 << (MODE - 1) % 4
                    GROUP = BN // RESULT_VEC
                    ROWS = NT // GROUP
                    block = tid // GROUP
                    col = column_base // RESULT_VEC + tid % GROUP
                    atom = fx.make_copy_atom(
                        fx.UniversalCopy(16 * RESULT_VEC), fx.BFloat16
                    )
                    partials = fx.flat_divide(out, (1, RESULT_VEC))
                    final = fx.flat_divide(encoded, (1, RESULT_VEC))
                    count = finished[BM] if COMPACT else rows
                    input_column = col % (STRIPE // RESULT_VEC) if STRIPE else col
                    bias = (
                        column_base // STRIPE * fx.get_scalar(route_ids.shape)
                        if STRIPE
                        else 0
                    )
                    for start in range(0, count, ROWS):
                        rel = start + block
                        if rel < count:
                            chosen = finished[rel]
                            if True if COMPACT else chosen >= 0:
                                values = fx.make_rmem_tensor(
                                    TOP * RESULT_VEC, fx.BFloat16
                                )
                                result_subview = fx.flat_divide(values, (RESULT_VEC,))
                                for j in fx.range_constexpr(TOP):
                                    fx.copy(
                                        atom,
                                        fx.slice(
                                            partials,
                                            (
                                                0,
                                                None,
                                                bias + chosen * TOP + j,
                                                input_column,
                                            ),
                                        ),
                                        fx.slice(result_subview, (None, j)),
                                    )
                                reduced = fx.make_rmem_tensor(RESULT_VEC, fx.Float32)
                                reduced.fill(0)
                                for j in fx.range_constexpr(TOP):
                                    for q in fx.range_constexpr(RESULT_VEC):
                                        value = values[j * RESULT_VEC + q].to(
                                            fx.Float32
                                        )
                                        reduced[q] = reduced[q] + value
                                result = fx.make_rmem_tensor(RESULT_VEC, fx.BFloat16)
                                for q in fx.range_constexpr(RESULT_VEC):
                                    result[q] = reduced[q].to(fx.BFloat16)
                                fx.copy(
                                    atom,
                                    result,
                                    fx.slice(final, (0, None, chosen, col)),
                                )

            finalize(finished, dynamic)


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
    ROW_GROUPS = BM // GM
    GROUPS = fx.ceildiv(EXTENT, 1)
    POINTS = 1 * (NC // BN)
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
        total,
        out,
        scale_a,
        order,
        N,
        K,
        TOP,
        ACT,
        (LAYOUT, False, False),
    ).launch(
        grid=(POINTS, GROUPS, 1) if GRID else (GROUPS * POINTS, 1, 1),
        block=(32 * ROW_GROUPS * (BN // GN), 1, 1),
        stream=stream,
    )


@flyc.jit
def _launch_commit_impl(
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
    arrivals,
    encoded,
    dynamic,
    route_ids,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    stream: fx.Stream,
):
    TILE, _, _ = LAYOUT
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
        STRIPE,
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
        _,
        _,
        _,
        _,
        _,
        MODE,
        _,
        _,
        _,
    ) = TILE
    EXTENT = fx.get_scalar(tiles.shape[0])
    ROW_GROUPS = BM // GM
    GROUPS = fx.ceildiv(EXTENT, 1)
    POINTS = 1 * (N // BN)
    SWEEP = MODE > 8 and ACT == DOWN
    ROLL = max(1, STRIPE // BN)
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
        arrivals,
        encoded,
        dynamic,
        route_ids,
        N,
        K,
        TOP,
        ACT,
        LAYOUT,
    ).launch(
        grid=(EXTENT * ROLL, N // BN // ROLL, 1)
        if SWEEP
        else (POINTS, GROUPS, 1)
        if GRID
        else (GROUPS * POINTS, 1, 1),
        block=(32 * ROW_GROUPS * (BN // GN), 1, 1),
        stream=stream,
    )


# Measured layouts for each full call. Use the same label for both projections.

_FIRST, _LAST = 1, 8192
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
    encoding: int = 0
    rescale: int = 0


class _Panel(NamedTuple):
    """Workgroup tile, wave tile and placement of each operand."""

    bm: int
    bn: int
    bk: int
    gm: int
    gn: int
    masked: bool = False
    tie: int = 0
    lane_scale: bool = False
    sorted_rows: bool = False
    stripe: int = 0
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
    skip: int = 0
    trim: int = 0
    transfer: int = 0
    fetch: int = 0
    whole: bool = False
    cache_scales: bool = False
    ahead: int = 0
    metadata: bool = False
    stagger: int = 0
    store_policy: int = 0
    wave_map: int = 0
    bank: bool = False
    issue: int = 0
    min_waves: int = 0
    paired_scales: bool = False
    encoding: int = 0
    vector: int = 0
    rescale: int = 0
    visit: int = 0
    slab: int = 0
    fold: int = 0
    scalar_offset: int = 0
    short_k: int = 0
    complete: int = 0
    distribution: int = 0
    fixed_loop: int = 0
    read_order: int = 0


class _Split(NamedTuple):
    """Share K64 chunks among waves and combine the partial sums locally."""

    bm: int
    mode: int
    split: int
    wide: bool = False
    tie: bool = False
    share: bool = False
    buffer: bool = False
    pack: bool = False
    adaptive: bool = False
    fixed_stride: bool = False
    local_fence: bool = False
    load: int = 0
    unrolling: int = 0
    encoding: int = 0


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
            1, 16, buffer=True, channels=2, weight_policy=3, grid_2d=True, local_fence=True,
            encoding=1, rescale=3
        )),
        (None, None, None, None),
    ),
    "Qwen4-m2": (
        ("quant_dot", _Native(1, 32, buffer=True, channels=2, weight_policy=3, grid_2d=True)),
        ("quant_sum", _Native(
            1, 16, buffer=True, channels=2, weight_policy=3, grid_2d=True, local_fence=True,
            encoding=1, rescale=3
        )),
        (None, None, None, None),
    ),
    "Qwen4-m4": (
        ("quant_dot", _Native(1, 32, buffer=True, channels=2, weight_policy=3, grid_2d=True)),
        ("quant_sum", _Native(2, 16, buffer=True, channels=2, weight_policy=3, rescale=4)),
        (None, None, None, None),
    ),
    "Qwen4-m8": (
        ("quant_dot", _Native(
            2, 32, buffer=True, strip=8, weight_policy=5, encoding=1, rescale=1
        )),
        ("quant_sum", _Native(2, 16, buffer=True, channels=2, weight_policy=3, rescale=2)),
        (None, None, None, None),
    ),
    "Qwen4-m16": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=11,
            store_policy=3, encoding=1, visit=21
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, weight_policy=5,
            short_store=True, fetch=2, store_policy=3, vector=2, rescale=2
        )),
        ((96, True, False), (64, True, False), (2, 32, True, 7), (512, True, True, 16384, 9)),
    ),
    "Qwen4-m32": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=3, encoding=2
        )),
        ("panel", _Panel(
            16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=7, rescale=3
        )),
        ((256, True, False), (64, True, False), (2, 32, True, 4), (512, True, True, 16384, 10)),
    ),
    "Qwen4-m64": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=7, encoding=1, visit=1
        )),
        ("panel", _Panel(
            16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, weight_policy=5,
            gather=True, short_store=True, stagger=9, store_policy=7, rescale=3
        )),
        (None, (64, True, False, 7, 1), (4, 32, True, 4), (512, False, True, 16384, 15)),
    ),
    "Qwen4-m128": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, input_policy=2,
            weight_policy=5, reciprocal=True, rne=True, fixed_stride=True, short_store=True,
            stagger=12, store_policy=7, encoding=2, visit=9, scalar_offset=7
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            gather=True, short_store=True, store_policy=3, rescale=2, scalar_offset=12
        )),
        ((256, False, False), (32, False, False, 4, 8, False), (2, 128, True, 19), (512, True, True, 16384, 10)),
    ),
    "Qwen4-m256": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, input_policy=2,
            weight_policy=5, reciprocal=True, rne=True, fixed_stride=True, short_store=True,
            stagger=15, store_policy=7, encoding=2, visit=9, scalar_offset=7
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, lane_scale=True, input_policy=6,
            weight_policy=5, fixed_stride=True, grid_2d=True, gather=True, short_store=True,
            skip=1, trim=3, store_policy=7, encoding=1, rescale=2, scalar_offset=7
        )),
        ((128, False, False), (64, True, False, 6, 4), (2, 64, True, 26), (512, True, True, 16384, 14)),
    ),
    "Qwen4-m512": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, input_policy=2,
            weight_policy=5, reciprocal=True, rne=True, fixed_stride=True, short_store=True,
            stagger=15, store_policy=3, scalar_offset=7
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, lane_scale=True, input_policy=6,
            weight_policy=5, fixed_stride=True, grid_2d=True, gather=True, short_store=True,
            skip=1, trim=3, store_policy=7, encoding=1, rescale=2, scalar_offset=7
        )),
        ((96, True, False), (64, False, False, 4, 8), (2, 32, True, 24), (512, True, True, 16384, 9)),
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
            96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=198
        )),
        ("panel", _Panel(
            96, 128, 128, 32, 32, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=8, read_order=201
        )),
        ((256, False, False), None, None, (512, True, True)),
    ),
    "Qwen4-m4096": (
        ("panel", _Panel(
            192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=197
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=12, read_order=197
        )),
        ((256, False, False), None, None, (512, False, True, 81920)),
    ),
    "Qwen4-m8192": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=197
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=12, read_order=197
        )),
        (None, None, None, (1024, False, True, 81920)),
    ),
    # Qwen3
    "Qwen3-m1": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, weight_policy=1, encoding=1,
            rescale=1
        )),
        ("quant_sum", _Native(1, 16, buffer=True, weight_policy=3)),
        (None, None, None, None),
    ),
    "Qwen3-m2": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, weight_policy=1
        )),
        ("quant_sum", _Native(1, 16, buffer=True, weight_policy=3, encoding=1)),
        (None, None, None, None),
    ),
    "Qwen3-m4": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, weight_policy=1, encoding=1
        )),
        ("quant_sum", _Native(1, 16, buffer=True, weight_policy=3, encoding=1)),
        (None, None, None, None),
    ),
    "Qwen3-m8": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=7, encoding=2
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, lane_scale=True, sorted_rows=True,
            input_policy=6, weight_policy=5, fixed_stride=True, grid_2d=True, gather=True,
            short_store=True, skip=1, trim=3, store_policy=7, encoding=1, rescale=2
        )),
        ((96, True, False), (96, False, False), (2, 32, True, 4), (512, True, True, 16384, 15)),
    ),
    "Qwen3-m16": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=3, encoding=2
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, lane_scale=True, sorted_rows=True,
            input_policy=6, weight_policy=5, fixed_stride=True, grid_2d=True, gather=True,
            short_store=True, skip=1, trim=3, store_policy=7, encoding=1, rescale=2
        )),
        ((256, True, False), (96, False, False), (2, 32, True, 4), (512, True, True, 16384, 12)),
    ),
    "Qwen3-m32": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=11,
            store_policy=3, encoding=1, visit=21
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=3, rescale=2
        )),
        ((96, True, False), (96, False, False), (2, 32, True, 4), (512, True, True, 16384, 15)),
    ),
    "Qwen3-m64": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=3, encoding=2, visit=9
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=3, rescale=2
        )),
        ((96, True, False), (96, False, False, 7, 1), (4, 32, True, 7), (512, True, True, 16384, 5)),
    ),
    "Qwen3-m128": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, weight_policy=5, reciprocal=True, rne=True,
            fixed_stride=True, grid_2d=True, gather=True, skip=1, trim=1, stagger=12,
            store_policy=7
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, input_policy=6,
            weight_policy=5, gather=True, short_store=True, store_policy=3, rescale=2
        )),
        ((96, True, False), (96, False, False, 3, 4), (2, 128, True, 19), (512, True, True, 16384, 15)),
    ),
    "Qwen3-m256": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, input_policy=6,
            weight_policy=5, reciprocal=True, rne=True, fixed_stride=True, short_store=True,
            stagger=12, store_policy=7, encoding=1, visit=1, scalar_offset=7
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, lane_scale=True, input_policy=6,
            weight_policy=5, fixed_stride=True, grid_2d=True, gather=True, short_store=True,
            skip=1, trim=3, stagger=2, store_policy=7, encoding=1, rescale=2, scalar_offset=12
        )),
        ((96, True, False), (96, False, False, 3, 4), (2, 32, True, 4), (512, True, True, 16384, 15)),
    ),
    "Qwen3-m512": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, stagger=12,
            store_policy=3, encoding=2
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, input_policy=5,
            weight_policy=5, short_store=True, fetch=2, store_policy=7, vector=2, rescale=2
        )),
        ((256, True, False), (96, False, False, 3, 2), (2, 32, True, 4), (512, True, True, 16384, 12)),
    ),
    "Qwen3-m1024": (
        ("panel", _Panel(
            96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=198
        )),
        ("panel", _Panel(
            96, 128, 128, 32, 32, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=8, read_order=198
        )),
        ((256, False, False), None, None, (512, False, True)),
    ),
    "Qwen3-m2048": (
        ("panel", _Panel(
            192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=198
        )),
        ("panel", _Panel(
            128, 128, 128, 64, 32, masked=True, lane_scale=True, stripe=128, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=12, read_order=198
        )),
        ((128, True, False), None, None, (512, True, True)),
    ),
    "Qwen3-m4096": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=198
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=12, read_order=197
        )),
        ((256, True, False), None, None, (1024, False, True, 81920)),
    ),
    "Qwen3-m8192": (
        ("panel", _Panel(
            192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=197
        )),
        ("panel", _Panel(
            128, 128, 128, 64, 32, masked=True, tie=8, lane_scale=True, stripe=256,
            fixed_stride=True, short_store=True, fetch=2, issue=18, encoding=2, complete=11
        )),
        ((256, False, False), None, None, (512, False, True, 81920)),
    ),
    # Qwen3.8
    "Qwen3.8-m1": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, adjacent=True, weight_policy=3, encoding=1,
            rescale=1
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, compact=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Qwen3.8-m2": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, adjacent=True, weight_policy=3, encoding=1,
            rescale=1
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, compact=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Qwen3.8-m4": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, adjacent=True, weight_policy=3, encoding=1,
            rescale=1
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, compact=True, channels=2, adjacent=True, weight_policy=3,
            rescale=4
        )),
        (None, None, None, None),
    ),
    "Qwen3.8-m8": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, adjacent=True, weight_policy=3, encoding=1,
            rescale=1
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, compact=True, channels=2, adjacent=True, weight_policy=3,
            rescale=4
        )),
        (None, None, None, None),
    ),
    "Qwen3.8-m16": (
        ("striped", _Split(
            16, 2, 8, tie=True, share=True, buffer=True, pack=True, fixed_stride=True,
            local_fence=True, load=6, encoding=1
        )),
        ("panel", _Panel(
            32, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=3, encoding=1,
            rescale=1
        )),
        (None, (96, True, False), (8, 64, True, 7), (1024, True, True, 16384, 7)),
    ),
    "Qwen3.8-m32": (
        ("striped", _Split(
            32, 1, 4, wide=True, tie=True, share=True, pack=True, adaptive=True,
            fixed_stride=True, local_fence=True, load=6, unrolling=1, encoding=1
        )),
        ("panel", _Panel(
            32, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, weight_policy=5,
            gather=True, short_store=True, store_policy=3, encoding=1, rescale=3
        )),
        ((320, True, True), (96, True, False), (4, 64, True, 7), (1024, True, True, 16384, 7)),
    ),
    "Qwen3.8-m64": (
        ("striped", _Split(
            32, 1, 4, wide=True, tie=True, share=True, pack=True, adaptive=True,
            fixed_stride=True, local_fence=True, load=6, unrolling=1, encoding=1
        )),
        ("panel", _Panel(
            16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, weight_policy=5,
            gather=True, short_store=True, store_policy=3, short_k=6
        )),
        ((320, True, True), (96, True, False, 6, 1), (4, 32, True, 16), (1024, False, True, 16384, 10)),
    ),
    "Qwen3.8-m128": (
        ("striped", _Split(
            32, 1, 4, wide=True, tie=True, share=True, pack=True, adaptive=True,
            fixed_stride=True, local_fence=True, load=6, unrolling=1, encoding=3
        )),
        ("panel", _Panel(
            32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, windows=2,
            weight_policy=5, fixed_stride=True, short_store=True, fetch=2, store_policy=3,
            issue=6, rescale=2, slab=12
        )),
        ((320, True, True), (96, False, False), (2, 32, True, 15), (1024, False, True, 16384, 10)),
    ),
    "Qwen3.8-m256": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, short_store=True,
            transfer=1, fetch=2, store_policy=7, bank=True, encoding=2, rescale=1, visit=14
        )),
        ("panel", _Panel(
            32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, windows=2,
            input_policy=2, weight_policy=5, fixed_stride=True, short_store=True, fetch=2,
            store_policy=7, issue=6, rescale=2, slab=12
        )),
        ((320, True, False), (96, False, False), (2, 32, True, 15), (512, True, True, 16384, 8)),
    ),
    "Qwen3.8-m512": (
        ("panel", _Panel(
            96, 64, 128, 32, 16, masked=True, lane_scale=True, input_policy=6,
            weight_policy=5, scale_policy=5, unroll=2, reciprocal=True, rne=True,
            grid_2d=True, shift=True, trim=1, fetch=1, cache_scales=True, ahead=3,
            stagger=14, store_policy=7
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, input_policy=2, weight_policy=5,
            scale_policy=5, fetch=2, stagger=14, store_policy=7, encoding=2
        )),
        ((320, True, False), (96, False, False, 7, 8), (2, 32, True, 26), (512, True, True, 16384, 8)),
    ),
    "Qwen3.8-m1024": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, short_store=True,
            transfer=1, fetch=2, store_policy=3, bank=True, encoding=2, rescale=1, visit=14
        )),
        ("panel", _Panel(
            32, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, windows=2,
            input_policy=2, weight_policy=5, scale_policy=5, fixed_stride=True,
            short_store=True, transfer=7, fetch=2, store_policy=7, bank=True, encoding=3,
            slab=11
        )),
        ((320, True, False), (96, True, False), (4, 32, True, 16), (1024, False, True, 81920)),
    ),
    "Qwen3.8-m2048": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, tie=8, lane_scale=True, weight_policy=5, scale_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, transfer=1,
            fetch=2, bank=True, encoding=2, rescale=1, visit=14
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, windows=4,
            weight_policy=5, fixed_stride=True, short_store=True, fetch=2, store_policy=7,
            issue=4, encoding=1, rescale=4, slab=12
        )),
        ((320, True, False), (96, False, False), (4, 32, True, 26), (1024, False, True, 81920)),
    ),
    "Qwen3.8-m4096": (
        ("panel", _Panel(
            96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=194
        )),
        ("panel", _Panel(
            96, 128, 128, 48, 32, masked=True, tie=8, lane_scale=True, windows=5,
            weight_policy=5, scale_policy=5, fixed_stride=True, short_store=True, transfer=4,
            fetch=2, bank=True, encoding=1
        )),
        ((320, True, False), None, (4, 32, True), (1024, False, True, 81920)),
    ),
    "Qwen3.8-m8192": (
        ("panel", _Panel(
            192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=197
        )),
        ("panel", _Panel(
            64, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, stripe=256,
            weight_policy=5, fixed_stride=True, short_store=True, fetch=2, store_policy=2,
            bank=True, encoding=5, complete=11
        )),
        ((320, True, False), None, None, (512, False, True, 81920)),
    ),
    # Inkling
    "Inkling-m1": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3,
            encoding=1
        )),
        ("quant_sum", _Native(2, 16, buffer=True, weight_policy=3, rescale=2)),
        (None, None, None, None),
    ),
    "Inkling-m2": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3,
            encoding=1, rescale=2
        )),
        ("quant_sum", _Native(
            2, 16, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3,
            encoding=1, rescale=3
        )),
        (None, None, None, None),
    ),
    "Inkling-m4": (
        ("quant_dot", _Native(
            1, 32, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=5,
            encoding=1, rescale=2
        )),
        ("quant_sum", _Native(
            2, 16, buffer=True, channels=2, packed_peak=True, adjacent=True, weight_policy=3,
            encoding=1
        )),
        (None, None, None, None),
    ),
    "Inkling-m8": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, tie=8, lane_scale=True, weight_policy=5, reciprocal=True,
            rne=True, fixed_stride=True, short_store=True, fetch=2, issue=1, encoding=2,
            rescale=3
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=3
        )),
        ((288, False, False), (160, False, False), (2, 32, False), (512, False, True)),
    ),
    "Inkling-m16": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, input_policy=2,
            weight_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            shift=True, short_store=True, trim=1, store_policy=3, encoding=1, rescale=2
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=3, rescale=2
        )),
        ((288, False, False), (160, False, False), (2, 32, False), (512, True, True)),
    ),
    "Inkling-m32": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, input_policy=2,
            weight_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            shift=True, short_store=True, trim=1, store_policy=3, encoding=1, rescale=2
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=3, rescale=2
        )),
        ((288, False, False), (160, False, False), (2, 32, True, 4), (512, True, True, 16384, 12)),
    ),
    "Inkling-m64": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, input_policy=2,
            weight_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            shift=True, short_store=True, trim=1, stagger=16, store_policy=3, encoding=1,
            rescale=2
        )),
        ("panel", _Panel(
            48, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=3, short_k=1
        )),
        ((288, False, False), (160, False, False, 7, 0), (8, 64, True, 25), (512, True, True, 16384, 12)),
    ),
    "Inkling-m128": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, grid_2d=True, shift=True,
            short_store=True, stagger=12, store_policy=7, encoding=1, rescale=2
        )),
        ("panel", _Panel(
            48, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=7, short_k=1
        )),
        ((288, False, False), (160, False, False, 6, 7), (8, 64, True, 25), (512, True, True, 16384, 12)),
    ),
    "Inkling-m256": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            scale_policy=5, unroll=2, reciprocal=True, rne=True, fixed_stride=True,
            grid_2d=True, gather=True, shift=True, short_store=True, cache_scales=True,
            ahead=3, store_policy=3, paired_scales=True, rescale=3, scalar_offset=1
        )),
        ("panel", _Panel(
            32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            input_policy=2, weight_policy=5, gather=True, short_store=True, metadata=True,
            store_policy=7, fold=3
        )),
        ((288, False, False), (160, False, False, 7, 8), (2, 32, True, 4), (512, True, True, 16384, 11)),
    ),
    "Inkling-m512": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            shift=True, short_store=True, trim=1, store_policy=7, encoding=2, rescale=2,
            visit=13, scalar_offset=10
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            input_policy=2, weight_policy=5, gather=True, metadata=True, stagger=2,
            store_policy=7, wave_map=2, encoding=1, fold=2, scalar_offset=10
        )),
        ((288, True, False), (160, False, False, 3, 8), (2, 32, True, 26), (512, True, True)),
    ),
    "Inkling-m1024": (
        ("panel", _Panel(
            96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=201
        )),
        ("panel", _Panel(
            96, 128, 128, 32, 32, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=8, read_order=201
        )),
        ((288, False, False), None, None, (512, False, True)),
    ),
    "Inkling-m2048": (
        ("panel", _Panel(
            192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=197
        )),
        ("panel", _Panel(
            192, 128, 128, 64, 32, masked=True, lane_scale=True, stripe=128, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=12, read_order=197
        )),
        ((288, True, False), None, None, (512, True, True)),
    ),
    "Inkling-m4096": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=197
        )),
        ("panel", _Panel(
            128, 128, 128, 64, 32, masked=True, lane_scale=True, stripe=128, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=12, read_order=198
        )),
        ((288, False, False), None, None, (512, False, True, 81920)),
    ),
    "Inkling-m8192": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=197
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, tie=8, lane_scale=True, stripe=256,
            weight_policy=5, scale_policy=5, fixed_stride=True, short_store=True, transfer=3,
            fetch=2, bank=True, encoding=5, complete=11
        )),
        ((288, True, False), None, None, (1024, False, True, 81920)),
    ),
    # Gemma4
    "Gemma4-m1": (
        ("quant_dot", _Native(
            2, 32, buffer=True, packed_peak=True, weight_policy=3, rescale=4
        )),
        ("quant_sum", _Native(1, 16, buffer=True, weight_policy=3, encoding=2, rescale=2)),
        (None, None, None, None),
    ),
    "Gemma4-m2": (
        ("quant_dot", _Native(
            2, 32, buffer=True, packed_peak=True, weight_policy=3, rescale=4
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, channels=2, adjacent=True, weight_policy=3
        )),
        (None, None, None, None),
    ),
    "Gemma4-m4": (
        ("quant_dot", _Native(
            2, 32, buffer=True, strip=8, packed_peak=True, weight_policy=3, rescale=3
        )),
        ("quant_sum", _Native(
            1, 16, buffer=True, channels=2, adjacent=True, weight_policy=3, encoding=3,
            rescale=1
        )),
        (None, None, None, None),
    ),
    "Gemma4-m8": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, tie=4, input_policy=2, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, grid_2d=True, gather=True,
            store_policy=7, encoding=1, rescale=3
        )),
        ("panel", _Panel(
            16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=7, rescale=3
        )),
        ((352, True, False), (96, True, False), (8, 64, True, 7), (512, True, True, 16384, 8)),
    ),
    "Gemma4-m16": (
        ("panel", _Panel(
            64, 64, 128, 16, 16, masked=True, tie=4, input_policy=2, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, grid_2d=True, gather=True,
            store_policy=7, encoding=1, rescale=3
        )),
        ("panel", _Panel(
            16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            weight_policy=5, gather=True, short_store=True, store_policy=7, rescale=3
        )),
        ((352, True, False), (96, True, False), (8, 64, True, 7), (512, True, True, 16384, 8)),
    ),
    "Gemma4-m32": (
        ("panel", _Panel(
            32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, transfer=4,
            fetch=2, store_policy=7, bank=True, encoding=2, rescale=5
        )),
        ("panel", _Panel(
            16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, weight_policy=5,
            gather=True, short_store=True, store_policy=7, rescale=3
        )),
        ((352, True, False), (96, True, False), (4, 128, True, 20), (512, True, True, 16384, 13)),
    ),
    "Gemma4-m64": (
        ("panel", _Panel(
            32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, transfer=4,
            fetch=2, store_policy=7, bank=True, encoding=2, rescale=5
        )),
        ("panel", _Panel(
            16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, weight_policy=5,
            gather=True, short_store=True, store_policy=7, rescale=3
        )),
        ((352, True, False), (96, True, False, 3, 3), (4, 128, True, 20), (512, True, True, 16384, 13)),
    ),
    "Gemma4-m128": (
        ("panel", _Panel(
            32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, transfer=4,
            fetch=2, store_policy=7, bank=True, encoding=2, rescale=5
        )),
        ("panel", _Panel(
            16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, input_policy=2,
            weight_policy=5, gather=True, short_store=True, store_policy=3, rescale=3
        )),
        ((352, True, False), (96, True, False, 3, 4), (4, 32, True, 16), (512, True, True, 16384, 8)),
    ),
    "Gemma4-m256": (
        ("panel", _Panel(
            32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, short_store=True, transfer=4,
            fetch=2, store_policy=7, bank=True, encoding=2, rescale=5
        )),
        ("panel", _Panel(
            32, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, windows=2,
            input_policy=6, weight_policy=5, gather=True, short_store=True, metadata=True,
            store_policy=7, encoding=2, visit=25, fold=1
        )),
        ((352, True, False), (96, False, False, 7, 8), (2, 64, True, 23), (512, True, True)),
    ),
    "Gemma4-m512": (
        ("panel", _Panel(
            48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, weight_policy=5,
            reciprocal=True, rne=True, fixed_stride=True, gather=True, short_store=True,
            stagger=6, store_policy=7, encoding=1, rescale=3
        )),
        ("panel", _Panel(
            48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, sorted_rows=True,
            windows=2, weight_policy=5, scale_policy=5, fixed_stride=True, grid_2d=True,
            metadata=True, store_policy=7, min_waves=14, encoding=2, fold=3
        )),
        ((352, True, False), (96, False, False, 3, 2), (2, 32, True, 4), (512, True, True, 16384, 9)),
    ),
    "Gemma4-m1024": (
        ("panel", _Panel(
            96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=201
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=8, read_order=197
        )),
        ((352, True, False), None, None, (512, True, True)),
    ),
    "Gemma4-m2048": (
        ("panel", _Panel(
            144, 64, 128, 48, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, fetch=2, encoding=6, complete=5,
            distribution=5, read_order=194
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=12, read_order=198
        )),
        ((352, False, False), None, None, (512, True, True)),
    ),
    "Gemma4-m4096": (
        ("panel", _Panel(
            128, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=2, fetch=2, encoding=6,
            complete=5, read_order=198
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128, weight_policy=5,
            scale_policy=5, fixed_stride=True, gather=True, short_store=True, trim=2,
            fetch=2, encoding=6, complete=12, read_order=197
        )),
        ((160, False, False), None, None, (512, False, True, 81920)),
    ),
    "Gemma4-m8192": (
        ("panel", _Panel(
            128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
            scale_policy=5, reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
            gather=True, shift=True, short_store=True, trim=3, fetch=2, encoding=6,
            complete=5, fixed_loop=6, read_order=197
        )),
        ("panel", _Panel(
            128, 128, 64, 64, 32, masked=True, tie=8, stripe=256, unroll=2, double=True,
            gather=True, fetch=2, whole=True, store_policy=6, encoding=6, complete=11
        )),
        ((352, False, False), None, None, (512, False, True, 81920)),
    ),
}
# fmt: on


def _generic(t, h, e, i, top):
    tile = ("striped", _Split(16, 1, 1))
    return tile, tile, (None, None, (min(8, (h & -h) // 32), 0, False), None)


def _bucket(tokens, first, last):
    """Nearest measured size in log2 space. Clamp at either end."""
    if tokens <= first:
        return first
    if tokens >= last:
        return last
    # TODO 1. Find the power of two below or equal to this token count.
    lower = None
    if lower is None:
        raise NotImplementedError("Fill in lower.")
    return 2 * lower if tokens * tokens >= 2 * lower * lower else lower


def select_config(tokens, hidden, experts, intermediate, top_k):
    """Return a measured preset name using only host-side tensor sizes."""
    _check_shape(tokens, hidden, experts, intermediate, top_k)
    model = _MODELS.get((hidden, experts, intermediate, top_k))
    if model is None:
        return "generic"
    size = _bucket(tokens, _FIRST, _LAST)
    return f"{model}-m{size}"


def _preset(shape, config=None):
    tokens, h, e, i, top = shape
    name = select_config(*shape) if config is None else config
    if name == "generic":
        return _generic(tokens, h, e, i, top)
    model = _MODELS.get((h, e, i, top))
    if (
        not isinstance(name, str)
        or name not in _PRESETS
        or not name.startswith(f"{model}-m")
    ):
        raise ValueError("Use a measured preset for this expert geometry")
    return _PRESETS[name]


class Projection(NamedTuple):
    """The kernel family and its immutable launch settings."""

    method: str
    layout: tuple


class Schedule(NamedTuple):
    """Inspect a preset without loading checkpoints, compiling or launching kernels."""

    name: str
    gate_up: Projection
    down: Projection
    token_encoding: tuple | None
    route_encoding: tuple | None
    reduction: tuple | None
    worklist: tuple | None


def select_schedule(tokens, hidden, experts, intermediate, top_k, *, config=None):
    """Return the settings stored under a shape or a pinned preset name.

    A conversion can be fused into a projection. Worklist limits are
    checked against the actual token count each time the layer runs.
    """
    shape = tokens, hidden, experts, intermediate, top_k
    automatic = select_config(*shape)
    name = automatic if config is None else config
    gate, down, finish = _preset(shape, config=name)
    return Schedule(name, Projection(*gate), Projection(*down), *finish)


def _workspace_spec(shape, config=None):
    """Return (name, shape, dtype) for reusable device scratch."""
    t, h, e, i, top = shape
    r = t * top
    (gate, g), (down, d), post = _preset(shape, config)
    windows = d.windows if down == "panel" else 1
    spec = [("mid", (r, i), torch.bfloat16)]
    if gate != "quant_dot":
        spec.extend([("x8", (t, h), torch.float8_e4m3fn), ("sx", (t,), torch.float32)])
    if down != "quant_sum":
        spec.extend(
            [
                ("mid8", (r, i), torch.float8_e4m3fn),
                (
                    "sm",
                    (2 * r if down == "panel" and d.metadata and not d.fold else r,),
                    torch.float32,
                ),
            ]
        )
    if down not in ("quant_sum", "dot_sum"):
        spec.append(("parts", (r, h // windows), torch.bfloat16))
    if gate != "quant_dot" and g[0] != 1:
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
    if gate == "panel" and g.complete:
        spec.append(("gate_done", (tile_capacity(r, e, g.bm),), torch.int32))
    if down == "panel" and d.complete:
        spec.append(("down_done", (t * (h // d.bn),), torch.int32))
    return spec


def _convert(x, codes, scales, k, encoding, stage, stream):
    if encoding is None:
        _launch_quantize_impl(x, codes, scales, k, stream)
    elif len(encoding) == 6:
        _launch_batch_impl(x, codes, scales, k, encoding, stream)
    else:
        slab = stage[1].slab if stage[0] == "panel" else 0
        _launch_encode_impl(x, codes, scales, k, encoding, slab, stream)


def _last_producer(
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
    arrivals,
    encoded,
    dynamic,
    ids,
    n,
    k,
    top,
    act,
    layout,
    consumer,
    stream,
):
    # Preserve the consumer's K16 order when the last gate producer
    # writes FP8 values directly into the next projection's workspace.
    wide = getattr(consumer, "pairs", 0) & 1 or (
        getattr(consumer, "local_a", False) and not getattr(consumer, "small", False)
    )
    metadata = getattr(consumer, "metadata", False)
    packing = int(bool(wide)) + 2 * getattr(consumer, "slab", 0)
    _launch_commit_impl(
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
        arrivals,
        encoded,
        dynamic,
        ids,
        n,
        k,
        top,
        act,
        (tuple(layout), packing, metadata),
        stream,
    )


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
    direct,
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
        # The compiler hint is specific to the measured workgroup.
        if layout.min_waves:
            with CompilationContext.compile_hints({"waves_per_eu": layout.min_waves}):
                _launch_panel_impl(*operands, stream)
        else:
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
    config=None,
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
    gate, down, (before, between, reduction, setup) = _preset(shape, config)
    if t == 0:
        return out
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream())
        storage = scratch(_workspace_spec(shape, config), x.device, workspace, buffers)
        for name, tensor in buffers.items():
            if tensor.data_ptr() % 16:
                raise ValueError(f"{name} must be 16-byte aligned")
        mid = storage["mid"]
        commit_gate = gate[0] == "panel" and bool(gate[1].complete)
        commit_down = down[0] == "panel" and bool(down[1].complete)
        merged = False
        direct = gate[0] == "quant_dot" or gate[1][0] == 1
        if direct:
            # The route number is already the row of both intermediate buffers.
            order = gt = dt = total = ids
        else:
            if (
                commit_gate
                or commit_down
                or setup
                and t * top <= (setup[3] if len(setup) > 3 else 16384)
            ):
                nt, retain, merged = setup[:3]
                inverse = down[0] == "panel" and down[1].sorted_rows
                gt = storage["gate"]
                dt = storage.get("down", gt)
                style = (16 * int(before[2]) + 8 * int(before[1])) if before else 8
                if before and len(before) == 6:
                    # A pinned preset can cross the fused worklist's route limit.
                    _, _, wide, rows, width, packed = before
                    shuffle = width == 16 and (rows != 1 or packed)
                    style = 16 * int(wide) + 8 * int(shuffle)
                if len(setup) == 5:
                    style += 32 * setup[4]
                if commit_gate or commit_down:
                    slots = storage["parts"]
                    if commit_down and getattr(down[1], "stripe", 0):
                        slots = slots.view(-1, down[1].stripe)
                    _launch_armed_impl(
                        x,
                        storage["x8"],
                        storage["sx"],
                        ids,
                        storage["order"],
                        gt,
                        dt,
                        storage["total"],
                        storage.get("ordinals", ids),
                        storage.get("gate_done", storage["total"]),
                        storage.get("down_done", storage["total"]),
                        slots,
                        out,
                        commit_gate,
                        h // down[1].bn if commit_down else 0,
                        top,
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

        if gate[0] == "quant_dot":
            _launch_native_impl(
                x,
                w1,
                s1,
                g1,
                ids,
                weights,
                mid,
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
            if not merged:
                _convert(x, a, sa, h, before, gate, stream)
            if commit_gate:
                _last_producer(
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
                    storage["gate_done"],
                    storage["mid8"],
                    storage["sm"],
                    ids,
                    i,
                    h,
                    top,
                    act,
                    gate[1],
                    down[1],
                    stream,
                )
            else:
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
                    direct,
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
            if not commit_gate:
                if down[0] == "panel" and down[1].metadata:
                    _launch_metadata_impl(
                        mid,
                        b,
                        sb,
                        order,
                        weights,
                        total,
                        ids,
                        g2,
                        i,
                        between,
                        down[1].fold,
                        stream,
                    )
                else:
                    _convert(mid, b, sb, i, between, down, stream)
            if commit_down:
                _last_producer(
                    b,
                    sb,
                    w2,
                    s2,
                    g2,
                    order,
                    dt,
                    total,
                    weights,
                    slots,
                    storage["down_done"],
                    out,
                    sb,
                    ids,
                    h,
                    i,
                    top,
                    DOWN,
                    down[1],
                    down[1],
                    stream,
                )
            else:
                parts = storage["parts"]
                if len(reduction) == 3:
                    reduction = (*reduction, 0)
                width, threads, _, _ = reduction
                windows = down[1].windows if down[0] == "panel" else 1
                sorted_rows = down[0] == "panel" and down[1].sorted_rows
                stripe = down[1].stripe if down[0] == "panel" else 0
                if stripe:
                    parts = parts.view(-1, stripe)
                locations = storage["ordinals"] if sorted_rows else ids
                reduction = (*reduction, sorted_rows, stripe, False)
                # Reduce a contiguous set of channels before reusing the
                # same route scratch for the next set.
                span = h // windows
                for start in range(0, h, span):
                    stop = start + span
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
                        direct,
                        stream,
                    )
                    if threads:
                        _launch_finish_impl(
                            parts,
                            locations,
                            total,
                            out[:, start:stop],
                            e,
                            span,
                            top,
                            reduction,
                            stream,
                        )
                    else:
                        _launch_reduce_impl(parts, ids, out, e, h, top, width, stream)
    if supplied:
        torch.autograd.graph.increment_version(out)
    return out


def solve():
    for shape, model in _MODELS.items():
        for power in range(14):
            size = 1 << power
            name = select_config(size, *shape)
            assert name == f"{model}-m{size}" and name in _PRESETS
    assert select_config(23, 2048, 256, 512, 8) == "Qwen4-m32"
    assert select_config(22, 2048, 256, 512, 8) == "Qwen4-m16"
    assert select_schedule(23, 2048, 256, 512, 8).name == "Qwen4-m32"
    sample = make_inputs(1, 2048, 256, 512, 8)
    name = select_config(1, 2048, 256, 512, 8)
    auto = moe_nvfp4(*sample)
    pinned = moe_nvfp4(*sample, config=name)
    assert torch.equal(auto, pinned)
    torch.testing.assert_close(auto, reference(*sample), atol=0.008, rtol=0.018)
    args = make_inputs(19, 256, 4, 128, 2)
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
