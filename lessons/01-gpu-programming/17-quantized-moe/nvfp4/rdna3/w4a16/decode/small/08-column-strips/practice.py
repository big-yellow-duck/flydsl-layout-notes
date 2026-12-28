"""NVFP4 MoE · interleave routes inside a strip of output columns."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

WAVE = 32
THREADS = 128
GROUP_K = 16


def unpack(weight, scales, factors):
    """Independently decode both nibbles and round the scaled weight once."""
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    lut = torch.tensor(
        (*levels, *(-v for v in levels)), device=weight.device, dtype=torch.float32
    )
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
    blocks = scales.view(torch.float8_e4m3fn).float() * factors[:, None, None]
    return (lut[codes.long()] * blocks.repeat_interleave(16, dim=-1)).bfloat16()


def reference(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids):
    """Check each selected expert with PyTorch matmuls."""
    w_gate_up = unpack(w1, s1, g1)
    w_down = unpack(w2, s2, g2)
    top_k = topk_ids.shape[1]
    tokens, hidden = x.shape
    experts = w_down.shape[0]
    routes = torch.zeros((tokens, top_k, hidden), device=x.device, dtype=torch.float32)

    for expert in range(experts):
        # Gather the tokens that chose this expert.
        token, slot = torch.where(topk_ids == expert)
        if token.numel() == 0:
            continue

        rows = x[token].float()

        # Project to gate and up, then apply SwiGLU.
        gate_up = torch.mm(rows, w_gate_up[expert].float().T)
        gate, up = gate_up.bfloat16().chunk(2, dim=1)
        activated = torch.nn.functional.silu(gate) * up

        # Project back to hidden width and restore each route to its slot.
        routes[token, slot] = torch.mm(activated.float(), w_down[expert].float().T)

    # Weight each route, then sum the slots for each token.
    valid = (topk_ids >= 0) & (topk_ids < experts)
    coefficients = torch.where(valid, topk_weights, 0.0)
    weighted = (routes * coefficients.unsqueeze(-1)).bfloat16()
    return weighted.float().sum(dim=1).bfloat16()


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
    if not 1 <= top_k <= min(experts, 8) or experts > 256:
        raise ValueError("Use 1 to 256 experts with up to eight selected experts")
    if min(hidden, intermediate) <= 0 or hidden % 16 or intermediate % 16:
        raise ValueError("H and I must be positive multiples of 16")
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
    result = []
    for name, shape, dtype in spec:
        if name in workspace:
            tensor = workspace[name]
            check_buffer(name, tensor, shape, dtype, device, buffers)
        else:
            tensor = torch.empty(shape, dtype=dtype, device=device)
        result.append(tensor)
        buffers[name] = tensor
    return tuple(result)


def _silu(gate):
    # vLLM's pointwise activation rounds SiLU before multiplying by up.
    value = gate / (1.0 + fx.exp2(gate * -1.4426950408889634))
    return value.to(fx.BFloat16).to(fx.Float32)


def _output_coordinates(rows, columns, threads):
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, columns))
    )
    coordinate_tiles = fx.flat_divide(coordinates, (1, threads))
    block_coordinates = fx.slice(
        coordinate_tiles, (0, None, fx.block_idx.y, fx.block_idx.x)
    )
    coordinate = block_coordinates[fx.thread_idx.x]
    return fx.get_scalar(coordinate[0]), fx.get_scalar(coordinate[1])


@flyc.kernel
def _moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, THREADS)
    if channel < H:
        total = fx.Float32(0)
        for slot in fx.range_constexpr(TOP_K):
            route = token * TOP_K + slot
            expert = ids[route]
            if (expert >= 0) & (expert < E):
                total = total + contributions[route, channel].to(fx.Float32)
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _launch_moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_nvfp4(contributions, ids, out, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


def _bank(route, expert, routes, experts):
    bank_row = route if routes < experts else expert
    return bank_row


def _depth_lane(lane, lanes_per_column):
    return lane % lanes_per_column


@flyc.kernel
def _palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
):
    bank = fx.block_idx.x // 2
    plane = fx.block_idx.x % 2
    # For a short route list each slot writes its own row. Even two slots
    # choosing the same expert cannot race. Cap the table at E banks per plane.
    expert = ids[bank] if R < E else bank
    if (expert >= 0) & (expert < E):
        key = fx.thread_idx.x
        scale = _decode_e4m3_scale(key)
        factor = (plane == 0).select(g1[expert], g2[expert])
        level = scale * factor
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
        dest = fx.slice(rows, (0, 0, None, plane * min(R, E) + bank, key, 0))
        fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


@flyc.jit
def _launch_palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    stream: fx.Stream,
):
    _palette_impl(g1, g2, table, ids, R, E).launch(
        grid=(2 * min(R, E), 1, 1), block=(256, 1, 1), stream=stream
    )


def _permute(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


def _decode_word(word, palette):
    # Interleave the two nibble streams into selectors for four adjacent K.
    decoded = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        codes = _permute(word >> 4, word, 0x05010400 + half * 0x02020202)
        indices = codes & 0x07070707
        low = _permute(palette[1], palette[0], indices)
        signs = (codes << 4) & 0x80808080
        high = _permute(palette[3], palette[2], indices) ^ signs
        decoded[2 * half] = _permute(high, low, 0x05010400)
        decoded[2 * half + 1] = _permute(high, low, 0x07030602)
    return decoded.load()


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _panel(block, band, span, routes):
    # TODO 1. Fill in panel_number. See the lesson README.
    panel_number = None
    if panel_number is None:
        raise NotImplementedError("Fill in panel_number.")
    return panel_number


@flyc.kernel
def _project_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = a if ALIGNED else fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_groups = fx.flat_divide(source_a, (1, GROUP_K))
    STEPS = 4 if K % (4 * GROUP_K) == 0 else 1
    groups = fx.flat_divide(packed, (1, 1, 8 * STEPS))
    scales_view = fx.flat_divide(scales, (1, 1, STEPS))
    load_a = fx.make_copy_atom(
        fx.UniversalCopy128b() if ALIGNED else fx.rocdl.BufferCopy16b(0), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        (fx.UniversalCopy128b() if STEPS > 1 else fx.UniversalCopy64b())
        if ALIGNED
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    load_s = fx.make_copy_atom(
        (fx.UniversalCopy32b() if STEPS == 4 else fx.UniversalCopy16b())
        if ALIGNED and STEPS > 1
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    lane = fx.thread_idx.x
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (GROUP_K * STEPS)
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
    COLS = WAVE // SUB
    limb = _depth_lane(lane, SUB)
    WIDTH = 64
    COLUMNS = (N + COLS - 1) // COLS
    SPAN = COLUMNS if R <= 3 * TOP_K else min(WIDTH, COLUMNS & -COLUMNS)
    band = fx.block_idx.x // SPAN
    route = band % R
    panel = _panel(fx.block_idx.x, band, SPAN, R)
    requested = panel * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)
    activation = fx.make_rmem_tensor(8, fx.Uint32)
    main_sum = fx.make_rmem_tensor(2, fx.Float32)
    up_sum = fx.make_rmem_tensor(2, fx.Float32)
    palette_rows = fx.flat_divide(palette, (1, 1, 4))
    load_palette = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

    def read_group(expert, col, block, octets, codes):
        source = fx.slice(groups, (0, 0, None, expert, col, block))
        fx.copy(load_w, source, octets)
        src = fx.slice(scales_view, (0, 0, None, expert, col, block))
        fx.copy(load_s, src, codes)

    def project_group(octets, codes, step, bank, result):
        words = octets.load().bitcast(fx.Uint32)
        key = fx.Int32(codes[step]) & 255
        source = fx.slice(palette_rows, (0, 0, None, bank, key, 0))
        entry = fx.make_rmem_tensor(4, fx.Int32)
        fx.copy(load_palette, source, entry)
        values = entry.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(2):
            weight = _decode_word(words[step * 2 + word], values)
            for pair in fx.range_constexpr(4):
                idx = pair % 2
                result[idx] = _dot_bf16_pair(
                    activation[word * 4 + pair], weight[pair], result[idx]
                )

    def combine(result):
        value = result[0] + result[1]
        for i in fx.range_constexpr(SUB.bit_length() - 1):
            value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
        return value

    expert = ids[route]
    if (expert >= 0) & (expert < E):
        bank = _bank(route, expert, R, E)
        input_row = route // TOP_K if PAIR else route
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for chunk in range(K // (GROUP_K * STEPS * SUB)):
            block = chunk * SUB + limb
            read_group(expert, column, block, main, codes)
            if fx.const_expr(PAIR):
                read_group(expert, column + N, block, up_data, up_codes)
            for step in fx.range_constexpr(STEPS):
                stage = block * STEPS + step
                gathered = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
                src = fx.slice(a_groups, (0, None, input_row, stage))
                if fx.const_expr(ALIGNED):
                    fx.copy(load_a, src, gathered)
                else:
                    for j in fx.range_constexpr(16):
                        fx.copy(
                            load_a,
                            fx.slice(fx.flat_divide(src, (1,)), (None, j)),
                            fx.slice(fx.flat_divide(gathered, (1,)), (None, j)),
                        )
                packed_a = gathered.load().bitcast(fx.Uint32)
                for j in fx.range_constexpr(8):
                    activation[j] = packed_a[j]
                project_group(main, codes, step, bank, main_sum)
                if fx.const_expr(PAIR):
                    project_group(up_data, up_codes, step, bank, up_sum)

        projected = combine(main_sum)
        other = fx.Float32(0)
        if fx.const_expr(PAIR):
            other = combine(up_sum)
        if (limb == 0) & (requested < N):
            if fx.const_expr(PAIR):
                gate = projected.to(fx.BFloat16).to(fx.Float32)
                up = other.to(fx.BFloat16).to(fx.Float32)
                output[route, column] = (_silu(gate) * up).to(fx.BFloat16)
            else:
                output[route, column] = (projected * weights[route]).to(fx.BFloat16)


@flyc.jit
def _launch_project_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    stream: fx.Stream,
):
    STEPS = 4 if K % (4 * GROUP_K) == 0 else 1
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (GROUP_K * STEPS)
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
    _project_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        ids,
        R,
        E,
        output,
        N,
        K,
        TOP_K,
        PAIR,
        ALIGNED,
    ).launch(
        grid=(R * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


def _workspace_spec(shape):
    tokens, hidden, experts, intermediate, top_k = shape
    routes = tokens * top_k
    spec = [
        ("activated", (routes, intermediate), torch.bfloat16),
        ("parts", (routes, hidden), torch.bfloat16),
        ("palette", (2 * min(experts, routes), 256, 4), torch.int32),
    ]
    return spec


def moe_nvfp4(
    x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, *, out=None, workspace=None
):
    """Evaluate a routed W4A16 SwiGLU layer from original NVFP4 checkpoint bytes."""
    supplied_out = out is not None
    # The checkpoint may expose its E4M3FN storage as floats or raw bytes.
    if isinstance(s1, torch.Tensor) and s1.dtype == torch.float8_e4m3fn:
        s1 = s1.view(torch.uint8)
    if isinstance(s2, torch.Tensor) and s2.dtype == torch.float8_e4m3fn:
        s2 = s2.view(torch.uint8)
    out, shape, workspace, buffers = prepare(
        x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, workspace
    )
    T, H, E, I, TOP_K = shape
    if T == 0:
        return out
    R = T * TOP_K
    if max(R * H, R * I, w1.numel(), w2.numel()) >= 2**31:
        raise ValueError("The lesson uses signed 32-bit element indices")
    storage = scratch(_workspace_spec(shape), x.device, workspace, buffers)
    act, parts, table = storage
    if table.data_ptr() % 16:
        raise ValueError("palette must be 16-byte aligned")
    banks = min(E, R)
    ids = topk_ids.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        _launch_palette_impl(g1, g2, table, ids, R, E, stream)
        _launch_project_impl(
            x,
            w1,
            s1,
            table[:banks],
            topk_weights.view(-1),
            ids,
            R,
            E,
            act,
            I,
            H,
            TOP_K,
            True,
            x.data_ptr() % 16 == 0
            and w1.data_ptr() % 16 == 0
            and s1.data_ptr() % 4 == 0,
            stream,
        )
        _launch_project_impl(
            act,
            w2,
            s2,
            table[banks:],
            topk_weights.view(-1),
            ids,
            R,
            E,
            parts,
            H,
            I,
            TOP_K,
            False,
            act.data_ptr() % 16 == 0
            and w2.data_ptr() % 16 == 0
            and s2.data_ptr() % 4 == 0,
            stream,
        )
        _launch_moe_nvfp4(parts, ids, out, T, H, E, TOP_K, stream)
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out


def trace_inputs():
    """One live channel per projection. Track expert 2, token 0 and slot 0."""
    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    x[0, 163], x[1, 163] = 2, 4
    w1 = torch.zeros(3, 512, 128, dtype=torch.uint8)
    w2 = torch.zeros(3, 256, 128, dtype=torch.uint8)
    # K index 163 is in byte 81. Intermediate channel 3 is in byte 1.
    # Both occupy the high nibble.
    w1[:, 3, 81] = 0x20
    w1[:, 259, 81] = 0x60
    w2[:, 5, 1] = 0x40
    w2[2, 5, 1] = 0xC0
    s1 = torch.full((3, 512, 16), 0x38, dtype=torch.uint8)
    s2 = torch.full((3, 256, 16), 0x38, dtype=torch.uint8)
    g1 = torch.full((3,), 0.5)
    g2 = torch.full((3,), 0.5)
    weights = torch.tensor([[0.75, 0.25], [0.5, 0.5]])
    ids = torch.tensor([[2, 0], [0, 1]], dtype=torch.int32)
    return x, w1, w2, s1, s2, g1, g2, weights, ids


def solve():
    assert _bank(0, 2, 4, 3) == 2 and _bank(0, 2, 2, 3) == 0
    assert _panel(2115, 33, 64, 32) == 67
    cpu = trace_inputs()
    expected = reference(*cpu)
    inputs = tuple(t.cuda() for t in cpu)
    out = torch.full_like(inputs[0], float("nan"))
    result = moe_nvfp4(*inputs, out=out)
    assert result is out
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    assert result[0, 5].item() == -1.453125

    one = tuple(t[:1] if t.ndim == 2 else t for t in inputs)
    torch.testing.assert_close(moe_nvfp4(*one).cpu(), expected[:1], rtol=0, atol=0)

    # At width 512 each projection covers 128 column groups in two strips.
    striped = make_inputs(4, 512, 4, 512, 2)
    torch.testing.assert_close(
        moe_nvfp4(*striped), reference(*striped), rtol=0.018, atol=0.008
    )
    # Also exercise duplicate and masked slots.
    sample = make_inputs(73, 256, 4, 256, 2)
    sample[-1][:67, 0] = 1
    sample[-1][0, 1] = 1
    sample[-1][1, 1] = -1
    sample[-1][2, 1] = 4
    actual = moe_nvfp4(*sample)
    oracle = reference(*sample)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, oracle, rtol=0.018, atol=0.008)
    return f"out[0, 5] = {result[0, 5].item()}"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as exc:
        raise SystemExit(f"Practice not finished: {exc}") from None
