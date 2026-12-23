"""NVFP4 MoE · select a capture from T, then schedule its slots on the device."""

import math
from enum import Enum

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

WAVE = 32
THREADS = 128
MMA = 16
GROUP_K = 16
DOT_ROWS = 4
DOT_LIMIT = 4
BLOCK_M = 2 * MMA
BLOCK = 64
GATE_M = 96
TAIL_ROWS = 2 * MMA


class Config(Enum):
    """One preset per measured implementation. Values identify their lessons."""

    DIRECT = "decode/small/07"
    STRIPS = "decode/small/08"
    BATCHED = "decode/batched/07"
    MIXED = "decode/batched/09"
    MEDIUM = "prefil/medium/06"
    LONG = "prefil/10"


# Inclusive token limits measured at H=2048, E=256, I=512, S=8.
POLICY = (
    (3, Config.DIRECT),
    (12, Config.STRIPS),
    (128, Config.BATCHED),
    (512, Config.MIXED),
    (1536, Config.MEDIUM),
    (None, Config.LONG),
)


def _check_shape(tokens, hidden, experts, intermediate, top_k):
    if any(type(n) is not int for n in (tokens, hidden, experts, intermediate, top_k)):
        raise TypeError("Expected integer dimensions (T, H, E, I, S)")
    if tokens < 0 or min(hidden, experts, intermediate, top_k) < 1 or top_k > experts:
        raise ValueError("Use T >= 0, positive widths and 1 <= S <= E")

    if hidden % 16 or intermediate % 16 or experts > 256 or top_k > 8:
        raise ValueError(
            "Use complete K16 groups, at most 256 experts and up to eight slots"
        )


def select_config(tokens, hidden=2048, experts=256, intermediate=512, top_k=8):
    """Choose a graph from the tensor dimensions, before expanding the slots."""
    _check_shape(tokens, hidden, experts, intermediate, top_k)

    for upper, schedule in POLICY:
        # TODO 1. Fill in fits. See the lesson README.
        fits = None
        if fits is None:
            raise NotImplementedError("Fill in fits.")
        if fits:
            return schedule
    raise AssertionError("The final bucket must be open-ended")


def _resolve(shape, config):
    if config is None:
        return select_config(*shape)
    _check_shape(*shape)
    if not isinstance(config, Config):
        raise TypeError("Pass a Config member or omit config for automatic dispatch")
    return config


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


def _block_rows(config):
    if config is Config.LONG:
        return BLOCK
    if config is Config.MEDIUM:
        return BLOCK_M
    return MMA


def _workspace_spec(shape, config=None):
    """Use (T,H,E,I,S) and the same preset as moe_nvfp4 for graph allocation."""
    config = _resolve(shape, config)
    tokens, hidden, experts, intermediate, top_k = shape
    if not tokens:
        return []
    routes = tokens * top_k
    spec = [
        ("activated", (routes, intermediate), torch.bfloat16),
        ("parts", (routes, hidden), torch.bfloat16),
    ]
    if config in (Config.DIRECT, Config.STRIPS):
        spec.append(("palette", (2 * min(experts, routes), 256, 4), torch.int32))
        return spec

    def descriptors(name, rows):
        return (name, (tile_capacity(routes, experts, rows), 3), torch.int32)

    counters = 4 if config is Config.LONG else 2 if config is Config.MEDIUM else 3
    spec.extend(
        [
            ("sorted_ids", (routes,), torch.int32),
            descriptors("tiles", _block_rows(config)),
            ("total", (counters,), torch.int32),
            ("palette", (2 * experts, 256, 4), torch.int32),
        ]
    )
    if config is Config.BATCHED:
        spec.append(descriptors("gate_tiles", DOT_ROWS))
    if config is Config.MIXED:
        spec.append(("light", (min(routes, experts), 3), torch.int32))
    if config is Config.LONG:
        spec.append(descriptors("gate_tiles", GATE_M))
        spec.append(("short_down", (experts, 3), torch.int32))
    if routes > 1024 or config is Config.LONG:
        spec.extend(
            (name, (experts,), torch.int32) for name in ("counts", "offsets", "cursors")
        )
    return spec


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
    config=None,
):
    """Evaluate a routed W4A16 SwiGLU layer from original NVFP4 checkpoint bytes.

    Omit config to select from (T,H,E,I,S), or pin one Config before capture.
    For a preallocated workspace, use _workspace_spec(shape, config).
    """
    supplied_out = out is not None
    # The checkpoint may expose its E4M3FN storage as floats or raw bytes.
    if isinstance(s1, torch.Tensor) and s1.dtype == torch.float8_e4m3fn:
        s1 = s1.view(torch.uint8)
    if isinstance(s2, torch.Tensor) and s2.dtype == torch.float8_e4m3fn:
        s2 = s2.view(torch.uint8)
    out, shape, workspace, buffers = prepare(
        x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, workspace
    )
    preset = _resolve(shape, config)
    T, H, E, I, TOP_K = shape
    if T == 0:
        return out
    R = T * TOP_K
    if max(R * H, R * I, w1.numel(), w2.numel()) >= 2**31:
        raise ValueError("The lesson uses signed 32-bit element indices")
    spec = _workspace_spec(shape, preset)
    storage = scratch(spec, x.device, workspace, buffers)
    act, parts, table = storage["activated"], storage["parts"], storage["palette"]
    if table.data_ptr() % 16:
        raise ValueError("palette must be 16-byte aligned")
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        if preset in (Config.DIRECT, Config.STRIPS):
            banks = min(E, R)
            strips = preset is Config.STRIPS
            _launch_direct_palette_impl(g1, g2, table, ids, R, E, stream)
            _launch_direct_impl(
                x,
                w1,
                s1,
                table[:banks],
                weights,
                ids,
                R,
                E,
                act,
                I,
                H,
                TOP_K,
                True,
                _aligned(x, w1, s1, 4),
                strips,
                stream,
            )
            _launch_direct_impl(
                act,
                w2,
                s2,
                table[banks:],
                weights,
                ids,
                R,
                E,
                parts,
                H,
                I,
                TOP_K,
                False,
                _aligned(act, w2, s2, 4),
                strips,
                stream,
            )
            _launch_direct_reduce_impl(parts, ids, out, T, H, E, TOP_K, stream)
        else:
            _schedule(ids, storage, R, E, preset, stream)
            _launch_palette_impl(g1, g2, table, E, stream)
            if preset is Config.LONG:
                _cooperative(x, w1, w2, s1, s2, weights, storage, shape, stream)
            else:
                _grouped(x, w1, w2, s1, s2, weights, storage, shape, preset, stream)
            _launch_moe_nvfp4(parts, ids, out, storage["total"], T, H, E, TOP_K, stream)
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out


def _aligned(a, w, scales, width):
    return (
        a.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and scales.data_ptr() % width == 0
    )


def _schedule(ids, storage, routes, experts, preset, stream):
    rows = _block_rows(preset)
    mixed = preset is Config.MIXED
    sorted_ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    # The JIT removes unused lists. Pass an existing rank-two
    # tensor for each absent argument, without allocating extra descriptors.
    gate_tiles = storage.get("light", storage.get("gate_tiles", tiles))
    if routes <= 1024 and preset is not Config.LONG:
        threads = max(256, WAVE * math.ceil(routes / WAVE))
        _launch_schedule_impl(
            ids,
            sorted_ids,
            tiles,
            gate_tiles,
            total,
            routes,
            experts,
            rows,
            mixed,
            threads,
            stream,
        )
    else:
        _launch_worklist_impl(
            ids,
            storage["counts"],
            storage["offsets"],
            storage["cursors"],
            sorted_ids,
            tiles,
            gate_tiles,
            storage.get("short_down", tiles),
            total,
            routes,
            experts,
            rows,
            mixed,
            stream,
        )


def _grouped(x, w1, w2, s1, s2, weights, storage, shape, preset, stream):
    _, H, E, I, TOP_K = shape
    rows = _block_rows(preset)
    act, parts, table = storage["activated"], storage["parts"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    mixed = preset is Config.MIXED
    light = storage.get("light", tiles)
    # MEDIUM uses only WMMA. BATCHED uses only dot for gate/up.
    # MIXED issues both gates against disjoint subsets of the same worklist.
    if preset is not Config.BATCHED:
        _launch_wave_impl(
            x,
            w1,
            s1,
            table[:E],
            weights,
            ids,
            tiles,
            light,
            total,
            act,
            I,
            H,
            TOP_K,
            True,
            _aligned(x, w1, s1, 8),
            rows,
            False,
            tiles.shape[0],
            stream,
        )
    if preset is not Config.MEDIUM:
        dots = light if mixed else storage["gate_tiles"]
        _launch_dot_gate_impl(
            x,
            w1,
            s1,
            table[:E],
            ids,
            dots,
            total[2:],
            act,
            I,
            H,
            TOP_K,
            _aligned(x, w1, s1, 4),
            dots.shape[0],
            stream,
        )
    _launch_wave_impl(
        act,
        w2,
        s2,
        table[E:],
        weights,
        ids,
        tiles,
        light,
        total,
        parts,
        H,
        I,
        TOP_K,
        False,
        _aligned(act, w2, s2, 8),
        rows,
        mixed,
        tiles.shape[0],
        stream,
    )


def _cooperative(x, w1, w2, s1, s2, weights, storage, shape, stream):
    _, H, E, I, TOP_K = shape
    act, parts, table = storage["activated"], storage["parts"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    gate_tiles = storage["gate_tiles"]
    _launch_cooperative_impl(
        x,
        w1,
        s1,
        table[:E],
        weights,
        ids,
        gate_tiles,
        total[2:],
        act,
        I,
        H,
        TOP_K,
        True,
        False,
        _aligned(x, w1, s1, 2),
        gate_tiles.shape[0],
        stream,
    )
    for work, count, tail in (
        (tiles, total, False),
        (storage["short_down"], total[3:], True),
    ):
        _launch_cooperative_impl(
            act,
            w2,
            s2,
            table[E:],
            weights,
            ids,
            work,
            count,
            parts,
            H,
            I,
            TOP_K,
            False,
            tail,
            _aligned(act, w2, s2, 2),
            work.shape[0],
            stream,
        )


# All presets decode split nibbles with the same scale lookup.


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
    return decoded.load().bitcast(fx.BFloat16)


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _depth_lane(lane, lanes_per_column):
    k_lane = lane % lanes_per_column
    return k_lane


def _write_palette(table, row, key, scale, factor):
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
    dest = fx.slice(rows, (0, 0, None, row, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


# Direct decode. The workgroup owns a route and a panel of columns.


def _bank(route, expert, routes, experts):
    bank_row = route if routes < experts else expert
    return bank_row


def _panel(block, band, span, routes):
    panel_number = (band // routes) * span + block % span
    return panel_number


@flyc.kernel
def _direct_palette_impl(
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
        _write_palette(table, plane * min(R, E) + bank, key, scale, factor)


@flyc.jit
def _launch_direct_palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    stream: fx.Stream,
):
    _direct_palette_impl(g1, g2, table, ids, R, E).launch(
        grid=(2 * min(R, E), 1, 1), block=(256, 1, 1), stream=stream
    )


@flyc.kernel
def _direct_impl(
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
    STRIPS: fx.Constexpr,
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
    if fx.const_expr(STRIPS):
        WIDTH = 64
        COLUMNS = (N + COLS - 1) // COLS
        SPAN = min(WIDTH, COLUMNS & -COLUMNS)
        band = fx.block_idx.x // SPAN
        route = band % R
        panel = _panel(fx.block_idx.x, band, SPAN, R)
        requested = panel * COLS + lane // SUB
    else:
        route = fx.block_idx.x // fx.ceildiv(N, COLS)
        requested = (fx.block_idx.x % fx.ceildiv(N, COLS)) * COLS + lane // SUB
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
            weight = _decode_word(words[step * 2 + word], values).bitcast(fx.Uint32)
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
def _launch_direct_impl(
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
    STRIPS: fx.Constexpr,
    stream: fx.Stream,
):
    STEPS = 4 if K % (4 * GROUP_K) == 0 else 1
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (GROUP_K * STEPS)
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
    _direct_impl(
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
        STRIPS,
    ).launch(
        grid=(R * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _direct_reduce_impl(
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
def _launch_direct_reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _direct_reduce_impl(contributions, ids, out, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


# Sorted presets. All counts and descriptor lists are rebuilt on the GPU.


def _use_dot(rows):
    use_dot = (rows > 0) & (rows <= DOT_LIMIT)
    return use_dot


def _dot_rows(rows):
    return _use_dot(rows).select(rows, fx.Int32(0))


def _pack_counts(size, wmma, dots):
    packed_counts = size + wmma * 2048 + dots * 2097152
    return packed_counts


def _remainder(count, span):
    last_rows = count % span
    return last_rows


def _tail_rows(count, span):
    last = _remainder(count, span)
    return (last <= TAIL_ROWS).select(last, fx.Int32(0))


@flyc.kernel
def _schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    MIXED: fx.Constexpr,
):
    # One workgroup sees all routes in a short Qwen4 step. Use the
    # workgroup-local histogram to give each route a unique row.
    tid = fx.thread_idx.x
    wave = tid // WAVE
    lane = tid % WAVE
    alloc = fx.SharedAllocator()
    hist = (
        alloc.allocate(fx.Array[fx.Int32, 256, 16]).peek().view(fx.make_layout(256, 1))
    )
    ends = alloc.allocate(fx.Array[fx.Int32, 8, 16]).peek().view(fx.make_layout(8, 1))
    if tid < 256:
        hist[tid] = fx.Int32(0)
    fx.barrier()
    index = fx.Int32(-1)
    rank = fx.Int32(0)
    if tid < R:
        index = ids[tid]
        if (index >= 0) & (index < E):
            rank = fx.atomic_add(
                fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
            )
    fx.barrier()

    # One Int32 carries up to 1024 rows, 319 WMMA tiles and 511 dot
    # tiles. MEDIUM has no dot list and uses only the first two fields.
    size = fx.Int32(0)
    count = fx.Int32(0)
    inclusive = fx.Int32(0)
    if tid < 256:
        size = hist[tid]
        count = fx.ceildiv(size, BM)
        dots = fx.Int32(0)
        if fx.const_expr(BM == MMA):
            small = _dot_rows(size) if MIXED else size
            if fx.const_expr(MIXED):
                count = fx.ceildiv(size - small, BM)
            dots = fx.ceildiv(small, DOT_ROWS)
        inclusive = _pack_counts(size, count, dots)
        for j in fx.range_constexpr(5):
            delta = 1 << j
            other = fx.shuffle_up(inclusive, delta, WAVE)
            if lane >= delta:
                inclusive = inclusive + other
        if lane == WAVE - 1:
            ends[wave] = inclusive
    fx.barrier()
    if tid < 256:
        end = inclusive
        for previous in range(wave):
            end = end + ends[previous]
        first_row = end % 2048 - size
        first_tile = end // 2048 % 1024 - count
        if fx.const_expr(BM == MMA):
            ng = fx.ceildiv(_dot_rows(size) if MIXED else size, DOT_ROWS)
            base = end // 2097152 - ng
            for j in range(ng):
                gate_tiles[base + j, 0] = tid
                gate_tiles[base + j, 1] = first_row + j * DOT_ROWS
                gate_tiles[base + j, 2] = fx.min(DOT_ROWS, size - j * DOT_ROWS)
        hist[tid] = first_row
        for batch in range(count):
            tiles[first_tile + batch, 0] = tid
            tiles[first_tile + batch, 1] = first_row + batch * BM
            tiles[first_tile + batch, 2] = fx.min(BM, size - batch * BM)
        if tid == 255:
            total[0] = first_tile + count
            total[1] = end % 2048
            if fx.const_expr(BM == MMA):
                total[2] = end // 2097152
    fx.barrier()
    if (index >= 0) & (index < E):
        sorted_ids[hist[index] + rank] = tid


@flyc.jit
def _launch_schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    MIXED: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
    stream: fx.Stream,
):
    _schedule_impl(ids, sorted_ids, tiles, gate_tiles, total, R, E, BM, MIXED).launch(
        grid=(1, 1, 1), block=(THREAD_COUNT, 1, 1), stream=stream
    )


@flyc.kernel
def _clear_impl(counts: fx.Tensor, E: fx.Constexpr):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        counts[expert] = fx.Int32(0)


@flyc.kernel
def _count_impl(ids: fx.Tensor, counts: fx.Tensor, R: fx.Constexpr, E: fx.Constexpr):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    if route < R:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            fx.atomic_add(
                fx.get_iter(counts) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )


@flyc.kernel
def _index_impl(
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    short_down: fx.Tensor,
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    MIXED: fx.Constexpr,
):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        start = fx.Int32(0)
        first_tile = fx.Int32(0)
        gate_base = fx.Int32(0)
        down_light = fx.Int32(0)
        for previous in range(expert):
            rows = counts[previous]
            start = start + rows
            separate = fx.Int32(0)
            if fx.const_expr(BM == BLOCK):
                separate = _tail_rows(rows, BM)
                gate_base = gate_base + fx.ceildiv(rows, GATE_M)
                down_light = down_light + (separate > 0).select(
                    fx.Int32(1), fx.Int32(0)
                )
            elif fx.const_expr(BM == MMA):
                if fx.const_expr(MIXED):
                    separate = _dot_rows(rows)
                gate_base = gate_base + fx.ceildiv(
                    separate if MIXED else rows, DOT_ROWS
                )
            first_tile = first_tile + fx.ceildiv(rows - separate, BM)

        size = counts[expert]
        # LONG peels the last 1..32 down rows. MIXED peels an entire
        # expert of 1..4 rows and reuses its dot descriptor for down.
        extra = fx.Int32(0)
        if fx.const_expr(BM == BLOCK):
            extra = _tail_rows(size, BM)
            if extra > 0:
                short_down[down_light, 0] = expert
                short_down[down_light, 1] = start + size - extra
                short_down[down_light, 2] = extra
        elif fx.const_expr(MIXED):
            extra = _dot_rows(size)
        num_tiles = fx.ceildiv(size - extra, BM)
        if fx.const_expr(BM != BLOCK_M):
            HEIGHT = GATE_M if BM == BLOCK else DOT_ROWS
            ng = fx.ceildiv(extra if MIXED else size, HEIGHT)
            for j in range(ng):
                gate_tiles[gate_base + j, 0] = expert
                gate_tiles[gate_base + j, 1] = start + j * HEIGHT
                gate_tiles[gate_base + j, 2] = fx.min(size - j * HEIGHT, HEIGHT)
        offsets[expert] = start
        cursors[expert] = fx.Int32(0)
        for tile in range(num_tiles):
            local_start = tile * BM
            tiles[first_tile + tile, 0] = expert
            tiles[first_tile + tile, 1] = start + local_start
            tiles[first_tile + tile, 2] = fx.min(size - local_start, BM)
        if expert == E - 1:
            tile_count[0] = first_tile + num_tiles
            # Exclusive row prefix plus this last count includes duplicates.
            valid_routes = start + size
            tile_count[1] = valid_routes
            if fx.const_expr(BM != BLOCK_M):
                tile_count[2] = gate_base + ng
            if fx.const_expr(BM == BLOCK):
                tile_count[3] = down_light + (extra > 0).select(
                    fx.Int32(1), fx.Int32(0)
                )


@flyc.kernel
def _scatter_impl(
    ids: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    if route < R:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            ordinal = fx.atomic_add(
                fx.get_iter(cursors) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )
            position = offsets[expert] + ordinal
            sorted_ids[position] = route


@flyc.jit
def _launch_worklist_impl(
    ids: fx.Tensor,
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    short_down: fx.Tensor,
    tile_count: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    MIXED: fx.Constexpr,
    stream: fx.Stream,
):
    expert_grid = (fx.ceildiv(E, THREADS), 1, 1)
    route_grid = (fx.ceildiv(R, THREADS), 1, 1)
    block = (THREADS, 1, 1)
    _clear_impl(counts, E).launch(grid=expert_grid, block=block, stream=stream)
    _count_impl(ids, counts, R, E).launch(grid=route_grid, block=block, stream=stream)
    _index_impl(
        counts,
        offsets,
        cursors,
        tiles,
        gate_tiles,
        short_down,
        tile_count,
        E,
        BM,
        MIXED,
    ).launch(grid=expert_grid, block=block, stream=stream)
    _scatter_impl(ids, offsets, cursors, sorted_ids, R, E).launch(
        grid=route_grid, block=block, stream=stream
    )


@flyc.kernel
def _palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    E: fx.Constexpr,
):
    # One lane prepares a lookup row for one scale byte.
    expert = fx.block_idx.x % E
    key = fx.thread_idx.x
    scale = _decode_e4m3_scale(key)
    factor = (fx.block_idx.x < E).select(g1[expert], g2[expert])
    _write_palette(table, fx.block_idx.x, key, scale, factor)


@flyc.jit
def _launch_palette_impl(
    g1: fx.Tensor, g2: fx.Tensor, table: fx.Tensor, E: fx.Constexpr, stream: fx.Stream
):
    _palette_impl(g1, g2, table, E).launch(
        grid=(2 * E, 1, 1), block=(256, 1, 1), stream=stream
    )


@flyc.kernel
def _dot_gate_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ALIGNED: fx.Constexpr,
):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = a if ALIGNED else fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_groups = fx.flat_divide(source_a, (1, MMA))
    STEPS = 4 if K % (4 * MMA) == 0 else 1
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
    BM = DOT_ROWS
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (MMA * STEPS)
    SUB = min(32, CHUNKS & -CHUNKS)
    COLS = WAVE // SUB
    limb = _depth_lane(lane, SUB)
    tile = fx.block_idx.x // fx.ceildiv(N, COLS)
    requested = (fx.block_idx.x % fx.ceildiv(N, COLS)) * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)
    activation = fx.make_rmem_tensor(BM * 8, fx.Uint32)
    main_sum = fx.make_rmem_tensor(BM * 2, fx.Float32)
    up_sum = fx.make_rmem_tensor(BM * 2, fx.Float32)
    palette_rows = fx.flat_divide(palette, (1, 1, 4))
    load_palette = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    row_ids = fx.make_rmem_tensor(BM, fx.Int32)

    def read_group(expert, col, block, octets, codes):
        source = fx.slice(groups, (0, 0, None, expert, col, block))
        fx.copy(load_w, source, octets)
        src = fx.slice(scales_view, (0, 0, None, expert, col, block))
        fx.copy(load_s, src, codes)

    def project_group(octets, codes, step, expert, result):
        words = octets.load().bitcast(fx.Uint32)
        key = fx.Int32(codes[step]) & 255
        source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
        entry = fx.make_rmem_tensor(4, fx.Int32)
        fx.copy(load_palette, source, entry)
        values = entry.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(2):
            weight = _decode_word(words[step * 2 + word], values).bitcast(fx.Uint32)
            for row in fx.range_constexpr(BM):
                base = row * 8 + word * 4
                for pair in fx.range_constexpr(4):
                    idx = row * 2 + pair % 2
                    result[idx] = _dot_bf16_pair(
                        activation[base + pair], weight[pair], result[idx]
                    )

    def combine(result, row):
        value = result[2 * row] + result[2 * row + 1]
        for i in fx.range_constexpr(SUB.bit_length() - 1):
            value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
        return value

    if tile < total[0]:
        expert = tiles[tile, 0]
        first = tiles[tile, 1]
        rows = tiles[tile, 2]
        for row in fx.range_constexpr(BM):
            position = first + fx.min(fx.Int32(row), rows - 1)
            row_ids[row] = sorted_ids[position] // TOP_K
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for chunk in range(K // (MMA * STEPS * SUB)):
            block = chunk * SUB + limb
            read_group(expert, column, block, main, codes)
            read_group(expert, column + N, block, up_data, up_codes)
            for step in fx.range_constexpr(STEPS):
                stage = block * STEPS + step
                for row in fx.range_constexpr(BM):
                    gathered = fx.make_rmem_tensor(MMA, fx.BFloat16)
                    src = fx.slice(a_groups, (0, None, row_ids[row], stage))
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
                        activation[row * 8 + j] = packed_a[j]
                project_group(main, codes, step, expert, main_sum)
                project_group(up_data, up_codes, step, expert, up_sum)

        for row in fx.range_constexpr(BM):
            projected = combine(main_sum, row)
            other = combine(up_sum, row)
            if (limb == 0) & (rows > row) & (requested < N):
                gate = projected.to(fx.BFloat16).to(fx.Float32)
                up = other.to(fx.BFloat16).to(fx.Float32)
                output[first + row, column] = (_silu(gate) * up).to(fx.BFloat16)


@flyc.jit
def _launch_dot_gate_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    STEPS = 4 if K % (4 * MMA) == 0 else 1
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (MMA * STEPS)
    SUB = min(32, CHUNKS & -CHUNKS)
    _dot_gate_impl(
        a,
        packed,
        scales,
        palette,
        sorted_ids,
        tiles,
        total,
        output,
        N,
        K,
        TOP_K,
        ALIGNED,
    ).launch(
        grid=(CAPACITY * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


def _lane_block(block, lane):
    source_window = block * 2 + lane // MMA
    return source_window


def _band_row(band, lane):
    source_row = band * MMA + lane % MMA
    return source_row


def _activation_copies(elements):
    row_chunks = elements * 2 // 16
    return row_chunks


@flyc.kernel
def _wave_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    # If K has no complete pair of windows, issue a single K16 at a time.
    SHARED = K % 256 == 0
    STEPS = 8 if SHARED else 1
    HALVES = 2 if SHARED else 1
    # A 128-bit buffer atom transfers exactly 16 bytes. Keep the ordinary
    # scalar path for unaligned offsets and the single-group shape fallback.
    WIDE = SHARED and ALIGNED
    source_w = fx.rocdl.make_buffer_tensor(packed, max_size=False) if WIDE else packed
    source_s = fx.rocdl.make_buffer_tensor(scales, max_size=False) if WIDE else scales
    groups = fx.flat_divide(source_w, (1, 1, 8 * STEPS))
    scales_view = fx.flat_divide(source_s, (1, 1, STEPS))
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if ALIGNED else fx.UniversalCopy16b(), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if WIDE else fx.UniversalCopy8b(), fx.Uint8
    )
    load_s = fx.make_copy_atom(
        fx.rocdl.BufferCopy64b(0) if WIDE else fx.UniversalCopy8b(), fx.Uint8
    )
    lane = fx.thread_idx.x
    tile = fx.block_idx.x // (N // MMA)
    n_base = (fx.block_idx.x % (N // MMA)) * MMA
    # The shape model determines fragment ownership. Its storage is never read.
    FOLD = ROWS // MMA
    BM = MMA * FOLD
    model = fx.make_view(fx.get_iter(a), fx.make_layout((BM, MMA), (MMA, 1)))
    right = fx.make_view(fx.get_iter(a), fx.make_layout((MMA, MMA), (MMA, 1)))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    a_reg = thread_mma.make_fragment_A(model)
    b_reg = thread_mma.make_fragment_B(right)
    accum = thread_mma.make_fragment_C(model)
    up_accum = fx.make_fragment_like(accum)
    fp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    c_copy = fx.make_tiled_copy_C(fp32, mma).get_slice(lane)
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((BM, MMA))
    )
    owned = c_copy.partition_D(coordinates)
    values = c_copy.retile(accum)
    up_values = c_copy.retile(up_accum)
    ELEMENTS = fx.size(owned.layout).to_py_value()

    def duplicate(local, remote, output, half, length):
        u32 = local.load().bitcast(fx.Uint32)
        temp = fx.make_rmem_tensor(length, fx.Uint32)
        for i in fx.range_constexpr(length):
            if fx.const_expr(half == 0):
                remote[i] = fx.shuffle_xor(u32[i], MMA, WAVE)
            temp[i] = (lane // MMA == half).select(u32[i], remote[i])
        output.store(temp.load().bitcast(fx.Uint8))

    def read_group(expert, column, block, octets, codes):
        source = fx.slice(groups, (0, 0, None, expert, column, block))
        if fx.const_expr(WIDE):
            pieces = fx.flat_divide(source, (16,))
            destinations = fx.flat_divide(octets, (16,))
            for part in fx.range_constexpr(STEPS // 2):
                fx.copy(
                    load_w,
                    fx.slice(pieces, (None, part)),
                    fx.slice(destinations, (None, part)),
                )
        else:
            fx.copy(load_w, source, octets)
        src = fx.slice(scales_view, (0, 0, None, expert, column, block))
        fx.copy(load_s, src, codes)

    palette_rows = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, 4)
    )
    load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)

    def project_group(octets, codes, step, expert, result):
        words = octets.load().bitcast(fx.Uint32)
        key = fx.Int32(codes[step]) & 255
        source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
        entry = fx.make_rmem_tensor(4, fx.Int32)
        fx.copy(load_palette, source, entry)
        values = entry.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(2):
            decoded = _decode_word(words[step * 2 + word], values)
            for offset in fx.range_constexpr(8):
                b_reg[8 * word + offset] = decoded[offset]
        fx.gemm(atom, result, a_reg, b_reg, result)

    # JOIN is true only on MIXED down. Both gates wrote one contiguous
    # activation table, so this grid can consume both descriptor lists.
    tasks = total[0]
    if fx.const_expr(JOIN):
        tasks = tasks + total[2]
    if tile < tasks:
        if fx.const_expr(JOIN):
            expert = fx.Int32(0)
            first = fx.Int32(0)
            rows = fx.Int32(0)
            if tile < total[0]:
                expert = tiles[tile, 0]
                first = tiles[tile, 1]
                rows = tiles[tile, 2]
            else:
                index = tile - total[0]
                expert = light[index, 0]
                first = light[index, 1]
                rows = light[index, 2]
        else:
            expert = tiles[tile, 0]
            first = tiles[tile, 1]
            rows = tiles[tile, 2]
        column = n_base + lane % MMA
        # Repeat the final valid row in any padding lanes. Mask their stores.
        input_rows = fx.make_rmem_tensor(FOLD, fx.Int32)
        for band in fx.range_constexpr(FOLD):
            position = first + fx.min(_band_row(band, lane), rows - 1)
            if fx.const_expr(PAIR):
                input_rows[band] = sorted_ids[position] // TOP_K
            else:
                input_rows[band] = position
        accum.fill(0)
        up_accum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for block in range(K // (MMA * STEPS * HALVES)):
            source_block = _lane_block(block, lane) if SHARED else block
            read_group(expert, column, source_block, main, codes)
            if fx.const_expr(PAIR):
                read_group(expert, column + N, source_block, up_data, up_codes)
            other_m = fx.make_rmem_tensor(STEPS * 2, fx.Uint32)
            other_u = fx.make_rmem_tensor(STEPS * 2, fx.Uint32)
            other_s = fx.make_rmem_tensor(STEPS // 4 if SHARED else 1, fx.Uint32)
            other_t = fx.make_rmem_tensor(STEPS // 4 if SHARED else 1, fx.Uint32)
            group_m = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
            group_u = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
            group_s = fx.make_rmem_tensor(STEPS, fx.Uint8)
            group_t = fx.make_rmem_tensor(STEPS, fx.Uint8)
            for half in fx.range_constexpr(HALVES):
                if fx.const_expr(SHARED):
                    duplicate(main, other_m, group_m, half, STEPS * 2)
                    duplicate(codes, other_s, group_s, half, STEPS // 4)
                    if fx.const_expr(PAIR):
                        duplicate(up_data, other_u, group_u, half, STEPS * 2)
                        duplicate(up_codes, other_t, group_t, half, STEPS // 4)
                else:
                    group_m.store(main.load())
                    group_s.store(codes.load())
                    if fx.const_expr(PAIR):
                        group_u.store(up_data.load())
                        group_t.store(up_codes.load())
                for step in fx.range_constexpr(STEPS):
                    stage = (block * HALVES + half) * STEPS + step
                    for band in fx.range_constexpr(FOLD):
                        gathered = fx.make_rmem_tensor(MMA, fx.BFloat16)
                        src = fx.slice(a_groups, (0, None, input_rows[band], stage))
                        if fx.const_expr(ALIGNED):
                            for part in fx.range_constexpr(_activation_copies(MMA)):
                                src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                                dst8 = fx.slice(
                                    fx.flat_divide(gathered, (8,)), (None, part)
                                )
                                fx.copy(load_a, src8, dst8)
                        else:
                            fx.copy(load_a, src, gathered)
                        for j in fx.range_constexpr(MMA):
                            a_reg[MMA * band + j] = gathered[j]
                    project_group(group_m, group_s, step, expert, accum)
                    if fx.const_expr(PAIR):
                        project_group(group_u, group_t, step, expert, up_accum)

        for element in fx.range_constexpr(ELEMENTS):
            row = fx.get_scalar(owned[element][0])
            channel = n_base + fx.get_scalar(owned[element][1])
            if row < rows:
                if fx.const_expr(PAIR):
                    gate = values[element].to(fx.BFloat16).to(fx.Float32)
                    up = up_values[element].to(fx.BFloat16).to(fx.Float32)
                    output[first + row, channel] = (_silu(gate) * up).to(fx.BFloat16)
                else:
                    route = sorted_ids[first + row]
                    output[route, channel] = (values[element] * weights[route]).to(
                        fx.BFloat16
                    )


@flyc.jit
def _launch_wave_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    _wave_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        sorted_ids,
        tiles,
        light,
        total,
        output,
        N,
        K,
        TOP_K,
        PAIR,
        ALIGNED,
        ROWS,
        JOIN,
    ).launch(grid=(CAPACITY * (N // MMA), 1, 1), block=(WAVE, 1, 1), stream=stream)


def _projection_rows(pair):
    tile_rows = GATE_M if pair else BLOCK
    return tile_rows


def _row_in_stage(thread, iteration, threads, steps):
    stage_row = thread // steps + iteration * (threads // steps)
    return stage_row


def _palette_word(item, q):
    palette_slot = item * 4 + q
    return palette_slot


def _active_wave(first, rows):
    run_wave = first < rows
    return run_wave


@flyc.kernel
def _cooperative_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    TAIL: fx.Constexpr,
    ALIGNED: fx.Constexpr,
):
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    # Stage one block of the packed checkpoint at a time.
    BM = TAIL_ROWS if TAIL else _projection_rows(PAIR)
    BN = BLOCK
    BK = BLOCK
    RW = 2
    GN = 32
    CW = BN // GN
    NT = WAVE * RW * CW
    GM = BM // RW
    STEPS = BK // MMA
    PITCH = BK + 8
    A_LOADS = BM * STEPS // NT
    B_LOADS = BN * STEPS // NT
    REPS = 2 if PAIR else 1
    tid = fx.thread_idx.x
    lane = tid % WAVE
    wave = tid // WAVE
    tile = fx.block_idx.x // fx.ceildiv(N, BN)
    n_base = (fx.block_idx.x % fx.ceildiv(N, BN)) * BN
    m_offset = wave // CW * GM
    n_offset = wave % CW * GN
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    groups = fx.flat_divide(packed, (1, 1, 8))
    palette_rows = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, 4)
    )
    load_w = fx.make_copy_atom(
        fx.UniversalCopy64b() if ALIGNED else fx.UniversalCopy8b(), fx.Uint8
    )
    load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if ALIGNED else fx.UniversalCopy16b(), fx.BFloat16
    )
    vector = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

    alloc = fx.SharedAllocator()
    sa = (
        alloc.allocate(fx.Array[fx.BFloat16, BM * PITCH, 16])
        .peek()
        .view(fx.make_layout((BM, BK), (PITCH, 1)))
    )
    sb = (
        alloc.allocate(fx.Array[fx.BFloat16, REPS * BN * PITCH, 16])
        .peek()
        .view(fx.make_layout((REPS * BN, BK), (PITCH, 1)))
    )
    sa_tiles = fx.flat_divide(sa, (1, MMA))
    sb_tiles = fx.flat_divide(sb, (1, MMA))
    sb_words = fx.flat_divide(sb, (1, MMA // 2))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    model = fx.slice(fx.flat_divide(sa, (GM, MMA)), (None, None, 0, 0))
    c_model = fx.make_view(fx.get_iter(sa), fx.make_layout((GM, GN), (GN, 1)))
    right = fx.slice(fx.flat_divide(sb, (GN, MMA)), (None, None, 0, 0))
    a_reg = thread_mma.make_fragment_A(model)
    b_reg = thread_mma.make_fragment_B(right)
    accum = thread_mma.make_fragment_C(c_model)
    up_accum = fx.make_fragment_like(accum)
    fp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    c_copy = fx.make_tiled_copy_C(fp32, mma).get_slice(lane)
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((GM, GN))
    )
    owned = c_copy.partition_D(coordinates)
    values = c_copy.retile(accum)
    up_values = c_copy.retile(up_accum)
    ELEMENTS = fx.size(owned.layout).to_py_value()

    a_rows = fx.make_rmem_tensor(A_LOADS, fx.Int32)
    a_buffer = fx.make_rmem_tensor(A_LOADS * MMA, fx.BFloat16)
    b_buffer = fx.make_rmem_tensor(B_LOADS * REPS * 8, fx.Uint8)
    keys = fx.make_rmem_tensor(B_LOADS * REPS, fx.Uint8)
    lookups = fx.make_rmem_tensor(B_LOADS * REPS * 4, fx.Int32)
    a_dst = fx.flat_divide(a_buffer, (MMA,))
    b_dst = fx.flat_divide(b_buffer, (8,))
    t_dst = fx.flat_divide(lookups, (4,))
    chunk = tid % STEPS
    row0 = tid // STEPS

    def load_chunk(expert, stage):
        for plane in fx.range_constexpr(REPS):
            for j in fx.range_constexpr(B_LOADS):
                offset = n_base + _row_in_stage(tid, j, NT, STEPS)
                if fx.const_expr(N % BN != 0):
                    offset = fx.min(offset, N - 1)
                col = plane * N + offset
                idx = plane * B_LOADS + j
                source = fx.slice(groups, (0, 0, None, expert, col, stage))
                fx.copy(load_w, source, fx.slice(b_dst, (None, idx)))
                keys[idx] = scales[expert, col, stage]
        for j in fx.range_constexpr(A_LOADS):
            src = fx.slice(a_groups, (0, None, a_rows[j], stage))
            gathered = fx.slice(a_dst, (None, j))
            if fx.const_expr(ALIGNED):
                for part in fx.range_constexpr(MMA // 8):
                    src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                    dst8 = fx.slice(fx.flat_divide(gathered, (8,)), (None, part))
                    fx.copy(load_a, src8, dst8)
            else:
                fx.copy(load_a, src, gathered)

    def fetch(expert, block):
        stage = block * STEPS + chunk
        if fx.const_expr(K % BK == 0):
            load_chunk(expert, stage)
        else:
            # A partial K stage still has to reach both workgroup barriers.
            a_buffer.fill(0)
            b_buffer.fill(0)
            keys.fill(0)
            if stage < K // MMA:
                load_chunk(expert, stage)

    def lookup(expert):
        for item in fx.range_constexpr(B_LOADS * REPS):
            key = fx.Int32(keys[item]) & 255
            source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
            fx.copy(load_palette, source, fx.slice(t_dst, (None, item)))

    def stage_values():
        for j in fx.range_constexpr(A_LOADS):
            row = _row_in_stage(tid, j, NT, STEPS)
            dest = fx.slice(sa_tiles, (0, None, row, chunk))
            fx.copy(vector, fx.slice(a_dst, (None, j)), dest)
        words = b_buffer.load().bitcast(fx.Uint32)
        for item in fx.range_constexpr(B_LOADS * REPS):
            cached = fx.make_rmem_tensor(4, fx.Int32)
            for q in fx.range_constexpr(4):
                cached[q] = lookups[_palette_word(item, q)]
            entry = cached.load().bitcast(fx.Uint32)
            for word in fx.range_constexpr(2):
                vals = _decode_word(words[item * 2 + word], entry)
                tmp = fx.make_rmem_tensor(8, fx.BFloat16)
                tmp.store(vals)
                dest = fx.slice(
                    sb_words, (0, None, row0 + item * (NT // STEPS), 2 * chunk + word)
                )
                fx.copy(vector, tmp, dest)

    def project_group(step, plane, result):
        for band in fx.range_constexpr(GN // MMA):
            col = n_offset + lane % MMA + plane * BN + band * MMA
            reg = fx.make_rmem_tensor(MMA, fx.BFloat16)
            fx.copy(vector, fx.slice(sb_tiles, (0, None, col, step)), reg)
            for j in fx.range_constexpr(MMA):
                b_reg[band * MMA + j] = reg[j]
        fx.gemm(atom, result, a_reg, b_reg, result)

    def compute():
        for step in fx.range_constexpr(STEPS):
            for band in fx.range_constexpr(GM // MMA):
                row = m_offset + lane % MMA + band * MMA
                reg = fx.make_rmem_tensor(MMA, fx.BFloat16)
                fx.copy(vector, fx.slice(sa_tiles, (0, None, row, step)), reg)
                for j in fx.range_constexpr(MMA):
                    a_reg[band * MMA + j] = reg[j]
            project_group(step, 0, accum)
            if fx.const_expr(PAIR):
                project_group(step, 1, up_accum)

    if tile < total[0]:
        expert = tiles[tile, 0]
        first = tiles[tile, 1]
        rows = tiles[tile, 2]
        for j in fx.range_constexpr(A_LOADS):
            row = _row_in_stage(tid, j, NT, STEPS)
            position = first + fx.min(row, rows - 1)
            if fx.const_expr(PAIR):
                a_rows[j] = sorted_ids[position] // TOP_K
            else:
                a_rows[j] = position
        accum.fill(0)
        up_accum.fill(0)
        fetch(expert, 0)
        lookup(expert)
        # The next fetch uses private registers. Neither barrier has to
        # wait for unrelated global traffic to retire.
        for block in range(fx.ceildiv(K, BK) - 1):
            sync()
            stage_values()
            sync()
            fetch(expert, block + 1)
            # A wave-row can skip private WMMA operations. It still helps
            # the other waves fill LDS and must reach both barriers.
            if fx.const_expr(PAIR):
                if _active_wave(m_offset, rows):
                    compute()
            else:
                compute()
            lookup(expert)
        # Drain the last stage without requesting a nonexistent successor.
        sync()
        stage_values()
        sync()
        if fx.const_expr(PAIR):
            if _active_wave(m_offset, rows):
                compute()
        else:
            compute()

        for element in fx.range_constexpr(ELEMENTS):
            row = m_offset + fx.get_scalar(owned[element][0])
            channel = n_base + n_offset + fx.get_scalar(owned[element][1])
            if (row < rows) & (channel < N):
                if fx.const_expr(PAIR):
                    gate = values[element].to(fx.BFloat16).to(fx.Float32)
                    up = up_values[element].to(fx.BFloat16).to(fx.Float32)
                    output[first + row, channel] = (_silu(gate) * up).to(fx.BFloat16)
                else:
                    route = sorted_ids[first + row]
                    output[route, channel] = (values[element] * weights[route]).to(
                        fx.BFloat16
                    )


@flyc.jit
def _launch_cooperative_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    TAIL: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    BN = BLOCK
    WORKERS = 128
    _cooperative_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        sorted_ids,
        tiles,
        total,
        output,
        N,
        K,
        TOP_K,
        PAIR,
        TAIL,
        ALIGNED,
    ).launch(
        grid=(CAPACITY * fx.ceildiv(N, BN), 1, 1), block=(WORKERS, 1, 1), stream=stream
    )


@flyc.kernel
def _moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, THREADS)
    if channel < H:
        total = fx.Float32(0)
        # A full worklist proves that down wrote every route. This test
        # is uniform for the whole grid and uses the current replay's count.
        all_valid = tile_count[1] == T * TOP_K
        if all_valid:
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                contribution = contributions[route, channel].to(fx.Float32)
                total = total + contribution
        else:
            # Invalid routes have no initialized contribution. Skip them
            # even when the caller reuses a buffer from a previous replay.
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                expert = ids[route]
                if (expert >= 0) & (expert < E):
                    contribution = contributions[route, channel].to(fx.Float32)
                    total = total + contribution
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _launch_moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_nvfp4(contributions, ids, out, tile_count, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


def solve():
    assert select_config(0) is select_config(3) is Config.DIRECT
    assert select_config(4) is select_config(12) is Config.STRIPS
    assert select_config(13) is select_config(128) is Config.BATCHED
    assert select_config(129) is select_config(512) is Config.MIXED
    assert select_config(513) is select_config(1536) is Config.MEDIUM
    assert select_config(1537) is Config.LONG

    # Pin each graph on the same trace. Only the shape selects a default.
    cpu = trace_inputs()
    expected = reference(*cpu)
    inputs = tuple(t.cuda() for t in cpu)
    out = torch.empty_like(inputs[0])
    shape = (2, 256, 3, 256, 2)
    workspace = {
        key: torch.empty(size, dtype=dtype, device="cuda")
        for key, size, dtype in _workspace_spec(shape, Config.LONG)
    }
    for config in (None, *Config):
        out.fill_(float("nan"))
        scratch_space = workspace if config is Config.LONG else None
        actual = moe_nvfp4(*inputs, out=out, workspace=scratch_space, config=config)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert out[0, 5].item() == -1.453125

    # Mask a slot and poison its stale contribution. LONG always counts
    # valid routes on the device, even on this deliberately tiny example.
    inputs[-1][0, 0] = -1
    workspace["parts"].fill_(float("nan"))
    masked = moe_nvfp4(*inputs, workspace=workspace, config=Config.LONG)
    torch.testing.assert_close(masked, reference(*inputs), rtol=0, atol=0)
    assert workspace["total"][1].item() == 3
    assert masked[0, 5].item() == 0.73046875
    torch.cuda.synchronize()
    return f"out[0, 5] = {out[0, 5].item()}, masked = {masked[0, 5].item()}"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as exc:
        raise SystemExit(f"Practice not finished: {exc}") from None
