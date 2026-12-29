"""NVFP4 MoE · choose between dots and WMMA for every live expert."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

WAVE = 32
MAX_LOCAL_ROUTES = 1024
THREADS = 128
MMA = 16
DOT_ROWS = 4
DOT_LIMIT = 4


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
    if not 1 <= top_k <= experts:
        raise ValueError("top_k must be between 1 and the number of experts")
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


def _pack_counts(size, wmma, dots):
    packed_counts = size + wmma * 2048 + dots * 2097152
    return packed_counts


@flyc.kernel
def _schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
):
    # One workgroup sees all routes in a short Qwen4 step. Use the
    # workgroup-local histogram to give each route a unique row.
    tid = fx.thread_idx.x
    wave = tid // WAVE
    lane = tid % WAVE
    alloc = fx.SharedAllocator()
    WAVES = (E + WAVE - 1) // WAVE
    PADDED = WAVES * WAVE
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
    index = fx.Int32(-1)
    rank = fx.Int32(0)
    if tid < R:
        index = ids[tid]
        if (index >= 0) & (index < E):
            rank = fx.atomic_add(
                fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
            )
    fx.barrier()

    # With fewer than 1024 experts, 1024 routes cannot occupy 1024
    # distinct tiles. Both tile counts fit in ten bits.
    # Pack three independent prefixes into one nonnegative Int32.
    size = fx.Int32(0)
    count = fx.Int32(0)
    inclusive = fx.Int32(0)
    if tid < PADDED:
        size = hist[tid]
        small = _dot_rows(size)
        count = fx.ceildiv(size - small, BM)
        inclusive = _pack_counts(size, count, fx.ceildiv(small, DOT_ROWS))
        for j in fx.range_constexpr(5):
            delta = 1 << j
            other = fx.shuffle_up(inclusive, delta, WAVE)
            if lane >= delta:
                inclusive = inclusive + other
        if lane == WAVE - 1:
            ends[wave] = inclusive
    fx.barrier()
    if tid < PADDED:
        end = inclusive
        for previous in range(wave):
            end = end + ends[previous]
        first_row = end % 2048 - size
        first_tile = end // 2048 % 1024 - count
        ng = fx.ceildiv(_dot_rows(size), DOT_ROWS)
        base = end // 2097152 - ng
        for j in range(ng):
            light[base + j, 0] = tid
            light[base + j, 1] = first_row + j * 4
            light[base + j, 2] = fx.min(4, size - j * 4)
        hist[tid] = first_row
        for batch in range(count):
            tiles[first_tile + batch, 0] = tid
            tiles[first_tile + batch, 1] = first_row + batch * BM
            tiles[first_tile + batch, 2] = fx.min(BM, size - batch * BM)
        if tid == PADDED - 1:
            total[0] = first_tile + count
            total[1] = end % 2048
            total[2] = base + ng
    fx.barrier()
    if (index >= 0) & (index < E):
        sorted_ids[hist[index] + rank] = tid


@flyc.jit
def _launch_schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
    stream: fx.Stream,
):
    _schedule_impl(ids, sorted_ids, tiles, light, total, R, E, BM).launch(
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


def _use_dot(rows):
    # TODO 1. Fill in use_dot. See the lesson README.
    use_dot = None
    if use_dot is None:
        raise NotImplementedError("Fill in use_dot.")
    return use_dot


def _dot_rows(rows):
    return _use_dot(rows).select(rows, fx.Int32(0))


@flyc.kernel
def _index_impl(
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        start = fx.Int32(0)
        first_tile = fx.Int32(0)
        # Keep a single row prefix. Only the tile prefixes are separate.
        first_light = fx.Int32(0)
        for previous in range(expert):
            rows = counts[previous]
            start = start + rows
            small = _dot_rows(rows)
            first_tile = first_tile + fx.ceildiv(rows - small, BM)
            first_light = first_light + fx.ceildiv(small, DOT_ROWS)

        whole = counts[expert]
        short = _dot_rows(whole)
        size = whole - short
        num_tiles = fx.ceildiv(size, BM)
        light_tiles = fx.ceildiv(short, DOT_ROWS)
        for tile in range(light_tiles):
            local = tile * DOT_ROWS
            light[first_light + tile, 0] = expert
            light[first_light + tile, 1] = start + size + local
            light[first_light + tile, 2] = fx.min(short - local, DOT_ROWS)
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
            tile_count[2] = first_light + light_tiles
            valid_routes = start + whole
            tile_count[1] = valid_routes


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
    light: fx.Tensor,
    tile_count: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    stream: fx.Stream,
):
    expert_grid = (fx.ceildiv(E, THREADS), 1, 1)
    route_grid = (fx.ceildiv(R, THREADS), 1, 1)
    block = (THREADS, 1, 1)
    _clear_impl(counts, E).launch(grid=expert_grid, block=block, stream=stream)
    _count_impl(ids, counts, R, E).launch(grid=route_grid, block=block, stream=stream)
    _index_impl(counts, offsets, cursors, tiles, light, tile_count, E, BM).launch(
        grid=expert_grid, block=block, stream=stream
    )
    _scatter_impl(ids, offsets, cursors, sorted_ids, R, E).launch(
        grid=route_grid, block=block, stream=stream
    )


def tile_capacity(routes, experts, block_m):
    # sum(ceil(M_e/BM)) <= ceil(sum(M_e)/BM) + active_experts - 1.
    return max(0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1))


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


def _expert_rows(packed, scales, expert):
    # Widen before applying the expert stride, before any buffer descriptor
    # is built. Offsets within the resulting matrices still fit in int32.
    index64 = expert.to(fx.Int64)
    weights = fx.slice(packed, (index64, None, None))
    factors = fx.slice(scales, (index64, None, None))
    return weights, factors


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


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
    dest = fx.slice(rows, (0, 0, None, fx.block_idx.x, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


@flyc.jit
def _launch_palette_impl(
    g1: fx.Tensor, g2: fx.Tensor, table: fx.Tensor, E: fx.Constexpr, stream: fx.Stream
):
    _palette_impl(g1, g2, table, E).launch(
        grid=(2 * E, 1, 1), block=(256, 1, 1), stream=stream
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
    return decoded.load().bitcast(fx.BFloat16)


def _lane_block(block, lane):
    source_window = block * 2 + lane // MMA
    return source_window


def _weight_copies(steps):
    packed_chunks = steps * 8 // 16
    return packed_chunks


@flyc.kernel
def _project_impl(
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
    ALIGNED: fx.Constexpr,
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
    model = fx.make_view(fx.get_iter(a), fx.make_layout((MMA, MMA), (MMA, 1)))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    a_reg = thread_mma.make_fragment_A(model)
    b_reg = thread_mma.make_fragment_B(model)
    accum = thread_mma.make_fragment_C(model)
    up_accum = fx.make_fragment_like(accum)
    fp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    c_copy = fx.make_tiled_copy_C(fp32, mma).get_slice(lane)
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((MMA, MMA))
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

    def read_group(groups, scales_view, column, block, octets, codes):
        source = fx.slice(groups, (0, None, column, block))
        if fx.const_expr(WIDE):
            pieces = fx.flat_divide(source, (16,))
            destinations = fx.flat_divide(octets, (16,))
            for part in fx.range_constexpr(_weight_copies(STEPS)):
                fx.copy(
                    load_w,
                    fx.slice(pieces, (None, part)),
                    fx.slice(destinations, (None, part)),
                )
        else:
            fx.copy(load_w, source, octets)
        src = fx.slice(scales_view, (0, None, column, block))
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

    if tile < total[0]:
        expert = tiles[tile, 0]
        first = tiles[tile, 1]
        rows = tiles[tile, 2]
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        if fx.const_expr(WIDE):
            weight_rows = fx.rocdl.make_buffer_tensor(weight_rows, max_size=False)
            scale_rows = fx.rocdl.make_buffer_tensor(scale_rows, max_size=False)
        groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
        scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        column = n_base + lane % MMA
        # Repeat the final valid row in any padding lanes. Mask their stores.
        position = first + fx.min(lane % MMA, rows - 1)
        if fx.const_expr(PAIR):
            input_row = sorted_ids[position] // TOP_K
        else:
            input_row = position
        accum.fill(0)
        up_accum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for block in range(K // (MMA * STEPS * HALVES)):
            source_block = _lane_block(block, lane) if SHARED else block
            read_group(groups, scales_view, column, source_block, main, codes)
            if fx.const_expr(PAIR):
                read_group(
                    groups, scales_view, column + N, source_block, up_data, up_codes
                )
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
                    gathered = fx.make_rmem_tensor(MMA, fx.BFloat16)
                    src = fx.slice(a_groups, (0, None, input_row, stage))
                    if fx.const_expr(ALIGNED):
                        for part in fx.range_constexpr(2):
                            src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                            dst8 = fx.slice(
                                fx.flat_divide(gathered, (8,)), (None, part)
                            )
                            fx.copy(load_a, src8, dst8)
                    else:
                        fx.copy(load_a, src, gathered)
                    for j in fx.range_constexpr(MMA):
                        a_reg[j] = gathered[j]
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
def _launch_project_impl(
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
    ALIGNED: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    _project_impl(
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
        ALIGNED,
    ).launch(grid=(CAPACITY * (N // MMA), 1, 1), block=(WAVE, 1, 1), stream=stream)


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


@flyc.kernel
def _light_impl(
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
    ALIGNED: fx.Constexpr,
):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = a if ALIGNED else fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_groups = fx.flat_divide(source_a, (1, MMA))
    STEPS = 4 if K % (4 * MMA) == 0 else 1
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
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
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

    def read_group(groups, scales_view, col, block, octets, codes):
        source = fx.slice(groups, (0, None, col, block))
        fx.copy(load_w, source, octets)
        src = fx.slice(scales_view, (0, None, col, block))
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
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
        scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        rows = tiles[tile, 2]
        for row in fx.range_constexpr(BM):
            position = first + fx.min(fx.Int32(row), rows - 1)
            if fx.const_expr(PAIR):
                row_ids[row] = sorted_ids[position] // TOP_K
            else:
                row_ids[row] = position
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for chunk in range(K // (MMA * STEPS * SUB)):
            block = chunk * SUB + limb
            read_group(groups, scales_view, column, block, main, codes)
            if fx.const_expr(PAIR):
                read_group(groups, scales_view, column + N, block, up_data, up_codes)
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
                if fx.const_expr(PAIR):
                    project_group(up_data, up_codes, step, expert, up_sum)

        for row in fx.range_constexpr(BM):
            projected = combine(main_sum, row)
            other = fx.Float32(0)
            if fx.const_expr(PAIR):
                other = combine(up_sum, row)
            if (limb == 0) & (rows > row) & (requested < N):
                if fx.const_expr(PAIR):
                    gate = projected.to(fx.BFloat16).to(fx.Float32)
                    up = other.to(fx.BFloat16).to(fx.Float32)
                    output[first + row, column] = (_silu(gate) * up).to(fx.BFloat16)
                else:
                    route = sorted_ids[first + row]
                    output[route, column] = (projected * weights[route]).to(fx.BFloat16)


@flyc.jit
def _launch_light_impl(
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
    ALIGNED: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    STEPS = 4 if K % (4 * MMA) == 0 else 1
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (MMA * STEPS)
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
    _light_impl(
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
        ALIGNED,
    ).launch(
        grid=(CAPACITY * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


def _use_local_schedule(routes: int, experts: int) -> bool:
    # One thread per route and one histogram entry per expert share a workgroup.
    return routes <= MAX_LOCAL_ROUTES and experts < MAX_LOCAL_ROUTES


def _workspace_spec(shape):
    tokens, hidden, experts, intermediate, top_k = shape
    routes = tokens * top_k
    spec = [
        ("activated", (routes, intermediate), torch.bfloat16),
        ("parts", (routes, hidden), torch.bfloat16),
        ("sorted_ids", (routes,), torch.int32),
        ("tiles", (tile_capacity(routes, experts, MMA), 3), torch.int32),
        ("total", (3,), torch.int32),
        ("palette", (2 * experts, 256, 4), torch.int32),
        ("light", (min(routes, experts), 3), torch.int32),
    ]
    if not _use_local_schedule(routes, experts):
        spec.extend(
            (name, (experts,), torch.int32) for name in ("counts", "offsets", "cursors")
        )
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
    if max(R * H, R * I, H * I) >= 2**31:
        raise ValueError("Intra-expert and workspace indices must fit in signed int32")
    storage = scratch(_workspace_spec(shape), x.device, workspace, buffers)
    act, parts, ids, tiles, total, table = storage[:6]
    if table.data_ptr() % 16:
        raise ValueError("palette must be 16-byte aligned")
    capacity = tiles.shape[0]
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        light = storage[6]
        if _use_local_schedule(R, E):
            threads = WAVE * math.ceil(max(R, E) / WAVE)
            _launch_schedule_impl(
                topk_ids.view(-1), ids, tiles, light, total, R, E, MMA, threads, stream
            )
        else:
            counts, offsets, cursors = storage[7:]
            _launch_worklist_impl(
                topk_ids.view(-1),
                counts,
                offsets,
                cursors,
                ids,
                tiles,
                light,
                total,
                R,
                E,
                MMA,
                stream,
            )
        _launch_palette_impl(g1, g2, table, E, stream)
        _launch_project_impl(
            x,
            w1,
            s1,
            table[:E],
            topk_weights.view(-1),
            ids,
            tiles,
            total,
            act,
            I,
            H,
            TOP_K,
            True,
            x.data_ptr() % 16 == 0
            and w1.data_ptr() % 16 == 0
            and s1.data_ptr() % 8 == 0,
            capacity,
            stream,
        )
        _launch_project_impl(
            act,
            w2,
            s2,
            table[E:],
            topk_weights.view(-1),
            ids,
            tiles,
            total,
            parts,
            H,
            I,
            TOP_K,
            False,
            act.data_ptr() % 16 == 0
            and w2.data_ptr() % 16 == 0
            and s2.data_ptr() % 8 == 0,
            capacity,
            stream,
        )
        # The two lists own disjoint activations and route slots. Finish
        # both WMMA projections before processing the short experts.
        _launch_light_impl(
            x,
            w1,
            s1,
            table[:E],
            topk_weights.view(-1),
            ids,
            light,
            total[2:],
            act,
            I,
            H,
            TOP_K,
            True,
            x.data_ptr() % 16 == 0
            and w1.data_ptr() % 16 == 0
            and s1.data_ptr() % 4 == 0,
            light.shape[0],
            stream,
        )
        _launch_light_impl(
            act,
            w2,
            s2,
            table[E:],
            topk_weights.view(-1),
            ids,
            light,
            total[2:],
            parts,
            H,
            I,
            TOP_K,
            False,
            act.data_ptr() % 16 == 0
            and w2.data_ptr() % 16 == 0
            and s2.data_ptr() % 4 == 0,
            light.shape[0],
            stream,
        )
        _launch_moe_nvfp4(parts, topk_ids.view(-1), out, total, T, H, E, TOP_K, stream)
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
    assert not _use_dot(0) and _use_dot(DOT_LIMIT) and not _use_dot(DOT_LIMIT + 1)
    cpu = trace_inputs()
    expected = reference(*cpu)
    inputs = tuple(t.cuda() for t in cpu)
    out = torch.full_like(inputs[0], float("nan"))
    result = moe_nvfp4(*inputs, out=out)
    assert result is out
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    assert result[0, 5].item() == -1.453125

    # A nontrivial worklist includes a second tile, duplicates and masked slots.
    # Six rows for expert 0. The other experts have three rows each.
    copies = tuple(t.repeat(3, 1) if t.ndim == 2 else t for t in inputs)
    torch.testing.assert_close(
        moe_nvfp4(*copies).cpu(), expected.repeat(3, 1), rtol=0, atol=0
    )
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
