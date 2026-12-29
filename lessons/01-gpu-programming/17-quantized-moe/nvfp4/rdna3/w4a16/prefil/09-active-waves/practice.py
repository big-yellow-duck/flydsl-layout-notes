"""NVFP4 MoE · skip gate math in waves beyond the live rows."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

WAVE = 32
MAX_LOCAL_ROUTES = 1024
THREADS = 128
MMA = 16
BLOCK = 64
GATE_M = 96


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


def _projection_rows(pair):
    tile_rows = GATE_M if pair else BLOCK
    return tile_rows


def _pack_counts(size, down, gate):
    packed_counts = size + down * 2048 + gate * 2097152
    return packed_counts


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
        count = fx.ceildiv(size, BM)
        inclusive = _pack_counts(size, count, fx.ceildiv(size, GATE_M))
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
        ng = fx.ceildiv(size, GATE_M)
        base = end // 2097152 - ng
        for j in range(ng):
            gate_tiles[base + j, 0] = tid
            gate_tiles[base + j, 1] = first_row + j * GATE_M
            gate_tiles[base + j, 2] = fx.min(GATE_M, size - j * GATE_M)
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
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
    stream: fx.Stream,
):
    _schedule_impl(ids, sorted_ids, tiles, gate_tiles, total, R, E, BM).launch(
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
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        start = fx.Int32(0)
        first_tile = fx.Int32(0)
        gate_base = fx.Int32(0)
        for previous in range(expert):
            rows = counts[previous]
            start = start + rows
            first_tile = first_tile + fx.ceildiv(rows, BM)
            gate_base = gate_base + fx.ceildiv(rows, GATE_M)

        size = counts[expert]
        num_tiles = fx.ceildiv(size, BM)
        ng = fx.ceildiv(size, GATE_M)
        for j in range(ng):
            gate_tiles[gate_base + j, 0] = expert
            gate_tiles[gate_base + j, 1] = start + j * GATE_M
            gate_tiles[gate_base + j, 2] = fx.min(size - j * GATE_M, GATE_M)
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
            tile_count[2] = gate_base + ng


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
    _index_impl(counts, offsets, cursors, tiles, gate_tiles, tile_count, E, BM).launch(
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


def _row_in_stage(thread, iteration, threads, steps):
    stage_row = thread // steps + iteration * (threads // steps)
    return stage_row


def _palette_word(item, q):
    palette_slot = item * 4 + q
    return palette_slot


def _active_wave(first, rows):
    # TODO 1. Fill in run_wave. See the lesson README.
    run_wave = None
    if run_wave is None:
        raise NotImplementedError("Fill in run_wave.")
    return run_wave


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
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    # Stage one block of the packed checkpoint at a time.
    BM, BN, BK = _projection_rows(PAIR), BLOCK, BLOCK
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

    def load_chunk(groups, scale_rows, stage):
        for plane in fx.range_constexpr(REPS):
            for j in fx.range_constexpr(B_LOADS):
                offset = n_base + _row_in_stage(tid, j, NT, STEPS)
                if fx.const_expr(N % BN != 0):
                    offset = fx.min(offset, N - 1)
                col = plane * N + offset
                idx = plane * B_LOADS + j
                source = fx.slice(groups, (0, None, col, stage))
                fx.copy(load_w, source, fx.slice(b_dst, (None, idx)))
                keys[idx] = scale_rows[col, stage]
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

    def fetch(groups, scale_rows, block):
        stage = block * STEPS + chunk
        if fx.const_expr(K % BK == 0):
            load_chunk(groups, scale_rows, stage)
        else:
            # A partial K stage still has to reach both workgroup barriers.
            a_buffer.fill(0)
            b_buffer.fill(0)
            keys.fill(0)
            if stage < K // MMA:
                load_chunk(groups, scale_rows, stage)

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
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8))
        fetch(groups, scale_rows, 0)
        lookup(expert)
        # The next fetch uses private registers. Neither barrier has to
        # wait for unrelated global traffic to retire.
        for block in range(fx.ceildiv(K, BK) - 1):
            sync()
            stage_values()
            sync()
            fetch(groups, scale_rows, block + 1)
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
    ).launch(
        grid=(CAPACITY * fx.ceildiv(N, BLOCK), 1, 1), block=(128, 1, 1), stream=stream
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
        ("tiles", (tile_capacity(routes, experts, BLOCK), 3), torch.int32),
        ("total", (3,), torch.int32),
        ("gate_tiles", (tile_capacity(routes, experts, GATE_M), 3), torch.int32),
        ("palette", (2 * experts, 256, 4), torch.int32),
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
    act, parts, ids, tiles, total, gate_tiles, table = storage[:7]
    if table.data_ptr() % 16:
        raise ValueError("palette must be 16-byte aligned")
    capacity = tiles.shape[0]
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        if _use_local_schedule(R, E):
            threads = WAVE * math.ceil(max(R, E) / WAVE)
            _launch_schedule_impl(
                topk_ids.view(-1),
                ids,
                tiles,
                gate_tiles,
                total,
                R,
                E,
                BLOCK,
                threads,
                stream,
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
                gate_tiles,
                total,
                R,
                E,
                BLOCK,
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
            gate_tiles,
            total[2:],
            act,
            I,
            H,
            TOP_K,
            True,
            x.data_ptr() % 16 == 0
            and w1.data_ptr() % 16 == 0
            and s1.data_ptr() % 2 == 0,
            gate_tiles.shape[0],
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
            and s2.data_ptr() % 2 == 0,
            capacity,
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
    assert _row_in_stage(14, 0, 128, 4) == 3 and _row_in_stage(14, 1, 128, 4) == 35
    assert _palette_word(3, 2) == 14 and _palette_word(0, 0) == 0
    assert _projection_rows(True) == 96 and _projection_rows(False) == 64
    assert _active_wave(0, 1) and not _active_wave(48, 48) and _active_wave(48, 49)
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
    many = tuple(t.repeat((35, 1)) if t.ndim == 2 else t for t in inputs)
    expanded = moe_nvfp4(*many)
    torch.testing.assert_close(expanded.cpu(), expected.repeat(35, 1), rtol=0, atol=0)
    longer = tuple(t.repeat(65, 1) if t.ndim == 2 else t for t in inputs)
    torch.testing.assert_close(
        moe_nvfp4(*longer).cpu(), expected.repeat(65, 1), rtol=0, atol=0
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
