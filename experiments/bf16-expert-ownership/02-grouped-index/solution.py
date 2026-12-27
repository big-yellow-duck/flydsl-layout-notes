"""BF16 MoE · Compact the grouped projections without moving fused tasks. See README.md for the worked example."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

THREADS = 128
MMA = 16
WAVE_SIZE = 32
# Leave space between candidate workgroups in the fused grid.
SPACING = 16
FUSE_ROWS = MMA


def reference(x, w_gate_up, w_down, topk_weights, topk_ids):
    """Run the selected experts on the same five tensors as moe_bf16."""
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
    weighted = (routes * topk_weights.unsqueeze(-1)).bfloat16()
    return weighted.float().sum(dim=1).bfloat16()


def expert_example():
    x = torch.tensor([[1, 0], [0, 1]], dtype=torch.bfloat16)
    # The two routes per token from the full PyTorch example.
    ids = torch.tensor([[0, 1], [2, 1]], dtype=torch.int32)
    weights = torch.tensor([[0.7310586, 0.2689414], [0.7310586, 0.2689414]])
    gate_up = torch.tensor(
        [[[1, 0], [2, 0]], [[1, 1], [1, 1]], [[0, 1], [0, 2]]], dtype=x.dtype
    )
    down = torch.tensor([[[1], [0]], [[1], [1]], [[0], [1]]], dtype=x.dtype)
    return x, gate_up, down, weights, ids


def trace_inputs():
    x = torch.tensor([[1], [2], [3]], dtype=torch.bfloat16)
    # Zero gate for experts 1–3 makes the trace depend only on expert 0.
    gate_up = torch.tensor(
        [[[1], [2]], [[0], [3]], [[0], [4]], [[0], [5]]], dtype=x.dtype
    )
    down = torch.tensor([[[1]], [[2]], [[3]], [[4]]], dtype=x.dtype)
    ids = torch.tensor([[0, 1], [1, 0], [0, 2]], dtype=torch.int32)
    weights = torch.tensor([[0.5, 0.5], [0.25, 0.75], [0.25, 0.75]])
    return x, gate_up, down, weights, ids


def make_inputs(tokens, hidden, experts, intermediate, top_k):
    gen = torch.Generator().manual_seed(15)
    x = torch.randn(tokens, hidden, generator=gen).bfloat16()
    gate_up = (
        torch.randn(experts, 2 * intermediate, hidden, generator=gen) / hidden**0.5
    ).bfloat16()
    down = (
        torch.randn(experts, hidden, intermediate, generator=gen) / intermediate**0.5
    ).bfloat16()
    # Synthetic assignments with distinct experts in each token's slots.
    scores = torch.rand(tokens, experts, generator=gen)
    selected, ids = scores.topk(top_k, dim=1)
    weights = selected.softmax(dim=1)
    return x, gate_up, down, weights, ids.int()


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


def prepare(x, w_gate_up, w_down, topk_ids, topk_weights, out, workspace):
    operands = (
        ("x", x, torch.bfloat16, 2),
        ("w_gate_up", w_gate_up, torch.bfloat16, 3),
        ("w_down", w_down, torch.bfloat16, 3),
        ("topk_ids", topk_ids, torch.int32, 2),
        ("topk_weights", topk_weights, torch.float32, 2),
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
    experts, down_hidden, intermediate = w_down.shape
    top_k = topk_ids.shape[1]
    if min(hidden, experts, intermediate, top_k) <= 0 or top_k > experts:
        raise ValueError("Widths and top-k must be positive, with top-k <= experts")
    if down_hidden != hidden or w_gate_up.shape != (experts, 2 * intermediate, hidden):
        raise ValueError("Expert weights must have shapes [E,2I,H] and [E,H,I]")
    if topk_ids.shape != (tokens, top_k) or topk_weights.shape != topk_ids.shape:
        raise ValueError("Routing tensors must share shape [T,top_k]")
    if not torch.version.hip or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("BF16 MoE requires ROCm with autocast disabled")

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


@flyc.kernel
def _moe_bf16(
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
                contribution = contributions[route, channel].to(fx.Float32)
                total = total + contribution
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _launch_moe_bf16(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_bf16(contributions, ids, out, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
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
    grouped: fx.Tensor,
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        start = fx.Int32(0)
        first_tile = fx.Int32(0)
        # Prefix for the compact list of tiles larger than FUSE_ROWS.
        first_group = fx.Int32(0)
        for previous in range(expert):
            rows = counts[previous]
            start = start + rows
            first_tile = first_tile + fx.ceildiv(rows, BM)
            if fx.const_expr(BM > FUSE_ROWS):
                first_group = first_group + fx.ceildiv(fx.max(0, rows - FUSE_ROWS), BM)

        size = counts[expert]
        num_tiles = fx.ceildiv(size, BM)
        # Exclude the last tile when it fits in one fused batch.
        num_groups = fx.Int32(0)
        if fx.const_expr(BM > FUSE_ROWS):
            num_groups = fx.ceildiv(fx.max(0, size - FUSE_ROWS), BM)
        offsets[expert] = start
        cursors[expert] = fx.Int32(0)
        for tile in range(num_tiles):
            local_start = tile * BM
            tiles[first_tile + tile, 0] = expert
            tiles[first_tile + tile, 1] = start + local_start
            rows = fx.min(size - local_start, BM)
            tiles[first_tile + tile, 2] = rows
            tiles[first_tile + tile, 3] = first_group
            tiles[first_tile + tile, 4] = num_groups
            # Only the final tile can be short when BM > FUSE_ROWS.
            if rows > FUSE_ROWS:
                grouped_index = first_group + tile
                grouped[grouped_index] = first_tile + tile
        if expert == E - 1:
            tile_count[0] = first_tile + num_tiles
            tile_count[1] = start + size
            tile_count[2] = first_group + num_groups


@flyc.kernel
def _scatter_impl(
    ids: fx.Tensor,
    weights: fx.Tensor,
    sorted_weights: fx.Tensor,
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
            # Keep the route ID and its coefficient at the same sorted index.
            coefficient = weights[route]
            sorted_weights[position] = coefficient


@flyc.jit
def _launch_worklist(
    ids: fx.Tensor,
    weights: fx.Tensor,
    sorted_weights: fx.Tensor,
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    grouped: fx.Tensor,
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
    _index_impl(counts, offsets, cursors, tiles, grouped, tile_count, E, BM).launch(
        grid=expert_grid, block=block, stream=stream
    )
    _scatter_impl(
        ids, weights, sorted_weights, offsets, cursors, sorted_ids, R, E
    ).launch(grid=route_grid, block=block, stream=stream)


def tile_capacity(routes, experts, block_m):
    # sum(ceil(M_e/BM)) <= ceil(sum(M_e)/BM) + active_experts - 1.
    return max(0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1))


def _routing_workspace_spec(routes, experts, block_m):
    capacity = tile_capacity(routes, experts, block_m)
    # Each grouped tile contains at least 17 distinct route slots.
    grouped_capacity = max(1, min(capacity, routes // (FUSE_ROWS + 1)))
    return [
        ("counts", (experts,), torch.int32),
        ("offsets", (experts,), torch.int32),
        ("cursors", (experts,), torch.int32),
        ("sorted_ids", (routes,), torch.int32),
        ("sorted_weights", (routes,), torch.float32),
        ("tiles", (capacity, 5), torch.int32),
        ("grouped", (grouped_capacity,), torch.int32),
        ("tile_count", (3,), torch.int32),
    ]


@dataclass(frozen=True)
class Config:
    block_m: int = 16
    block_n: int = 32
    stage_k: int = 32
    prefetch: bool = True
    group_m: int = 4
    row_waves: int = 1


def _default_config(shape):
    tokens, hidden, experts, intermediate, top_k = shape
    if (hidden, experts, intermediate, top_k) != (2048, 256, 512, 8):
        return Config()
    if tokens <= 2048:
        return Config(block_m=64, block_n=32, stage_k=128, row_waves=4)
    return Config(block_m=128, block_n=64, stage_k=64, row_waves=4)


def _validate_config(config, *, pair):
    if not isinstance(config, Config):
        raise TypeError("config must be a MoE Config")
    if type(config.block_m) is not int or config.block_m not in (16, 32, 64, 128):
        raise ValueError("block_m must be 16, 32, 64 or 128")
    if type(config.block_n) is not int or config.block_n not in (16, 32, 64, 128):
        raise ValueError("block_n must be 16, 32, 64 or 128")
    if type(config.stage_k) is not int or config.stage_k not in (16, 32, 64, 128):
        raise ValueError("stage_k must be 16, 32, 64 or 128")
    if (
        not isinstance(config.prefetch, bool)
        or type(config.group_m) is not int
        or config.group_m not in (1, 2, 4)
    ):
        raise ValueError("prefetch must be a bool and group_m must be 1, 2 or 4")
    if type(config.row_waves) is not int or config.row_waves not in (1, 2, 4, 8):
        raise ValueError("row_waves must be 1, 2, 4 or 8")
    if config.block_m % (MMA * config.row_waves):
        raise ValueError("Each row wave needs a whole number of WMMA tiles")
    if config.row_waves * (config.block_n // MMA) > 32:
        raise ValueError("The workgroup exceeds 1024 threads")
    rows = config.block_m + (2 if pair else 1) * config.block_n
    if rows * (config.stage_k + 8) * 2 > 65536:
        raise ValueError("The padded tiles exceed 64 KiB of LDS")


def _copy_atom(width):
    if width == 8:
        op = fx.UniversalCopy128b()
    elif width == 4:
        op = fx.UniversalCopy64b()
    elif width == 2:
        op = fx.UniversalCopy32b()
    else:
        op = fx.UniversalCopy16b()
    return fx.make_copy_atom(op, fx.BFloat16)


def _copy_width(extent, address):
    for width in (8, 4, 2):
        if extent % width == 0 and address % (2 * width) == 0:
            return width
    return 1


def _coordinates(shape):
    """Attach an identity layout to coordinate tuples."""
    return fx.make_view(fx.make_int_tuple((0, 0)), fx.make_identity_layout(shape))


def _staging_plan(atom, thread, rows, columns, width, threads):
    """Give each lane one contiguous width-value chunk before repeating."""
    copy_threads = min(threads, rows * columns // width)
    thread_columns = min(columns // width, copy_threads)
    thread_layout = fx.make_ordered_layout(
        (copy_threads // thread_columns, thread_columns), (1, 0)
    )
    value_layout = fx.make_ordered_layout((1, width), (1, 0))
    copy_tile, copy_tv = fx.make_layout_tv(thread_layout, value_layout)
    copy = fx.make_tiled_copy(atom, copy_tv, copy_tile)
    return copy.get_slice(thread % copy_threads), thread < copy_threads


@flyc.kernel
def _fused_batch_impl(
    x: fx.Tensor,
    w_gate_up: fx.Tensor,
    w_down: fx.Tensor,
    ids: fx.Tensor,
    jobs: fx.Tensor,
    total: fx.Tensor,
    sorted_weights: fx.Tensor,
    contributions: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    WAVES: fx.Constexpr,
    WORKERS: fx.Constexpr,
):
    # 1. Expert matrices keep their stored axes. One route is a token and slot.
    token_view = fx.make_view(fx.get_iter(x), fx.make_ordered_layout((T, H), (1, 0)))
    gate_up_view = fx.make_view(
        fx.get_iter(w_gate_up), fx.make_ordered_layout((E, 2 * I, H), (2, 1, 0))
    )
    down_view = fx.make_view(
        fx.get_iter(w_down), fx.make_ordered_layout((E, H, I), (2, 1, 0))
    )
    route_layout = fx.make_ordered_layout((T, TOP_K), (1, 0))
    contribution_view = fx.make_view(
        fx.get_iter(contributions), fx.make_ordered_layout((T * TOP_K, H), (1, 0))
    )
    wave = fx.thread_idx.x // WAVE_SIZE
    lane = fx.thread_idx.x % WAVE_SIZE
    allocator = fx.SharedAllocator()
    tile_layout = fx.make_ordered_layout((MMA, MMA), (1, 0))
    a_lds = (
        allocator.allocate(fx.Array[fx.BFloat16, MMA * MMA, 16])
        .peek()
        .view(tile_layout)
    )
    b_lds = (
        allocator.allocate(fx.Array[fx.BFloat16, MMA * MMA, 16])
        .peek()
        .view(tile_layout)
    )
    compact = (
        allocator.allocate(fx.Array[fx.Int32, MMA, 16])
        .peek()
        .view(fx.make_layout(MMA, 1))
    )
    activated = (
        allocator.allocate(fx.Array[fx.BFloat16, MMA * I, 16])
        .peek()
        .view(fx.make_ordered_layout((MMA, I), (1, 0)))
    )

    # 2. Each wave owns a 16 x 16 output tile. The WMMA copy plans map
    # LDS rows and accumulator coordinates to the same 32 physical lanes.
    atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    a_reg = thread_mma.make_fragment_A(a_lds)
    b_reg = thread_mma.make_fragment_B(b_lds)
    accum = thread_mma.make_fragment_C(a_lds)
    up_accum = fx.make_fragment_like(accum)
    bf16 = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    fp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    a_copy = fx.make_tiled_copy_A(bf16, mma).get_slice(lane)
    b_copy = fx.make_tiled_copy_B(bf16, mma).get_slice(lane)
    c_copy = fx.make_tiled_copy_C(fp32, mma).get_slice(lane)
    a_source = a_copy.partition_S(a_lds)
    b_source = b_copy.partition_S(b_lds)
    a_dest = a_copy.retile(a_reg)
    b_dest = b_copy.retile(b_reg)
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((MMA, MMA))
    )
    owned = c_copy.partition_D(coordinates)
    values = c_copy.retile(accum)
    up_values = c_copy.retile(up_accum)
    ELEMENTS = fx.size(owned.layout).to_py_value()

    def act_source(act_tile):
        return a_copy.partition_S(act_tile)

    # A contiguous slice can start at an odd BF16 offset. Use scalar copies there.
    input_atom = (
        fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16) if ALIGNED else bf16
    )

    def gather(storage, matrix, base, depth, indices, count):
        if fx.const_expr(depth % MMA == 0):
            # On gfx11 both halves of a wave need the same 16 A rows.
            row = lane % MMA
            gathered = fx.make_rmem_tensor(MMA, fx.BFloat16)
            # A running batch has at least one route. Repeat the last one
            # for padding. Only rows below count may publish a result.
            source_row = fx.min(row, count - 1)
            idx = indices[source_row]
            token_idx = fx.get_scalar(fx.idx2crd(idx, route_layout)[0])
            chunks = fx.flat_divide(matrix, (1, MMA))
            src = fx.slice(chunks, (0, None, token_idx, base // MMA))
            fx.copy(input_atom, src, gathered)
            for j in fx.range_constexpr(MMA):
                a_reg[j] = gathered[j]
        else:
            for repeat in fx.range_constexpr(MMA * MMA // WAVE_SIZE):
                coord = fx.idx2crd(lane + repeat * WAVE_SIZE, tile_layout)
                r = fx.get_scalar(coord[0])
                col = fx.get_scalar(coord[1])
                storage[r, col] = fx.BFloat16(0)
                if (r < count) & (base + col < depth):
                    index = indices[r]
                    index = fx.get_scalar(fx.idx2crd(index, route_layout)[0])
                    storage[r, col] = matrix[index, base + col]

    # 3. Full weight tiles can go straight to the WMMA register layout.
    def stage_weights(b_lds, matrix, n_base, k_base, width, depth):
        if fx.const_expr(width % MMA == 0 and depth % MMA == 0):
            tiles = fx.flat_divide(matrix, (MMA, MMA))
            block = fx.slice(tiles, (None, None, n_base // MMA, k_base // MMA))
            fx.copy(bf16, b_copy.partition_S(block), b_dest)
        else:
            for repeat in fx.range_constexpr(MMA * MMA // WAVE_SIZE):
                coord = fx.idx2crd(lane + repeat * WAVE_SIZE, tile_layout)
                r = fx.get_scalar(coord[0])
                k = fx.get_scalar(coord[1])
                b_lds[r, k] = fx.BFloat16(0)
                if (n_base + r < width) & (k_base + k < depth):
                    b_lds[r, k] = matrix[n_base + r, k_base + k]
            fx.barrier()
            fx.copy(bf16, b_source, b_dest)
            fx.barrier()

    # The device supplies the live tile count. Reserve SPACING consecutive
    # task IDs per record. Only the first can own a fused 16-row batch.
    # All waves in that workgroup reuse the same activation tile in LDS.
    for task in range(fx.block_idx.x, total[0] * SPACING, WORKERS):
        job = task // SPACING
        rows = jobs[job, 2]
        fuse_tile = (task % SPACING == 0) & (rows <= FUSE_ROWS)
        if fuse_tile:
            expert = jobs[job, 0]
            first = jobs[job, 1]
            if fx.thread_idx.x < rows:
                compact[fx.thread_idx.x] = ids[first + fx.thread_idx.x]
            fx.barrier()
            # 4. Gate and up share the A fragment. Split the expert at I
            # before tiling so the two halves have independent tails.
            expert_pair = fx.slice(gate_up_view, (expert, None, None))
            halves = fx.flat_divide(expert_pair, (I, H))
            gate_matrix = fx.slice(halves, (None, None, 0, 0))
            up_matrix = fx.slice(halves, (None, None, 1, 0))
            # With many routes and wide down matrices, let one wave finish
            # gate/up. Its peers join at the barrier to split the down columns.
            gate_waves = 1 if T * TOP_K > 32 and H >= 4 * I else WAVES
            if wave < gate_waves:
                for group in range(fx.ceildiv(I, MMA * gate_waves)):
                    n_base = (group * gate_waves + wave) * MMA
                    accum.fill(0)
                    up_accum.fill(0)
                    for stage in range(fx.ceildiv(H, MMA)):
                        k_base = stage * MMA
                        gather(a_lds, token_view, k_base, H, compact, rows)
                        if fx.const_expr(H % MMA != 0):
                            fx.barrier()
                            fx.copy(bf16, a_source, a_dest)
                        stage_weights(b_lds, gate_matrix, n_base, k_base, I, H)
                        fx.gemm(atom, accum, a_reg, b_reg, accum)
                        stage_weights(b_lds, up_matrix, n_base, k_base, I, H)
                        fx.gemm(atom, up_accum, a_reg, b_reg, up_accum)

                    for element in fx.range_constexpr(ELEMENTS):
                        row = fx.get_scalar(owned[element][0])
                        channel = n_base + fx.get_scalar(owned[element][1])
                        if (row < rows) & (channel < I):
                            gate = values[element].to(fx.BFloat16).to(fx.Float32)
                            up = up_values[element].to(fx.BFloat16).to(fx.Float32)
                            activated[row, channel] = (_silu(gate) * up).to(fx.BFloat16)
            fx.barrier()
            # 5. Down reduces over all I channels. Restore the original token
            # and slot and round the weighted contribution before reduction.
            down_matrix = fx.slice(down_view, (expert, None, None))
            for group in range(fx.ceildiv(H, MMA * WAVES)):
                down_tile = group * WAVES + wave
                n_base = down_tile * MMA
                accum.fill(0)
                for stage in range(fx.ceildiv(I, MMA)):
                    k_base = stage * MMA
                    if fx.const_expr(I % MMA == 0):
                        act_tiles = fx.flat_divide(activated, (MMA, MMA))
                        act_tile = fx.slice(act_tiles, (None, None, 0, stage))
                        fx.copy(bf16, act_source(act_tile), a_dest)
                    else:
                        for repeat in fx.range_constexpr(MMA * MMA // WAVE_SIZE):
                            coord = fx.idx2crd(lane + repeat * WAVE_SIZE, tile_layout)
                            row = fx.get_scalar(coord[0])
                            k = fx.get_scalar(coord[1])
                            a_lds[row, k] = fx.BFloat16(0)
                            if (row < rows) & (k_base + k < I):
                                a_lds[row, k] = activated[row, k_base + k]
                        fx.barrier()
                        fx.copy(bf16, a_source, a_dest)
                    stage_weights(b_lds, down_matrix, n_base, k_base, H, I)
                    fx.gemm(atom, accum, a_reg, b_reg, accum)
                for element in fx.range_constexpr(ELEMENTS):
                    row = fx.get_scalar(owned[element][0])
                    channel = n_base + fx.get_scalar(owned[element][1])
                    if (row < rows) & (channel < H):
                        route = compact[row]
                        scale = sorted_weights[first + row]
                        weighted = (values[element] * scale).to(fx.BFloat16)
                        contribution_view[route, channel] = weighted
            fx.barrier()
    fx.barrier()


@flyc.jit
def _launch_fused_batch_impl(
    x: fx.Tensor,
    w_gate_up: fx.Tensor,
    w_down: fx.Tensor,
    ids: fx.Tensor,
    jobs: fx.Tensor,
    total: fx.Tensor,
    sorted_weights: fx.Tensor,
    contributions: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    WAVES: fx.Constexpr,
    WORKERS: fx.Constexpr,
    stream: fx.Stream,
):
    _fused_batch_impl(
        x,
        w_gate_up,
        w_down,
        ids,
        jobs,
        total,
        sorted_weights,
        contributions,
        T,
        H,
        I,
        E,
        TOP_K,
        ALIGNED,
        WAVES,
        WORKERS,
    ).launch(
        grid=(WORKERS, 1, 1),
        block=(WAVE_SIZE * WAVES, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _grouped_projection_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    sorted_weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    grouped: fx.Tensor,
    tile_count: fx.Tensor,
    c: fx.Tensor,
    A_ROWS: fx.Constexpr,
    K: fx.Constexpr,
    N: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    PAIR: fx.Constexpr,
    ROW_WAVES: fx.Constexpr,
    A_WIDTH: fx.Constexpr,
    B_WIDTH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    GROUP_M: fx.Constexpr,
):
    A_STRIDE = BK + 8
    B_STRIDE = BK + 8
    THREADS_PER_BLOCK = BN // MMA * 32 * ROW_WAVES

    @fx.struct
    class SharedStorage:
        a: fx.Array[fx.BFloat16, BM * A_STRIDE, 16]
        b: fx.Array[fx.BFloat16, BN * B_STRIDE, 16]

    allocator = fx.SharedAllocator()
    lds = allocator.allocate(SharedStorage).peek()
    a_lds = lds.a.view(fx.make_layout((BM, BK), (A_STRIDE, 1)))
    b_lds = lds.b.view(fx.make_layout((BN, BK), (B_STRIDE, 1)))
    if fx.const_expr(PAIR):
        b_up_lds = (
            allocator.allocate(fx.Array[fx.BFloat16, BN * B_STRIDE, 16])
            .peek()
            .view(fx.make_layout((BN, BK), (B_STRIDE, 1)))
        )

    tile = fx.block_idx.y
    column_tile = fx.block_idx.x
    thread = fx.thread_idx.x

    if fx.const_expr(GROUP_M > 1):
        flat = fx.block_idx.x
        N_TILES = fx.ceildiv(N, BN)
        tile = flat // N_TILES
    active = tile < tile_count[2]
    expert = fx.Int32(0)
    start = fx.Int32(0)
    rows = fx.Int32(0)
    if active:
        if fx.const_expr(GROUP_M > 1):
            # A contiguous run of tile IDs belongs to this expert. Swizzle
            # only within that run, using its actual final group height.
            record = grouped[tile]
            first = tiles[record, 3]
            count = tiles[record, 4]
            local = flat - first * N_TILES
            group_base = local // (GROUP_M * N_TILES) * GROUP_M
            height = fx.min(GROUP_M, count - group_base)
            in_group = local - group_base * N_TILES
            group_layout = fx.make_ordered_layout((height, N_TILES), (0, 1))
            group_coordinate = fx.idx2crd(in_group, group_layout)
            tile = first + group_base + fx.get_scalar(group_coordinate[0])
            column_tile = fx.get_scalar(group_coordinate[1])
        # Convert the swizzled compact index back to the original record.
        resolved = grouped[tile]
        expert = tiles[resolved, 0]
        start = tiles[resolved, 1]
        rows = tiles[resolved, 2]

    # Every live entry in this grid needs both projections.
    if active:
        col_base = column_tile * BN
        a_global_view = fx.make_view(
            fx.get_iter(a), fx.make_layout((A_ROWS, K), (K, 1))
        )
        PACKED_N = 2 * N if PAIR else N
        b_experts = fx.make_view(
            fx.get_iter(b),
            fx.make_layout((E, PACKED_N, K), (PACKED_N * K, K, 1)),
        )
        expert_weights = fx.slice(b_experts, (expert, None, None))
        b_projections = fx.flat_divide(expert_weights, (N, K))
        b_global_view = fx.slice(b_projections, (None, None, 0, 0))
        b_global_tiles = fx.flat_divide(b_global_view, (BN, BK))
        if fx.const_expr(PAIR):
            up_global_view = fx.slice(b_projections, (None, None, 1, 0))
            up_global_tiles = fx.flat_divide(up_global_view, (BN, BK))

        mma_atom = fx.make_mma_atom(
            fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32)
        )
        # Wave IDs increase down the row axis first, then across columns.
        wave_layout = fx.make_layout((ROW_WAVES, BN // MMA, 1), (1, ROW_WAVES, 0))
        mma = fx.make_tiled_mma(mma_atom, wave_layout)
        thread_mma = mma.thr_slice(thread)
        c_coordinates = _coordinates((BM, BN))
        # The tile model supplies shape to WMMA. Global stores follow the route mapping.
        c_tile_model = fx.make_view(fx.get_iter(c), fx.make_layout((BM, BN), (BN, 1)))
        c_accum = thread_mma.make_fragment_C(c_tile_model)
        c_accum.fill(0)
        if fx.const_expr(PAIR):
            up_accum = fx.make_fragment_like(c_accum)
            up_accum.fill(0)

        a_k_tiles = fx.flat_divide(a_lds, (BM, MMA))
        b_k_tiles = fx.flat_divide(b_lds, (BN, MMA))
        if fx.const_expr(PAIR):
            up_k_tiles = fx.flat_divide(b_up_lds, (BN, MMA))
        a_r = thread_mma.make_fragment_A(fx.slice(a_k_tiles, (None, None, 0, 0)))
        b_r = thread_mma.make_fragment_B(fx.slice(b_k_tiles, (None, None, 0, 0)))
        scalar_copy = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
        a_copy = fx.make_tiled_copy_A(scalar_copy, mma).get_slice(thread)
        b_copy = fx.make_tiled_copy_B(scalar_copy, mma).get_slice(thread)
        a_compute = a_copy.retile(a_r)
        b_compute = b_copy.retile(b_r)

        # Apply the same native copy plan to data and identity coordinates.
        a_atom = _copy_atom(A_WIDTH)
        b_atom = _copy_atom(B_WIDTH)
        a_staging_copy, a_staging_lane = _staging_plan(
            a_atom, thread, BM, BK, A_WIDTH, THREADS_PER_BLOCK
        )
        b_staging_copy, b_staging_lane = _staging_plan(
            b_atom, thread, BN, BK, B_WIDTH, THREADS_PER_BLOCK
        )
        a_lds_destination = a_staging_copy.partition_D(a_lds)
        b_lds_destination = b_staging_copy.partition_D(b_lds)
        a_coordinates = a_staging_copy.partition_D(_coordinates((BM, BK)))
        b_coordinates = b_staging_copy.partition_D(_coordinates((BN, BK)))
        a_staging_fragment = fx.make_fragment_like(a_lds_destination)
        b_staging_fragment = fx.make_fragment_like(b_lds_destination)
        if fx.const_expr(PAIR):
            up_lds_destination = b_staging_copy.partition_D(b_up_lds)
            up_staging_fragment = fx.make_fragment_like(up_lds_destination)
        else:
            up_staging_fragment = b_staging_fragment

        A_ROW_TILES = fx.size(a_coordinates.shape[1]).to_py_value()
        A_K_TILES = fx.size(a_coordinates.shape[2]).to_py_value()
        B_N_TILES = fx.size(b_coordinates.shape[1]).to_py_value()
        B_K_TILES = fx.size(b_coordinates.shape[2]).to_py_value()
        b_predicate = fx.make_rmem_tensor(
            fx.make_layout(((1, 1), B_N_TILES, B_K_TILES), ((0, 1), 1, B_N_TILES)),
            fx.Boolean,
        )
        # Keep wrappers in tuples when they are used inside K-loop callbacks.
        staging_copies = (a_staging_copy, b_staging_copy)

        # The token or activation row stays fixed while the K stage advances.
        # Clamp only this metadata read. The data load still skips padding.
        source_rows = fx.make_rmem_tensor(A_ROW_TILES, fx.Int32)
        for row_tile in fx.range_constexpr(A_ROW_TILES):
            coord = a_coordinates[0, row_tile, 0]
            logical_row = fx.get_scalar(coord[0])
            position = start + fx.min(logical_row, rows - 1)
            if fx.const_expr(PAIR):
                source_rows[row_tile] = sorted_ids[position] // TOP_K
            else:
                source_rows[row_tile] = position

        def load_stage(stage, a_fragment, b_fragment, up_fragment, b_mask):
            k_base = stage * BK
            if a_staging_lane:
                a_fragment.fill(0)
                for k_tile in fx.range_constexpr(A_K_TILES):
                    for row_tile in fx.range_constexpr(A_ROW_TILES):
                        coordinate = a_coordinates[0, row_tile, k_tile]
                        row = fx.get_scalar(coordinate[0])
                        inner = k_base + fx.get_scalar(coordinate[1])
                        if (row < rows) & (inner + A_WIDTH <= K):
                            source_row = source_rows[row_tile]
                            a_row = fx.slice(a_global_view, (source_row, None))
                            a_row_chunks = fx.flat_divide(a_row, (A_WIDTH,))
                            source = fx.slice(a_row_chunks, (None, inner // A_WIDTH))
                            target = fx.slice(a_fragment, (None, row_tile, k_tile))
                            fx.copy(a_atom, source, target)

            if b_staging_lane:
                b_block = fx.slice(b_global_tiles, (None, None, column_tile, stage))
                b_source = staging_copies[1].partition_S(b_block)
                if fx.const_expr(PAIR):
                    up_block = fx.slice(
                        up_global_tiles, (None, None, column_tile, stage)
                    )
                    up_source = staging_copies[1].partition_S(up_block)
                if fx.const_expr(K % BK == 0 and N % BN == 0):
                    fx.copy(b_atom, b_source, b_fragment)
                    if fx.const_expr(PAIR):
                        fx.copy(b_atom, up_source, up_fragment)
                else:
                    b_fragment.fill(0)
                    if fx.const_expr(PAIR):
                        up_fragment.fill(0)
                    for n_tile in fx.range_constexpr(B_N_TILES):
                        for k_tile in fx.range_constexpr(B_K_TILES):
                            coordinate = b_coordinates[0, n_tile, k_tile]
                            column = col_base + fx.get_scalar(coordinate[0])
                            inner = k_base + fx.get_scalar(coordinate[1])
                            b_mask[0, n_tile, k_tile] = (column < N) & (
                                inner + B_WIDTH <= K
                            )
                    fx.copy(b_atom, b_source, b_fragment, pred=b_mask)
                    if fx.const_expr(PAIR):
                        fx.copy(b_atom, up_source, up_fragment, pred=b_mask)

        def publish_stage():
            if a_staging_lane:
                fx.copy(a_atom, a_staging_fragment, a_lds_destination)
            if b_staging_lane:
                fx.copy(b_atom, b_staging_fragment, b_lds_destination)
                if fx.const_expr(PAIR):
                    fx.copy(b_atom, up_staging_fragment, up_lds_destination)
            fx.barrier()

        def compute_stage():
            for stage in fx.range_constexpr(BK // MMA):
                a_source = fx.slice(a_k_tiles, (None, None, 0, stage))
                b_source = fx.slice(b_k_tiles, (None, None, 0, stage))
                fx.copy(scalar_copy, a_copy.partition_S(a_source), a_compute)
                fx.copy(scalar_copy, b_copy.partition_S(b_source), b_compute)
                fx.gemm(mma_atom, c_accum, a_r, b_r, c_accum)
                if fx.const_expr(PAIR):
                    up_source = fx.slice(up_k_tiles, (None, None, 0, stage))
                    fx.copy(scalar_copy, b_copy.partition_S(up_source), b_compute)
                    fx.gemm(mma_atom, up_accum, a_r, b_r, up_accum)
            fx.barrier()

        K_STAGES = fx.ceildiv(K, BK)
        if fx.const_expr(PREFETCH):
            load_stage(
                0,
                a_staging_fragment,
                b_staging_fragment,
                up_staging_fragment,
                b_predicate,
            )
            publish_stage()
            for stage in range(1, K_STAGES):
                load_stage(
                    stage,
                    a_staging_fragment,
                    b_staging_fragment,
                    up_staging_fragment,
                    b_predicate,
                )
                compute_stage()
                publish_stage()
            compute_stage()
        else:
            for stage in range(K_STAGES):
                load_stage(
                    stage,
                    a_staging_fragment,
                    b_staging_fragment,
                    up_staging_fragment,
                    b_predicate,
                )
                publish_stage()
                compute_stage()

        c_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        c_copy = fx.make_tiled_copy_C(c_copy_atom, mma).get_slice(thread)
        local_coordinates = c_copy.partition_D(c_coordinates)
        gate_or_down = c_copy.retile(c_accum)
        if fx.const_expr(PAIR):
            up_values = c_copy.retile(up_accum)
        VALUES = fx.size(local_coordinates.layout).to_py_value()
        for slot in fx.range_constexpr(VALUES):
            coordinate = local_coordinates[slot]
            row = fx.get_scalar(coordinate[0])
            channel = col_base + fx.get_scalar(coordinate[1])
            if (row < rows) & (channel < N):
                value = gate_or_down[slot]
                if fx.const_expr(PAIR):
                    gate = value.to(fx.BFloat16).to(fx.Float32)
                    up = up_values[slot].to(fx.BFloat16).to(fx.Float32)
                    c[start + row, channel] = (_silu(gate) * up).to(fx.BFloat16)
                else:
                    route = sorted_ids[start + row]
                    # These two reads can proceed independently.
                    scale = sorted_weights[start + row]
                    weighted = (value * scale).to(fx.BFloat16)
                    c[route, channel] = weighted


@flyc.jit
def _launch_grouped_projection_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    sorted_weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    grouped: fx.Tensor,
    tile_count: fx.Tensor,
    c: fx.Tensor,
    A_ROWS: fx.Constexpr,
    K: fx.Constexpr,
    N: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    PAIR: fx.Constexpr,
    ROW_WAVES: fx.Constexpr,
    A_WIDTH: fx.Constexpr,
    B_WIDTH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    stream: fx.Stream,
):
    n_tiles = fx.ceildiv(N, BN)
    grid = (n_tiles * CAPACITY, 1, 1) if GROUP_M > 1 else (n_tiles, CAPACITY, 1)
    _grouped_projection_impl(
        a,
        b,
        sorted_weights,
        sorted_ids,
        tiles,
        grouped,
        tile_count,
        c,
        A_ROWS,
        K,
        N,
        E,
        TOP_K,
        BM,
        BN,
        BK,
        PAIR,
        ROW_WAVES,
        A_WIDTH,
        B_WIDTH,
        PREFETCH,
        GROUP_M,
    ).launch(grid=grid, block=(BN // MMA * 32 * ROW_WAVES, 1, 1), stream=stream)


def _fused_workers(experts, capacity):
    return min(capacity * SPACING, experts * SPACING + 128)


def _workspace_spec(shape, block_m=None):
    tokens, hidden, experts, intermediate, top_k = shape
    if block_m is None:
        block_m = _default_config(shape).block_m
    routes = tokens * top_k
    return [
        ("activated", (routes, intermediate), torch.bfloat16),
        ("contributions", (routes, hidden), torch.bfloat16),
        *_routing_workspace_spec(routes, experts, block_m),
    ]


def moe_bf16(
    tokens,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *,
    out=None,
    workspace=None,
    config=None,
    down_config=None,
    workers=None,
):
    """Use the live row count to choose between fused and grouped workgroups."""
    supplied_out = out is not None
    out, shape, workspace, buffers = prepare(
        tokens, w1, w2, topk_ids, topk_weights, out, workspace
    )
    config = _default_config(shape) if config is None else config
    down_config = config if down_config is None else down_config
    _validate_config(config, pair=True)
    _validate_config(down_config, pair=False)
    if config.block_m != down_config.block_m:
        raise ValueError("Both projections must share worklist block_m")
    T, H, E, I, TOP_K = shape
    if workers is not None and (
        type(workers) is not int or not 1 <= workers <= 2**31 - 1
    ):
        raise ValueError("workers must be a positive Int32")
    if not T:
        return out
    if 2 * MMA * I + 4 * MMA * MMA + 4 * MMA > 65536:
        raise ValueError("The activation tile exceeds this lesson's 64 KiB LDS budget")
    R = T * TOP_K
    spec = _workspace_spec(shape, config.block_m)
    (
        activated,
        contributions,
        counts,
        offsets,
        cursors,
        sorted_ids,
        sorted_weights,
        tiles,
        grouped,
        tile_count,
    ) = scratch(spec, tokens.device, workspace, buffers)
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(tokens.device):
        stream = fx.Stream(torch.cuda.current_stream(tokens.device))
        # Rebuild all worklist metadata on this stream on every graph replay.
        _launch_worklist(
            ids,
            weights,
            sorted_weights,
            counts,
            offsets,
            cursors,
            sorted_ids,
            tiles,
            grouped,
            tile_count,
            R,
            E,
            config.block_m,
            stream,
        )

        def project(a, b, c, k, n, cfg, pair):
            _launch_grouped_projection_impl(
                a,
                b,
                sorted_weights,
                sorted_ids,
                tiles,
                grouped,
                tile_count,
                c,
                a.shape[0],
                k,
                n,
                E,
                TOP_K,
                cfg.block_m,
                cfg.block_n,
                cfg.stage_k,
                grouped.shape[0],
                pair,
                cfg.row_waves,
                _copy_width(k, a.data_ptr()),
                _copy_width(k, b.data_ptr()),
                cfg.prefetch,
                cfg.group_m,
                stream,
            )

        # A matrix tail uses one wave so no two waves write the same
        # staging buffer. The Qwen4 dimensions always use two waves.
        waves = 2 if H % (MMA * 2) == 0 and I % (MMA * 2) == 0 else 1
        if workers is None:
            workers = _fused_workers(E, tiles.shape[0])
        _launch_fused_batch_impl(
            tokens,
            w1,
            w2,
            sorted_ids,
            tiles,
            tile_count,
            sorted_weights,
            contributions,
            T,
            H,
            I,
            E,
            TOP_K,
            tokens.data_ptr() % 16 == 0,
            waves,
            workers,
            stream,
        )
        project(tokens, w1, activated, H, I, config, True)
        project(activated, w2, contributions, I, H, down_config, False)
        _launch_moe_bf16(contributions, ids, out, T, H, E, TOP_K, stream)
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out


def _row_example():
    # Every token gives the same answer, regardless of the atomic scatter order.
    x = torch.zeros(70, 256, dtype=torch.bfloat16)
    x[:, 0] = 2
    w1 = torch.zeros(2, 128, 256, dtype=x.dtype)
    w1[0, 0, 0] = 1
    w1[0, 64, 0] = 2
    w2 = torch.zeros(2, 256, 64, dtype=x.dtype)
    w2[0, 83, 0] = 1
    weights = torch.tensor([[0.75, 0.25]]).repeat(70, 1)
    ids = torch.tensor([[0, 1]], dtype=torch.int32).repeat(70, 1)
    return x, w1, w2, weights, ids


def solve():
    for inputs in (
        expert_example(),
        make_inputs(0, 19, 4, 23, 2),
        make_inputs(1, 19, 4, 23, 1),
        make_inputs(3, 48, 16, 32, 8),
        make_inputs(17, 31, 5, 37, 3),
        make_inputs(79, 127, 7, 65, 4),
    ):
        args = tuple(t.cuda() for t in inputs)
        x = args[0]
        storage = torch.full(
            (x.numel() + 16,), float("nan"), dtype=x.dtype, device=x.device
        )
        out = storage[: x.numel()].view_as(x)
        assert moe_bf16(*args, out=out) is out
        torch.testing.assert_close(out, reference(*args), atol=0.008, rtol=0.018)
        assert torch.isnan(storage[-16:]).all()

    trace = tuple(t.cuda() for t in trace_inputs())
    expected = torch.tensor([0.73046875, 5.28125, 4.28125], dtype=torch.bfloat16)
    torch.testing.assert_close(moe_bf16(*trace).cpu().flatten(), expected)
    trace[-1][0, 0] = -1
    trace[-1][0, 1] = trace[2].shape[0]
    expected[0] = 0
    torch.testing.assert_close(moe_bf16(*trace).cpu().flatten(), expected)

    # Follow sorted row 50 in the first tile for expert 0. The actual token
    # at that position depends on the order of the scatter atomics.
    example = tuple(t.cuda() for t in _row_example())
    cfg = Config(block_m=64, block_n=32, stage_k=128, row_waves=4)
    shape = (70, 256, 2, 64, 2)
    workspace = {
        name: torch.empty(dims, device="cuda", dtype=dtype)
        for name, dims, dtype in _workspace_spec(shape, cfg.block_m)
    }
    workspace["activated"].fill_(float("nan"))
    workspace["contributions"].fill_(float("nan"))
    result = moe_bf16(*example, workspace=workspace, config=cfg)
    torch.testing.assert_close(result, reference(*example))
    route = int(workspace["sorted_ids"][50])
    assert route % 2 == 0 and 0 <= route < 140
    assert workspace["sorted_weights"][50].item() == 0.75
    torch.testing.assert_close(
        workspace["sorted_weights"],
        example[-2].flatten()[workspace["sorted_ids"].long()],
        rtol=0,
        atol=0,
    )
    assert workspace["activated"][50, 0].item() == 7.03125
    assert workspace["contributions"][route, 83].item() == 5.28125
    assert workspace["contributions"].dtype == torch.bfloat16
    assert torch.all(result[:, 83] == 5.28125)
    assert workspace["tile_count"].tolist() == [4, 140, 2]
    assert workspace["tiles"][:, 2].tolist() == [64, 6, 64, 6]
    assert workspace["grouped"][:2].tolist() == [0, 2]
    # Grouped index 1 resolves record 2. Check its first row, with
    # 70 tokens for expert 0 and 70 for expert 1.
    record = int(workspace["grouped"][1])
    assert workspace["tiles"][record].tolist() == [1, 70, 64, 1, 1]

    # Worklist rows 64..69 are a six-row tail. Fused workgroups keep
    # their activations in LDS and leave those global rows untouched.
    tail_route = int(workspace["sorted_ids"][69])
    assert tail_route % 2 == 0 and 0 <= tail_route < 140
    assert workspace["tiles"][1, :3].tolist() == [0, 64, 6]
    assert workspace["activated"][64:70].isnan().all()
    assert workspace["activated"][134:140].isnan().all()
    assert workspace["contributions"][tail_route, 83].item() == 5.28125
    for workers in (1, 3, 4, 19):
        torch.testing.assert_close(
            moe_bf16(*example, workers=workers, config=cfg), result
        )
    for bad in (0, -1, True):
        try:
            moe_bf16(*example, workers=bad, config=cfg)
        except ValueError:
            continue
        raise AssertionError("Invalid worker count accepted")

    # A 16-row tile is fused. Adding just one row switches the whole tile.
    for length in (16, 17):
        boundary = tuple(t.cuda() for t in make_inputs(length, 256, 2, 64, 1))
        boundary[-1].zero_()
        workspace["activated"].fill_(float("nan"))
        boundary_out = moe_bf16(
            *boundary,
            config=cfg,
            workspace={"activated": workspace["activated"][:length]},
        )
        torch.testing.assert_close(
            boundary_out, reference(*boundary), atol=0.008, rtol=0.018
        )
        unused = workspace["activated"][:length].isnan()
        if length == 16:
            assert unused.all()
        else:
            assert not unused.any()

    # Change coefficients in place while keeping IDs and storage fixed.
    example[-2][:, 0] = torch.linspace(0.125, 0.875, 70, device="cuda")
    result2 = moe_bf16(*example, workspace=workspace, config=cfg)
    torch.testing.assert_close(result2, reference(*example))
    torch.testing.assert_close(
        workspace["sorted_weights"],
        example[-2].flatten()[workspace["sorted_ids"].long()],
        rtol=0,
        atol=0,
    )
    # Two row fragments per wave, an expert spanning several tiles, an
    # empty expert, repeated choices, invalid IDs and a misaligned token base.
    busy = tuple(t.cuda() for t in make_inputs(259, 129, 5, 67, 3))
    shifted = torch.empty(busy[0].numel() + 1, device="cuda", dtype=busy[0].dtype)
    busy = (shifted[1:].view_as(busy[0]).copy_(busy[0]), *busy[1:])
    busy[-1][:] = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int32)
    busy[-1][::3, 1] = -1
    busy[-1][-1] = 5
    expected = reference(*busy)
    for cfg in (
        Config(128, 64, 64, row_waves=4),
        Config(64, 32, 32, prefetch=False, group_m=1, row_waves=2),
    ):
        torch.testing.assert_close(
            moe_bf16(*busy, config=cfg), expected, atol=0.008, rtol=0.018
        )

    for bad in (
        Config(row_waves=2),
        Config(row_waves=True),
        Config(row_waves=3),
        Config(128, 128, 128, row_waves=4),
        Config(128, 128, 32, row_waves=8),
    ):
        try:
            moe_bf16(*example, config=bad)
        except ValueError:
            continue
        raise AssertionError("Invalid configuration accepted")
    torch.cuda.synchronize()
    return {
        "grouped_row": 50,
        "fused_row": 69,
        "fused_task": SPACING,
        "grouped_records": [0, 2],
        "tile_rows": [64, 6, 64, 6],
        "column_83": result[0, 83].item(),
    }


if __name__ == "__main__":
    try:
        checkpoint = solve()
    except NotImplementedError as error:
        print(f"Practice not finished: {error}")
        raise SystemExit(1) from None
    print(f"Exercise passed: {checkpoint}")
