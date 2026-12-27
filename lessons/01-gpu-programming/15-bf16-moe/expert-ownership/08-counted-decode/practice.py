"""BF16 MoE · schedule live row batches across expert boundaries."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm, rocdl

THREADS = 32
CHANNELS_PER_THREAD = 4
BLOCK_H = THREADS * CHANNELS_PER_THREAD
MMA = 16
WINDOW = 256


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
def _schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
):
    # One workgroup sees all routes in a short Qwen4 step. Use the
    # workgroup-local histogram to give each route a unique row.
    tid = fx.thread_idx.x
    wave = tid // THREADS
    lane = tid % THREADS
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

    # Low 16 bits count rows. High bits count batches. The same prefix
    # sum locates the first route and the first job for each expert.
    # At most 1,024 routes enter the scan, so the halves cannot overlap.
    size = fx.Int32(0)
    count = fx.Int32(0)
    inclusive = fx.Int32(0)
    if tid < 256:
        size = hist[tid]
        count = fx.ceildiv(size, BM)
        inclusive = count * 65536 + size
        for j in fx.range_constexpr(5):
            delta = 1 << j
            other = fx.shuffle_up(inclusive, delta, THREADS)
            if lane >= delta:
                inclusive = inclusive + other
        if lane == THREADS - 1:
            ends[wave] = inclusive
    fx.barrier()
    if tid < 256:
        end = inclusive
        for previous in range(wave):
            end = end + ends[previous]
        first_row = end % 65536 - size
        first_tile = end // 65536 - count
        hist[tid] = first_row
        for batch in range(count):
            tiles[first_tile + batch, 0] = tid
            tiles[first_tile + batch, 1] = first_row + batch * BM
            tiles[first_tile + batch, 2] = fx.min(BM, size - batch * BM)
        if tid == 255:
            total[0] = first_tile + count
    fx.barrier()
    if (index >= 0) & (index < E):
        sorted_ids[hist[index] + rank] = tid


@flyc.jit
def _launch_schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
    stream: fx.Stream,
):
    _schedule_impl(ids, sorted_ids, tiles, total, R, E, BM).launch(
        grid=(1, 1, 1), block=(THREAD_COUNT, 1, 1), stream=stream
    )


def _routing_workspace_spec(routes, experts, block_m):
    # Each nonempty expert can contribute one partial final batch.
    capacity = max(
        0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1)
    )
    return [
        ("sorted_ids", (routes,), torch.int32),
        ("tiles", (capacity, 3), torch.int32),
        ("tile_count", (1,), torch.int32),
    ]


@flyc.kernel
def _moe_bf16(
    x: fx.Tensor,
    w_gate_up: fx.Tensor,
    w_down: fx.Tensor,
    ids: fx.Tensor,
    jobs: fx.Tensor,
    total: fx.Tensor,
    weights: fx.Tensor,
    contributions: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    WAVES: fx.Constexpr,
    WORKERS: fx.Constexpr,
    LOCAL: fx.Constexpr,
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
        fx.get_iter(contributions), fx.make_ordered_layout((T, TOP_K, H), (2, 1, 0))
    )
    wave = fx.thread_idx.x // THREADS
    lane = fx.thread_idx.x % THREADS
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
    CAPACITY = (WINDOW + 1) * WORKERS if LOCAL else MMA
    compact = (
        allocator.allocate(fx.Array[fx.Int32, CAPACITY + 1, 16])
        .peek()
        .view(fx.make_layout(CAPACITY + 1, 1))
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

    def gather(storage, matrix, base, depth, indices, first, count):
        if fx.const_expr(depth % MMA == 0):
            # On gfx11 both halves of a wave need the same 16 A rows.
            row = lane % MMA
            gathered = fx.make_rmem_tensor(MMA, fx.BFloat16)
            # A running batch has at least one route. Repeat the last one
            # for padding. Only rows below count may publish a result.
            source_row = fx.min(row, count - 1)
            idx = indices[first + source_row]
            token_idx = fx.get_scalar(fx.idx2crd(idx, route_layout)[0])
            chunks = fx.flat_divide(matrix, (1, MMA))
            src = fx.slice(chunks, (0, None, token_idx, base // MMA))
            fx.copy(input_atom, src, gathered)
            for j in fx.range_constexpr(MMA):
                a_reg[j] = gathered[j]
        else:
            for repeat in fx.range_constexpr(MMA * MMA // THREADS):
                coord = fx.idx2crd(lane + repeat * THREADS, tile_layout)
                r = fx.get_scalar(coord[0])
                col = fx.get_scalar(coord[1])
                storage[r, col] = fx.BFloat16(0)
                if (r < count) & (base + col < depth):
                    index = indices[first + r]
                    index = fx.get_scalar(fx.idx2crd(index, route_layout)[0])
                    storage[r, col] = matrix[index, base + col]

    # 3. Full weight tiles can go straight to the WMMA register layout.
    def stage_weights(b_lds, matrix, n_base, k_base, width, depth):
        if fx.const_expr(width % MMA == 0 and depth % MMA == 0):
            tiles = fx.flat_divide(matrix, (MMA, MMA))
            block = fx.slice(tiles, (None, None, n_base // MMA, k_base // MMA))
            fx.copy(bf16, b_copy.partition_S(block), b_dest)
        else:
            for repeat in fx.range_constexpr(MMA * MMA // THREADS):
                coord = fx.idx2crd(lane + repeat * THREADS, tile_layout)
                r = fx.get_scalar(coord[0])
                k = fx.get_scalar(coord[1])
                b_lds[r, k] = fx.BFloat16(0)
                if (n_base + r < width) & (k_base + k < depth):
                    b_lds[r, k] = matrix[n_base + r, k_base + k]
            fx.barrier()
            fx.copy(bf16, b_source, b_dest)
            fx.barrier()

    # Both schedules distribute nonempty batches in the same way.
    if fx.const_expr(LOCAL):
        # Each group rebuilds the same small list in LDS. Each wave
        # counts one expert. Interleave IDs so a burst of nearby IDs
        # can use different teams.
        windows = fx.ceildiv(T * TOP_K, WINDOW)
        team = fx.block_idx.x // (windows * WORKERS)
        worker = fx.block_idx.x % WORKERS
        begin = (fx.block_idx.x // WORKERS % windows) * WINDOW
        end = fx.min(T * TOP_K, begin + WINDOW)
        if wave < WORKERS:
            mine = team + wave * (fx.ceildiv(E, WORKERS))
            count = fx.Int32(0)
            for step in range(WINDOW // THREADS):
                candidate = begin + step * THREADS + lane
                coords = fx.idx2crd(fx.min(T * TOP_K - 1, candidate), route_layout)
                token = fx.get_scalar(coords[0])
                slot = fx.get_scalar(coords[1])
                valid = (mine < E) & (candidate < end) & (ids[token, slot] == mine)
                mask = fx.rocdl.ballot(fx.Int32.ir_type, fx.Boolean(valid).ir_value())
                before = fx.Int32(
                    fx.rocdl.mbcnt_lo(fx.Int32.ir_type, mask, fx.Int32(0).ir_value())
                )
                if valid:
                    compact[wave * WINDOW + count + before] = candidate
                count = count + fx.Int32(llvm.intr_ctpop(mask))
            if lane == 0:
                compact[WORKERS * WINDOW + wave] = count
        fx.barrier()
        cuts = []
        counts = []
        live = fx.Int32(0)
        for p in fx.range_constexpr(WORKERS):
            cuts.append(live)
            size = compact[WORKERS * WINDOW + p]
            counts.append(size)
            # TODO 1. Fill in live. See the lesson README.
            live = None
            if live is None:
                raise NotImplementedError("Fill in live.")
        stop = live
        stride = WORKERS
    else:
        # The live task count is produced on device by _schedule_impl. All waves
        # use the same route batch and reuse the same activation tile in LDS.
        worker = fx.block_idx.x
        live = total[0]
        stride = fx.max(1, fx.min(live, WORKERS))
        # On gfx1151 two nearly full passes help in this measured range.
        # Higher block IDs skip the projection.
        # Six extra workers in the first pass shorten the second.
        if (live >= 141) & (live <= 184):
            stride = fx.min(WORKERS, fx.ceildiv(live, 2) + 6)
        stop = fx.Int32(0)
        if worker < stride:
            stop = live
            # Separate the start of long, memory-intensive projections.
            # Offsets are uniform across a workgroup and only paid once.
            phase = worker % 64
            if (live >= 100) & (live <= 140):
                phase = worker % 48
            if fx.const_expr(I >= 512 and H >= 2048):
                for tick in range(phase * 8):
                    rocdl.s_sleep(15)

    for task in range(worker, stop, stride):
        if fx.const_expr(LOCAL):
            sub = fx.Int32(0)
            batch = task
            size = counts[0]
            for j in fx.range_constexpr(1, WORKERS):
                if task >= cuts[j]:
                    sub = fx.Int32(j)
                    # TODO 2. Fill in batch. See the lesson README.
                    batch = None
                    if batch is None:
                        raise NotImplementedError("Fill in batch.")
                    size = counts[j]
            expert = team + sub * (fx.ceildiv(E, WORKERS))
            start = sub * WINDOW + batch * MMA
            rows = fx.min(MMA, size - batch * MMA)
        else:
            expert = jobs[task, 0]
            first = jobs[task, 1]
            rows = jobs[task, 2]
            if fx.thread_idx.x < rows:
                compact[fx.thread_idx.x] = ids[first + fx.thread_idx.x]
            fx.barrier()
            start = fx.Int32(0)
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
                    gather(a_lds, token_view, k_base, H, compact, start, rows)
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
                    for repeat in fx.range_constexpr(MMA * MMA // THREADS):
                        coord = fx.idx2crd(lane + repeat * THREADS, tile_layout)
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
                    route = compact[start + row]
                    coords = fx.idx2crd(route, route_layout)
                    token = fx.get_scalar(coords[0])
                    slot = fx.get_scalar(coords[1])
                    weighted = (values[element] * weights[token, slot]).to(fx.BFloat16)
                    contribution_view[token, slot, channel] = weighted.to(fx.Float32)
        fx.barrier()
    fx.barrier()


@flyc.jit
def _launch_moe_bf16(
    x: fx.Tensor,
    w_gate_up: fx.Tensor,
    w_down: fx.Tensor,
    ids: fx.Tensor,
    jobs: fx.Tensor,
    total: fx.Tensor,
    weights: fx.Tensor,
    contributions: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    WAVES: fx.Constexpr,
    WORKERS: fx.Constexpr,
    LOCAL: fx.Constexpr,
    stream: fx.Stream,
):
    grid = WORKERS
    if fx.const_expr(LOCAL):
        grid = fx.ceildiv(E, WORKERS) * fx.ceildiv(T * TOP_K, WINDOW) * WORKERS
    _moe_bf16(
        x,
        w_gate_up,
        w_down,
        ids,
        jobs,
        total,
        weights,
        contributions,
        T,
        H,
        I,
        E,
        TOP_K,
        ALIGNED,
        WAVES,
        WORKERS,
        LOCAL,
    ).launch(
        grid=(grid, 1, 1),
        block=(THREADS * WAVES, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _combine_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    # Keep the slot axis on the inputs. Only the output drops it.
    contributions_global_view = fx.make_view(
        fx.get_iter(contributions), fx.make_ordered_layout((T, TOP_K, H), (2, 1, 0))
    )
    ids_global_view = fx.make_view(
        fx.get_iter(ids), fx.make_ordered_layout((T, TOP_K), (1, 0))
    )
    out_global_view = fx.make_view(
        fx.get_iter(out), fx.make_ordered_layout((T, H), (1, 0))
    )

    # With H=2048, block 18 combines token 1, hidden tile 2 (sixteen tiles per token).
    blocks_per_token = fx.ceildiv(H, BLOCK_H)
    block_layout = fx.make_ordered_layout((T, blocks_per_token), (1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    token = fx.get_scalar(block_coords[0])
    tile = fx.get_scalar(block_coords[1])

    contribution_tiles = fx.flat_divide(contributions_global_view, (1, TOP_K, BLOCK_H))
    ids_block_tiles = fx.flat_divide(ids_global_view, (1, TOP_K))
    out_block_tiles = fx.flat_divide(out_global_view, (1, BLOCK_H))

    block_contributions = fx.slice(contribution_tiles, (0, None, None, token, 0, tile))
    block_ids = fx.slice(ids_block_tiles, (0, None, token, 0))
    block_out = fx.slice(out_block_tiles, (None, None, token, tile))

    # In tile 2, thread 3 reads channels 268..271 from each valid slot.
    contribution_thread_tiles = fx.flat_divide(
        block_contributions, (TOP_K, CHANNELS_PER_THREAD)
    )
    out_thread_tiles = fx.flat_divide(block_out, (1, CHANNELS_PER_THREAD))
    thread_contributions = fx.slice(
        contribution_thread_tiles, (None, None, 0, fx.thread_idx.x)
    )
    thread_out = fx.slice(out_thread_tiles, (None, None, 0, fx.thread_idx.x))

    channel_layout = fx.make_ordered_layout(
        (blocks_per_token, THREADS, CHANNELS_PER_THREAD), (2, 1, 0)
    )
    first_channel = fx.get_scalar(
        fx.crd2idx((tile, fx.thread_idx.x, 0), channel_layout)
    )
    if first_channel < H:
        # The FP32 slot load and BF16 output store share a (1, 4) layout.
        id_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
        fp32_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        bf16_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
        copy_threads = fx.make_layout((1, 1), (1, 1))
        row_values = fx.make_ordered_layout((1, CHANNELS_PER_THREAD), (1, 0))
        row_tile, row_tv = fx.make_layout_tv(copy_threads, row_values)
        contribution_plan = fx.make_tiled_copy(fp32_atom, row_tv, row_tile)
        out_plan = fx.make_tiled_copy(bf16_atom, row_tv, row_tile)
        contribution_copy = contribution_plan.get_slice(0)
        out_copy = out_plan.get_slice(0)

        valid = fx.make_rmem_tensor(
            fx.make_layout(((1, CHANNELS_PER_THREAD), 1, 1), ((0, 1), 0, 0)),
            fx.Boolean,
        )
        for j in fx.range_constexpr(CHANNELS_PER_THREAD):
            valid[j, 0, 0] = first_channel + j < H

        id_tiles = fx.flat_divide(block_ids, (1,))
        slot_tiles = fx.flat_divide(thread_contributions, (1, CHANNELS_PER_THREAD))
        id_reg = fx.make_rmem_tensor(1, fx.Int32)
        contribution_reg = fx.make_rmem_tensor(row_values, fx.Float32)
        contribution_dest = contribution_copy.partition_D(contribution_reg)

        def slot_source(slot):
            slot_row = fx.slice(slot_tiles, (None, None, slot, 0))
            return contribution_copy.partition_S(slot_row)

        total = fx.make_rmem_tensor(row_values, fx.Float32)
        total.fill(0)

        # Invalid slots have no down result. Check the ID before loading the row.
        for slot in fx.range_constexpr(TOP_K):
            id_source = fx.slice(id_tiles, (None, slot))
            fx.copy(id_atom, id_source, id_reg)
            expert = id_reg[0]
            if (expert >= 0) & (expert < E):
                contribution_source = slot_source(slot)
                fx.copy(fp32_atom, contribution_source, contribution_dest, pred=valid)
                for j in fx.range_constexpr(CHANNELS_PER_THREAD):
                    total[0, j] = total[0, j] + contribution_reg[0, j]

        out_reg = fx.make_rmem_tensor(row_values, fx.BFloat16)
        for j in fx.range_constexpr(CHANNELS_PER_THREAD):
            out_reg[0, j] = total[0, j].to(fx.BFloat16)
        out_source = out_copy.partition_S(out_reg)
        out_dest = out_copy.partition_D(thread_out)
        fx.copy(bf16_atom, out_source, out_dest, pred=valid)


@flyc.jit
def _launch_combine_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _combine_impl(contributions, ids, out, T, H, E, TOP_K).launch(
        grid=(T * fx.ceildiv(H, BLOCK_H), 1, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


def _rows(tokens, top_k):
    return 1 if tokens == 1 else 8 if tokens * top_k <= 128 else MMA


def _local(shape):
    # Keep tiny expert sets in LDS. A larger set can build the complete
    # list once when all its routes fit in a single workgroup.
    t, _, e, _, k = shape
    return e <= 32 or e > 256 or t * k > 1024


def _workspace_spec(shape):
    tokens, hidden, experts, _, top_k = shape
    spec = [("contributions", (tokens, top_k, hidden), torch.float32)]
    if not _local(shape):
        spec.extend(
            _routing_workspace_spec(tokens * top_k, experts, _rows(tokens, top_k))
        )
    return spec


def _schedule(shape, waves):
    tokens, hidden, _, intermediate, top_k = shape
    routes = tokens * top_k
    # A partial tile uses a single pair of LDS staging buffers. Only one
    # wave can write those buffers, so use one wave for any matrix tail.
    if waves is None:
        waves = 4 if routes <= 32 or shape[2] <= 32 else 2
        while waves > 1 and (hidden % (MMA * waves) or intermediate % (MMA * waves)):
            waves //= 2
    if type(waves) is not int or waves not in (1, 2, 4):
        raise ValueError("waves must be 1, 2 or 4")
    if waves > 1 and (hidden % (MMA * waves) or intermediate % (MMA * waves)):
        raise ValueError("Multiple waves require H and I divisible by 16 * waves")

    return waves


def moe_bf16(
    tokens,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *,
    out=None,
    workspace=None,
    waves=None,
    workers=320,
):
    """Distribute nonempty batches across workers in a captured graph.

    workers caps the number of workgroups sharing one list. In the LDS
    path each worker also needs one wave to count its expert.
    """
    supplied_out = out is not None
    out, shape, workspace, buffers = prepare(
        tokens, w1, w2, topk_ids, topk_weights, out, workspace
    )
    T, H, E, I, TOP_K = shape
    waves = _schedule(shape, waves)
    local = _local(shape)
    if type(workers) is not int or not 1 <= workers <= 2**31 - 1:
        raise ValueError("workers must be a positive Int32")
    if T == 0:
        return out
    if local:
        workers = min(workers, waves)
    capacity = (WINDOW + 1) * workers if local else MMA
    if 2 * MMA * I + 4 * MMA * MMA + 4 * (capacity + 1) > 65536:
        raise ValueError("The activation tile exceeds this lesson's 64 KiB LDS budget")
    storage = scratch(_workspace_spec(shape), tokens.device, workspace, buffers)
    contributions = storage[0]
    with torch.cuda.device(tokens.device):
        stream = fx.Stream(torch.cuda.current_stream(tokens.device))
        if local:
            # The LDS specialization reads the original [token, slot] IDs.
            # Its compile-time branch removes both worklist arguments.
            ids = jobs = total = topk_ids
        else:
            ids, jobs, total = storage[1:]
            _launch_schedule_impl(
                topk_ids.view(-1),
                ids,
                jobs,
                total,
                T * TOP_K,
                E,
                _rows(T, TOP_K),
                max(256, THREADS * math.ceil(T * TOP_K / THREADS)),
                stream,
            )
        _launch_moe_bf16(
            tokens,
            w1,
            w2,
            ids,
            jobs,
            total,
            topk_weights,
            contributions,
            T,
            H,
            I,
            E,
            TOP_K,
            tokens.data_ptr() % 16 == 0,
            waves,
            workers,
            local,
            stream,
        )
        _launch_combine_impl(contributions, topk_ids, out, T, H, E, TOP_K, stream)
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out


def _column_example():
    # Embed trace_inputs() in a full WMMA problem. Only down channel 83 is live.
    x, pair, down, weights, ids = trace_inputs()
    tokens = x.new_zeros(3, 128)
    w1 = x.new_zeros(4, 128, 128)
    w2 = x.new_zeros(4, 128, 64)
    tokens[:, 0] = x[:, 0]
    w1[:, 0, 0] = pair[:, 0, 0]
    w1[:, 64, 0] = pair[:, 1, 0]
    w2[:, 83, 0] = down[:, 0, 0]
    return tokens, w1, w2, weights, ids


def _worker_example():
    # Sixteen batches, split across four workers. Token 160 is the
    # first row of expert 2's second batch, task 10 for worker 2.
    x = torch.zeros(256, 128, dtype=torch.bfloat16)
    pair = x.new_zeros(4, 128, 128)
    down = x.new_zeros(4, 128, 64)
    x[160, 0] = 1
    pair[2, 0, 0] = 1
    pair[2, 64, 0] = 2
    down[2, 83, 0] = 1
    counts = torch.tensor([128, 16, 48, 64])
    ids = torch.arange(4, dtype=torch.int32).repeat_interleave(counts)
    return x, pair, down, torch.ones(256, 1), ids.view(256, 1)


def solve():
    example = tuple(t.cuda() for t in _worker_example())
    answer = moe_bf16(*example)
    torch.testing.assert_close(answer, reference(*example))
    assert answer[160, 83].item() == 1.4609375
    assert answer.count_nonzero().item() == 1

    cases = [
        expert_example(),
        make_inputs(0, 19, 4, 23, 2),
        make_inputs(1, 19, 4, 23, 1),
        make_inputs(3, 48, 16, 32, 8),
        make_inputs(17, 64, 5, 32, 3),
        make_inputs(17, 31, 5, 37, 3),
        make_inputs(79, 127, 7, 65, 4),
    ]
    launches = (moe_bf16,)
    for index, inputs in enumerate(cases):
        expert_inputs = tuple(tensor.cuda() for tensor in inputs)
        expected = reference(*expert_inputs)
        x = expert_inputs[0]
        output_storage = torch.full(
            (x.numel() + 16,), float("nan"), device=x.device, dtype=x.dtype
        )
        out = output_storage[: x.numel()].view_as(x)
        for launch in launches:
            assert launch(*expert_inputs, out=out) is out
            torch.testing.assert_close(out, expected, atol=0.008, rtol=0.018)
            assert torch.isnan(output_storage[-16:]).all()
        if index == 0:
            example_output = out.clone()

    trace = tuple(tensor.cuda() for tensor in trace_inputs())
    invalid_ids = trace[-1].clone()
    invalid_ids[0, 0] = -1
    invalid_ids[0, 1] = trace[2].shape[0]
    dtype = trace[0].dtype
    trace_expected = torch.tensor([0.73046875, 5.28125, 4.28125], dtype=dtype)
    invalid_expected = trace_expected.clone()
    invalid_expected[0] = 0
    routed = example_output.cpu()
    torch.testing.assert_close(
        routed,
        torch.tensor([[1.265625, 0.1962890625], [0.1962890625, 1.265625]], dtype=dtype),
    )
    for launch in launches:
        contributions = torch.full(
            (3, 2, 1), float("nan"), device=trace[0].device, dtype=torch.float32
        )
        result = (
            launch(*trace, workspace={"contributions": contributions}).cpu().view(-1)
        )
        assert contributions[1, 1, 0].item() == 5.28125
        torch.testing.assert_close(result, trace_expected)
        result = launch(*trace[:-1], invalid_ids).cpu().view(-1)
        torch.testing.assert_close(result, invalid_expected)

    # Four waves split eight down tiles. Group 1, wave 1 owns tile 5.
    columns = tuple(t.cuda() for t in _column_example())
    expected = reference(*columns)
    torch.testing.assert_close(expected[:, 83].cpu(), trace_expected)
    for waves in (1, 2, 4):
        result = moe_bf16(*columns, waves=waves)
        torch.testing.assert_close(result, expected)
    for bad in (0, 3, True):
        try:
            moe_bf16(*columns, waves=bad)
        except ValueError:
            continue
        raise AssertionError("Invalid wave count accepted")

    # Multiple 16-row batches, duplicate choices, invalid IDs
    # and a single gate wave followed by four down waves.
    busy = tuple(t.cuda() for t in make_inputs(67, 256, 4, 64, 3))
    busy[-1][:] = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int32)
    busy[-1][::5, 1] = -1
    busy[-1][-1] = 4
    torch.testing.assert_close(
        moe_bf16(*busy), reference(*busy), atol=0.008, rtol=0.018
    )

    # Expert 0 gets 132 rows. The second expert gets another 52.
    # Thirteen nonempty tasks include a partial last round.
    totals = torch.bincount(
        busy[-1][(busy[-1] >= 0) & (busy[-1] < 4)].long(), minlength=4
    )
    assert totals.tolist() == [132, 52, 0, 0]
    for workers in (1, 3, 4, 17):
        torch.testing.assert_close(
            moe_bf16(*busy, workers=workers), reference(*busy), atol=0.008, rtol=0.018
        )
    busy[-1].zero_()
    torch.testing.assert_close(
        moe_bf16(*busy, workers=4), reference(*busy), atol=0.008, rtol=0.018
    )
    single = tuple(t.cuda() for t in make_inputs(1, 64, 8, 64, 8))
    single[-1].zero_()
    torch.testing.assert_close(
        moe_bf16(*single, workers=1), reference(*single), atol=0.008, rtol=0.018
    )
    for bad in (0, -1, True):
        try:
            moe_bf16(*single, workers=bad)
        except ValueError:
            continue
        raise AssertionError("Invalid worker count accepted")

    aligned = tuple(t.cuda() for t in make_inputs(4, 32, 4, 16, 2))
    shifted = torch.empty(aligned[0].numel() + 1, device="cuda", dtype=torch.bfloat16)
    x_shifted = shifted[1:].view_as(aligned[0]).copy_(aligned[0])
    torch.testing.assert_close(
        moe_bf16(x_shifted, *aligned[1:]), reference(*aligned), atol=0.008, rtol=0.018
    )

    # Check a partial expert wave, invalid IDs and a short worker pool.
    for t in (1, 17, 128):
        big = tuple(tensor.cuda() for tensor in make_inputs(t, 64, 71, 64, 8))
        big[-1][0] = 5
        big[-1][-1, -1] = 71
        expected_big = reference(*big)
        for limit in (3, 320):
            torch.testing.assert_close(
                moe_bf16(*big, workers=limit), expected_big, atol=0.008, rtol=0.018
            )
    # Partial WMMA dimensions use the single-wave staging buffers.
    skew = tuple(t.cuda() for t in make_inputs(67, 33, 4, 17, 3))
    skew[-1][:] = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(
        moe_bf16(*skew), reference(*skew), atol=0.008, rtol=0.018
    )
    torch.cuda.synchronize()
    return {
        "task_10": answer[160, 83].item(),
        "example_output": routed.tolist(),
        "column_83": expected[:, 83].tolist(),
    }


if __name__ == "__main__":
    try:
        checkpoint = solve()
    except NotImplementedError as error:
        print(f"Practice not finished: {error}")
        raise SystemExit(1) from None
    print(f"Exercise passed: {checkpoint}")
