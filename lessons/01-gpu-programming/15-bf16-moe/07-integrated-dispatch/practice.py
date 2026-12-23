"""BF16 MoE · choose the graph before capture, assign rows on every replay."""

import math
from dataclasses import dataclass
from enum import Enum

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm, rocdl

MMA = 16
WAVE_SIZE = 32
THREADS = 128
CHANNELS_PER_THREAD = 4
BLOCK_H = WAVE_SIZE * CHANNELS_PER_THREAD
WINDOW = 256
SPACING = 16
FUSE_ROWS = MMA


class Config(Enum):
    """One preset per measured implementation. Values identify their lessons."""

    COUNTED = "expert-ownership/08"
    MIXED = "prefil/medium/01"
    SORTED = "prefil/04"
    VALID = "prefil/05"


QWEN = (2048, 256, 512, 8)


def _check_shape(tokens, hidden, experts, intermediate, top_k):
    if any(type(n) is not int for n in (tokens, hidden, experts, intermediate, top_k)):
        raise TypeError("Expected integer dimensions (T, H, E, I, S)")
    if tokens < 0 or min(hidden, experts, intermediate, top_k) < 1 or top_k > experts:
        raise ValueError("Use T >= 0, positive widths and 1 <= S <= E")


def select_config(tokens, hidden=2048, experts=256, intermediate=512, top_k=8):
    """Choose a graph from the tensor dimensions, before expanding the slots."""
    _check_shape(tokens, hidden, experts, intermediate, top_k)

    # The grouped crossover measurements apply to this model shape.
    # TODO 1. Fill in use_counted. See the lesson README.
    use_counted = None
    if use_counted is None:
        raise NotImplementedError("Fill in use_counted.")
    if use_counted:
        return Config.COUNTED
    if tokens <= 512:
        return Config.MIXED
    if tokens < 1024:
        return Config.SORTED
    return Config.VALID


def _resolve(shape, config):
    if config is None:
        return select_config(*shape)
    _check_shape(*shape)
    if not isinstance(config, Config):
        raise TypeError("Pass a Config member or omit config for automatic dispatch")
    return config


@dataclass(frozen=True)
class _Tile:
    block_m: int = 16
    block_n: int = 32
    stage_k: int = 32
    prefetch: bool = True
    group_m: int = 4
    row_waves: int = 1


def _projection_tile(shape):
    tokens, hidden, experts, intermediate, top_k = shape
    if (hidden, experts, intermediate, top_k) != QWEN:
        return _Tile()
    if tokens <= 2048:
        return _Tile(block_m=64, block_n=32, stage_k=128, row_waves=4)
    return _Tile(block_m=128, block_n=64, stage_k=64, row_waves=4)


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
    valid = (topk_ids >= 0) & (topk_ids < experts)
    weights = torch.where(valid, topk_weights, 0.0)
    weighted = (routes * weights.unsqueeze(-1)).bfloat16()
    return weighted.float().sum(dim=1).bfloat16()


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


def _rows(tokens, top_k):
    return 1 if tokens == 1 else 8 if tokens * top_k <= 128 else MMA


def _local(shape):
    # Keep tiny expert sets in LDS. A larger set can build the complete
    # list once when all its routes fit in a single workgroup.
    t, _, e, _, k = shape
    return e <= 32 or e > 256 or t * k > 1024


def _counted_waves(shape):
    tokens, hidden, experts, intermediate, top_k = shape
    waves = 4 if tokens * top_k <= 32 or experts <= 32 else 2
    # For tails, only one wave may write the shared staging buffers.
    while waves > 1 and (hidden % (MMA * waves) or intermediate % (MMA * waves)):
        waves //= 2
    return waves


def _decode_workspace(routes, experts, block_m):
    # Each nonempty expert can contribute one partial final batch.
    capacity = max(
        0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1)
    )
    return [
        ("sorted_ids", (routes,), torch.int32),
        ("tiles", (capacity, 3), torch.int32),
        ("tile_count", (1,), torch.int32),
    ]


def _counted_spec(shape):
    tokens, hidden, experts, _, top_k = shape
    spec = [("contributions", (tokens, top_k, hidden), torch.float32)]
    if not _local(shape):
        spec.extend(_decode_workspace(tokens * top_k, experts, _rows(tokens, top_k)))
    return spec


def tile_capacity(routes, experts, block_m):
    # sum(ceil(M_e/BM)) <= ceil(sum(M_e)/BM) + active_experts - 1.
    return max(0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1))


def _routing_workspace_spec(routes, experts, block_m):
    capacity = tile_capacity(routes, experts, block_m)
    return [
        ("counts", (experts,), torch.int32),
        ("offsets", (experts,), torch.int32),
        ("cursors", (experts,), torch.int32),
        ("sorted_ids", (routes,), torch.int32),
        ("sorted_weights", (routes,), torch.float32),
        ("tiles", (capacity, 5), torch.int32),
        ("tile_count", (2,), torch.int32),
    ]


def _workspace_spec(shape, config=None):
    """Use (T,H,E,I,S) and the same preset as moe_bf16 for graph allocation."""
    config = _resolve(shape, config)
    tokens, hidden, experts, intermediate, top_k = shape
    if not tokens:
        return []
    if config is Config.COUNTED:
        return _counted_spec(shape)
    routes = tokens * top_k
    block_m = _projection_tile(shape).block_m
    return [
        ("activated", (routes, intermediate), torch.bfloat16),
        ("contributions", (routes, hidden), torch.bfloat16),
        *_routing_workspace_spec(routes, experts, block_m),
    ]


def moe_bf16(
    tokens, w1, w2, topk_weights, topk_ids, *, out=None, workspace=None, config=None
):
    """Run the five-tensor routed SwiGLU operation on the current ROCm stream.

    Omit config to select from (T,H,E,I,S), or pin one Config before capture.
    For a preallocated workspace, use _workspace_spec(shape, config).
    """
    supplied_out = out is not None
    out, shape, workspace, buffers = prepare(
        tokens, w1, w2, topk_ids, topk_weights, out, workspace
    )
    preset = _resolve(shape, config)
    t, h, _, i, k = shape
    if not t:
        return out
    if max(t * k * h, t * k * i, w1.numel(), w2.numel()) >= 2**31:
        raise ValueError("The lesson uses signed 32-bit element indices")
    if preset in (Config.COUNTED, Config.MIXED):
        capacity = MMA
        if preset is Config.COUNTED and _local(shape):
            capacity = (WINDOW + 1) * _counted_waves(shape)
        if 2 * MMA * i + 4 * MMA * MMA + 4 * (capacity + 1) > 65536:
            raise ValueError("The fused activation exceeds the 64 KiB LDS budget")
    storage = scratch(_workspace_spec(shape, preset), tokens.device, workspace, buffers)
    with torch.cuda.device(tokens.device):
        stream = fx.Stream(torch.cuda.current_stream(tokens.device))
        if preset is Config.COUNTED:
            _counted(
                tokens, w1, w2, topk_weights, topk_ids, out, shape, storage, stream
            )
        else:
            _grouped(
                tokens,
                w1,
                w2,
                topk_weights,
                topk_ids,
                out,
                shape,
                storage,
                preset,
                stream,
            )
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out


def _counted(tokens, w1, w2, weights, topk_ids, out, shape, storage, stream):
    T, H, E, I, TOP_K = shape
    local = _local(shape)
    waves = _counted_waves(shape)
    workers = waves if local else 320
    contributions = storage[0]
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
            max(256, WAVE_SIZE * math.ceil(T * TOP_K / WAVE_SIZE)),
            stream,
        )
    _launch_moe_bf16(
        tokens,
        w1,
        w2,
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
        tokens.data_ptr() % 16 == 0,
        waves,
        workers,
        local,
        stream,
    )
    _launch_combine_impl(contributions, topk_ids, out, T, H, E, TOP_K, stream)


def _grouped(
    tokens, w1, w2, topk_weights, topk_ids, out, shape, storage, preset, stream
):
    T, H, E, I, TOP_K = shape
    R = T * TOP_K
    config = _projection_tile(shape)
    mixed = preset is Config.MIXED
    (
        activated,
        contributions,
        counts,
        offsets,
        cursors,
        sorted_ids,
        sorted_weights,
        tiles,
        tile_count,
    ) = storage
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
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
        tile_count,
        R,
        E,
        config.block_m,
        stream,
    )

    def project(a, b, c, k, n, pair):
        _launch_grouped_projection_impl(
            a,
            b,
            sorted_weights,
            sorted_ids,
            tiles,
            tile_count,
            c,
            a.shape[0],
            k,
            n,
            E,
            TOP_K,
            config.block_m,
            config.block_n,
            config.stage_k,
            tiles.shape[0],
            pair,
            config.row_waves,
            _copy_width(k, a.data_ptr()),
            _copy_width(k, b.data_ptr()),
            config.prefetch,
            config.group_m,
            mixed,
            stream,
        )

    if mixed:
        # A matrix tail uses one wave so no two waves write the same
        # staging buffer. The Qwen4 dimensions always use two waves.
        waves = 2 if H % (MMA * 2) == 0 and I % (MMA * 2) == 0 else 1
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
    project(tokens, w1, activated, H, I, True)
    project(activated, w2, contributions, I, H, False)
    _launch_reduce_impl(
        contributions,
        ids,
        out,
        tile_count,
        T,
        H,
        E,
        TOP_K,
        preset is Config.VALID,
        stream,
    )


# Counted decode. Each workgroup consumes live expert batches.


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
    wave = tid // WAVE_SIZE
    lane = tid % WAVE_SIZE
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
            other = fx.shuffle_up(inclusive, delta, WAVE_SIZE)
            if lane >= delta:
                inclusive = inclusive + other
        if lane == WAVE_SIZE - 1:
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
            for repeat in fx.range_constexpr(MMA * MMA // WAVE_SIZE):
                coord = fx.idx2crd(lane + repeat * WAVE_SIZE, tile_layout)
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
            for step in range(WINDOW // WAVE_SIZE):
                candidate = begin + step * WAVE_SIZE + lane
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
            live = live + fx.ceildiv(size, MMA)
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
                    batch = task - cuts[j]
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
        block=(WAVE_SIZE * WAVES, 1, 1),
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
        (blocks_per_token, WAVE_SIZE, CHANNELS_PER_THREAD), (2, 1, 0)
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
        block=(WAVE_SIZE, 1, 1),
        stream=stream,
    )


# Sorted paths. Mixed and long calls use the same compact route order.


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
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        start = fx.Int32(0)
        first_tile = fx.Int32(0)
        for previous in range(expert):
            rows = counts[previous]
            start = start + rows
            first_tile = first_tile + fx.ceildiv(rows, BM)

        size = counts[expert]
        num_tiles = fx.ceildiv(size, BM)
        offsets[expert] = start
        cursors[expert] = fx.Int32(0)
        for tile in range(num_tiles):
            local_start = tile * BM
            tiles[first_tile + tile, 0] = expert
            tiles[first_tile + tile, 1] = start + local_start
            tiles[first_tile + tile, 2] = fx.min(size - local_start, BM)
            tiles[first_tile + tile, 3] = first_tile
            tiles[first_tile + tile, 4] = num_tiles
        if expert == E - 1:
            tile_count[0] = first_tile + num_tiles
            tile_count[1] = start + size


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
    _index_impl(counts, offsets, cursors, tiles, tile_count, E, BM).launch(
        grid=expert_grid, block=block, stream=stream
    )
    _scatter_impl(
        ids, weights, sorted_weights, offsets, cursors, sorted_ids, R, E
    ).launch(grid=route_grid, block=block, stream=stream)


def _fused_workers(experts, capacity):
    return min(capacity * SPACING, experts * SPACING + 128)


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
def _grouped_projection_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    sorted_weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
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
    MIXED: fx.Constexpr,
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
    active = tile < tile_count[0]
    expert = fx.Int32(0)
    start = fx.Int32(0)
    rows = fx.Int32(0)
    if active:
        if fx.const_expr(GROUP_M > 1):
            # A contiguous run of tile IDs belongs to this expert. Swizzle
            # only within that run, using its actual final group height.
            first = tiles[tile, 3]
            count = tiles[tile, 4]
            local = flat - first * N_TILES
            group_base = local // (GROUP_M * N_TILES) * GROUP_M
            height = fx.min(GROUP_M, count - group_base)
            in_group = local - group_base * N_TILES
            group_layout = fx.make_ordered_layout((height, N_TILES), (0, 1))
            group_coordinate = fx.idx2crd(in_group, group_layout)
            tile = first + group_base + fx.get_scalar(group_coordinate[0])
            column_tile = fx.get_scalar(group_coordinate[1])
        expert = tiles[tile, 0]
        start = tiles[tile, 1]
        rows = tiles[tile, 2]

    if fx.const_expr(MIXED):
        # Use the permuted tile's live row count. Its short rows are
        # handled entirely in LDS by the separate fused grid.
        active = active & (rows > FUSE_ROWS)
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
    MIXED: fx.Constexpr,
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
        MIXED,
    ).launch(grid=grid, block=(BN // MMA * 32 * ROW_WAVES, 1, 1), stream=stream)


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
def _reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    CHECK_COUNT: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, THREADS)
    if channel < H:
        total = fx.Float32(0)
        # A full worklist proves that down wrote every route. This test
        # is uniform for the whole grid and uses the current replay's count.
        all_valid = fx.Boolean(False)
        if fx.const_expr(CHECK_COUNT):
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
def _launch_reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    CHECK_COUNT: fx.Constexpr,
    stream: fx.Stream,
):
    _reduce_impl(
        contributions, ids, out, tile_count, T, H, E, TOP_K, CHECK_COUNT
    ).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


def solve():
    # The reference trace is small enough to verify by hand. Pin each
    # schedule on the same three tokens, including both prefill reducers.
    assert select_config(0) is Config.COUNTED
    assert select_config(128) is Config.COUNTED
    assert select_config(129) is select_config(512) is Config.MIXED
    assert select_config(513) is select_config(1023) is Config.SORTED
    assert select_config(1024) is Config.VALID
    assert select_config(513, 1, 4, 1, 2) is Config.COUNTED
    assert _projection_tile((2048, *QWEN)).block_m == 64
    assert _projection_tile((2049, *QWEN)).block_m == 128
    cpu = trace_inputs()
    expected = reference(*cpu)
    inputs = tuple(t.cuda() for t in cpu)
    out = torch.empty_like(inputs[0])
    shape = (3, 1, 4, 1, 2)
    workspace = {
        key: torch.empty(size, dtype=dtype, device="cuda")
        for key, size, dtype in _workspace_spec(shape, Config.VALID)
    }
    for config in (None, *Config):
        out.fill_(float("nan"))
        scratch_space = workspace if config is Config.VALID else None
        actual = moe_bf16(*inputs, out=out, workspace=scratch_space, config=config)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert out[1, 0].item() == 5.28125

    # Change a slot while reusing the valid-count graph's storage.
    inputs[-1][1, 1] = -1
    workspace["contributions"].fill_(float("nan"))
    masked = moe_bf16(*inputs, workspace=workspace, config=Config.VALID)
    torch.testing.assert_close(masked, reference(*inputs), rtol=0, atol=0)
    assert workspace["tile_count"][1].item() == 5
    assert masked[1, 0].item() == 0
    torch.cuda.synchronize()
    return f"out[1, 0] = {out[1, 0].item()}, masked = {masked[1, 0].item()}"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as exc:
        raise SystemExit(f"Practice not finished: {exc}") from None
