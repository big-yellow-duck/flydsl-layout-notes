"""Fuse BF16 MoE activation and routing weights into projection epilogues."""

import math
from dataclasses import dataclass
from functools import partial

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

THREADS = 128
MMA = 16
WAVE = 32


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
    ATOMIC: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, THREADS)
    if channel < H:
        if fx.const_expr(ATOMIC):
            total = contributions[token, channel]
        else:
            total = fx.Float32(0)
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                expert = ids[route]
                if (expert >= 0) & (expert < E):
                    # TODO 1: Load the preweighted contribution for this route and channel.
                    value = None
                    if value is None:
                        raise NotImplementedError(
                            "Load the preweighted contribution for this route and channel."
                        )
                    total = total + value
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
    ATOMIC: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_bf16(contributions, ids, out, T, H, E, TOP_K, ATOMIC).launch(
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
            sorted_ids[offsets[expert] + ordinal] = route


@flyc.jit
def _launch_worklist(
    ids: fx.Tensor,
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
    _scatter_impl(ids, offsets, cursors, sorted_ids, R, E).launch(
        grid=route_grid, block=block, stream=stream
    )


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
        ("tiles", (capacity, 5), torch.int32),
        ("tile_count", (2,), torch.int32),
    ]


@dataclass(frozen=True)
class Config:
    block_m: int = 16
    block_n: int = 32
    stage_k: int = 32
    prefetch: bool = False
    group_m: int = 1


def _validate_config(config):
    if not isinstance(config, Config):
        raise TypeError("config must be a MoE Config")
    if config.block_m not in (16, 32) or config.block_n not in (16, 32, 64):
        raise ValueError("block_m must be 16 or 32, block_n must be 16, 32 or 64")
    if config.stage_k not in (16, 32, 64):
        raise ValueError("stage_k must be 16, 32 or 64")
    if not isinstance(config.prefetch, bool) or config.group_m not in (1, 2, 4):
        raise ValueError("prefetch must be a bool and group_m must be 1, 2 or 4")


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
    ids: fx.Tensor,
    weights: fx.Tensor,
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
    MODE: fx.Constexpr,
    DIRECT: fx.Constexpr,
    A_WIDTH: fx.Constexpr,
    B_WIDTH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    GROUP_M: fx.Constexpr,
):
    PAIR = MODE in ("pair", "silu")
    A_STRIDE = BK + 8
    B_STRIDE = BK + 8
    THREADS_PER_BLOCK = BN // MMA * 32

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

    if fx.const_expr(DIRECT):
        expert = ids[tile]
        start = tile
        rows = fx.Int32(1)
        active = (expert >= 0) & (expert < E)
    else:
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
        mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, BN // MMA, 1), (1, 1, 0)))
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
                            source_row = start + row
                            if fx.const_expr(PAIR):
                                if fx.const_expr(DIRECT):
                                    source_row = tile // TOP_K
                                else:
                                    source_row = sorted_ids[source_row] // TOP_K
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
                if fx.const_expr(MODE == "pair"):
                    c[start + row, channel] = value.to(fx.BFloat16)
                    c[start + row, N + channel] = up_values[slot].to(fx.BFloat16)
                elif fx.const_expr(MODE == "silu"):
                    gate = value.to(fx.BFloat16).to(fx.Float32)
                    up = up_values[slot].to(fx.BFloat16).to(fx.Float32)
                    c[start + row, channel] = (_silu(gate) * up).to(fx.BFloat16)
                else:
                    if fx.const_expr(DIRECT):
                        route = tile
                    else:
                        route = sorted_ids[start + row]
                    if fx.const_expr(MODE == "weighted_down" or MODE == "atomic_down"):
                        weighted = (value * weights[route]).to(fx.BFloat16)
                        value = weighted.to(fx.Float32)
                    if fx.const_expr(MODE == "atomic_down"):
                        token = route // TOP_K
                        token_output = fx.slice(c, (token, None))
                        fx.atomic_add(
                            fx.get_iter(token_output) + channel,
                            value,
                            syncscope=fx.rocdl.SyncScope.Agent,
                        )
                    else:
                        c[route, channel] = value


@flyc.jit
def _launch_grouped_projection_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    ids: fx.Tensor,
    weights: fx.Tensor,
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
    MODE: fx.Constexpr,
    DIRECT: fx.Constexpr,
    A_WIDTH: fx.Constexpr,
    B_WIDTH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    stream: fx.Stream,
):
    n_tiles = fx.ceildiv(N, BN)
    grid = (
        (n_tiles * CAPACITY, 1, 1)
        if GROUP_M > 1 and not DIRECT
        else (n_tiles, CAPACITY, 1)
    )
    _grouped_projection_impl(
        a,
        b,
        ids,
        weights,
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
        MODE,
        DIRECT,
        A_WIDTH,
        B_WIDTH,
        PREFETCH,
        GROUP_M,
    ).launch(grid=grid, block=(BN // MMA * 32, 1, 1), stream=stream)


def _grouped_workspace_spec(shape, block_m, *, direct=False, atomic=False):
    tokens, hidden, experts, intermediate, top_k = shape
    routes = tokens * top_k
    spec = [
        ("activated", (routes, intermediate), torch.bfloat16),
        ("contributions", (tokens if atomic else routes, hidden), torch.float32),
    ]
    if not direct:
        spec.extend(_routing_workspace_spec(routes, experts, block_m))
    return spec


def _grouped_pipeline(
    x,
    w_gate_up,
    w_down,
    topk_ids,
    topk_weights,
    shape,
    workspace,
    buffers,
    gate_config,
    down_config,
    *,
    direct,
    atomic,
    finish,
):
    tokens, hidden, experts, intermediate, top_k = shape
    routes = tokens * top_k
    spec = _grouped_workspace_spec(
        shape, gate_config.block_m, direct=direct, atomic=atomic
    )
    storage = dict(
        zip(
            (name for name, _, _ in spec),
            scratch(spec, x.device, workspace, buffers),
        )
    )
    activated = storage["activated"]
    contributions = storage["contributions"]
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        if direct:
            # These parameters are eliminated in the direct specialization.
            sorted_ids, tiles, tile_count = ids, topk_ids, ids
            capacity = routes
        else:
            sorted_ids, tiles, tile_count = (
                storage[name] for name in ("sorted_ids", "tiles", "tile_count")
            )
            capacity = tiles.shape[0]
            _launch_worklist(
                ids,
                storage["counts"],
                storage["offsets"],
                storage["cursors"],
                sorted_ids,
                tiles,
                tile_count,
                routes,
                experts,
                gate_config.block_m,
                stream,
            )
        if atomic:
            contributions.zero_()

        def project(a, b, c, k, n, config, mode):
            _launch_grouped_projection_impl(
                a,
                b,
                ids,
                weights,
                sorted_ids,
                tiles,
                tile_count,
                c,
                a.shape[0],
                k,
                n,
                experts,
                top_k,
                config.block_m,
                config.block_n,
                config.stage_k,
                capacity,
                mode,
                direct,
                _copy_width(k, a.data_ptr()),
                _copy_width(k, b.data_ptr()),
                config.prefetch,
                config.group_m,
                stream,
            )

        project(x, w_gate_up, activated, hidden, intermediate, gate_config, "silu")

        down_mode = "atomic_down" if atomic else "weighted_down"
        project(
            activated,
            w_down,
            contributions,
            intermediate,
            hidden,
            down_config,
            down_mode,
        )
        finish(contributions, stream)


@flyc.kernel
def _gemv_projection_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    ids: fx.Tensor,
    weights: fx.Tensor,
    c: fx.Tensor,
    R: fx.Constexpr,
    K: fx.Constexpr,
    N: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    GATE_UP: fx.Constexpr,
    ATOMIC: fx.Constexpr,
    K_LANES: fx.Constexpr,
):
    WAVES = THREADS // WAVE
    COLUMNS = WAVE // K_LANES
    thread_layout = fx.make_ordered_layout((WAVES, K_LANES, COLUMNS), (2, 1, 0))
    thread_coordinate = fx.idx2crd(fx.thread_idx.x, thread_layout)
    wave = fx.get_scalar(thread_coordinate[0])
    k_lane = fx.get_scalar(thread_coordinate[1])
    wave_column = fx.get_scalar(thread_coordinate[2])
    column_layout = fx.make_ordered_layout((WAVES, COLUMNS), (1, 0))
    local_column = fx.get_scalar(fx.crd2idx((wave, wave_column), column_layout))
    route = fx.block_idx.y
    channel = fx.block_idx.x * WAVES * COLUMNS + local_column
    expert = ids[route]

    if (expert >= 0) & (expert < E):
        if fx.const_expr(GATE_UP):
            row = route // TOP_K
        else:
            row = route
        A_ROWS = R // TOP_K if GATE_UP else R
        B_COLUMNS = 2 * N if GATE_UP else N
        a_global_view = fx.make_view(
            fx.get_iter(a), fx.make_layout((A_ROWS, K), (K, 1))
        )
        a_row = fx.slice(a_global_view, (row, None))
        a_k_tiles = fx.flat_divide(a_row, (K_LANES,))
        b_global_view = fx.make_view(
            fx.get_iter(b),
            fx.make_layout((E, B_COLUMNS, K), (B_COLUMNS * K, K, 1)),
        )
        expert_weights = fx.slice(b_global_view, (expert, None, None))
        b_k_tiles = fx.flat_divide(expert_weights, (B_COLUMNS, K_LANES))
        total = fx.Float32(0)
        up = fx.Float32(0)
        if channel < N:
            for step in range(fx.ceildiv(K, K_LANES)):
                k = step * K_LANES + k_lane
                if k < K:
                    value = a_k_tiles[k_lane, step].to(fx.Float32)
                    total = total + value * b_k_tiles[channel, k_lane, 0, step].to(
                        fx.Float32
                    )
                    if fx.const_expr(GATE_UP):
                        up = up + value * b_k_tiles[N + channel, k_lane, 0, step].to(
                            fx.Float32
                        )

        # All lanes in the wave participate, including lanes at the N tail.
        for step in fx.range_constexpr(3):
            if fx.const_expr((1 << step) < K_LANES):
                distance = COLUMNS << step
                total = total + fx.shuffle_xor(total, distance, WAVE)
                if fx.const_expr(GATE_UP):
                    up = up + fx.shuffle_xor(up, distance, WAVE)
        if (channel < N) & (k_lane == 0):
            if fx.const_expr(GATE_UP):
                gate = total.to(fx.BFloat16).to(fx.Float32)
                up = up.to(fx.BFloat16).to(fx.Float32)
                c[route, channel] = (_silu(gate) * up).to(fx.BFloat16)
            else:
                weighted = (total * weights[route]).to(fx.BFloat16)
                value = weighted.to(fx.Float32)
                if fx.const_expr(ATOMIC):
                    token_output = fx.slice(c, (route // TOP_K, None))
                    fx.atomic_add(
                        fx.get_iter(token_output) + channel,
                        value,
                        syncscope=fx.rocdl.SyncScope.Agent,
                    )
                else:
                    c[route, channel] = value


@flyc.jit
def _launch_gemv_projection_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    ids: fx.Tensor,
    weights: fx.Tensor,
    c: fx.Tensor,
    R: fx.Constexpr,
    K: fx.Constexpr,
    N: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    GATE_UP: fx.Constexpr,
    ATOMIC: fx.Constexpr,
    K_LANES: fx.Constexpr,
    stream: fx.Stream,
):
    columns = THREADS // K_LANES
    _gemv_projection_impl(
        a, b, ids, weights, c, R, K, N, E, TOP_K, GATE_UP, ATOMIC, K_LANES
    ).launch(
        grid=(fx.ceildiv(N, columns), R, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


def _dispatch(shape, dispatch):
    if dispatch == "auto":
        tokens, hidden, experts, intermediate, top_k = shape
        if tokens * top_k <= experts // 2:
            return "gemv" if max(hidden, intermediate) <= 512 else "direct-wmma"
        return "grouped"
    if dispatch not in ("gemv", "direct-wmma", "grouped"):
        raise ValueError("dispatch must be auto, gemv, direct-wmma, or grouped")
    return dispatch


def _workspace_spec(shape, block_m, *, dispatch="auto", atomic=False):
    return _grouped_workspace_spec(
        shape,
        block_m,
        direct=_dispatch(shape, dispatch) != "grouped",
        atomic=atomic,
    )


def _run_gemv(
    x,
    w_gate_up,
    w_down,
    topk_ids,
    topk_weights,
    shape,
    workspace,
    buffers,
    finish,
    atomic,
    k_lanes,
):
    tokens, hidden, experts, intermediate, top_k = shape
    routes = tokens * top_k
    spec = _workspace_spec(shape, 16, dispatch="gemv", atomic=atomic)
    activated, contributions = scratch(spec, x.device, workspace, buffers)
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        if atomic:
            contributions.zero_()
        _launch_gemv_projection_impl(
            x,
            w_gate_up,
            ids,
            weights,
            activated,
            routes,
            hidden,
            intermediate,
            experts,
            top_k,
            True,
            False,
            k_lanes,
            stream,
        )
        _launch_gemv_projection_impl(
            activated,
            w_down,
            ids,
            weights,
            contributions,
            routes,
            intermediate,
            hidden,
            experts,
            top_k,
            False,
            atomic,
            k_lanes,
            stream,
        )
        finish(contributions, stream)


def moe_bf16(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *,
    out=None,
    workspace=None,
    config=None,
    down_config=None,
    dispatch="auto",
    atomic=False,
    k_lanes=None,
):
    """Run fused projection epilogues and optionally accumulate with FP32 atomics."""
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError("hidden_states must be a tensor")
    if not isinstance(atomic, bool) or k_lanes not in (None, 2, 4, 8):
        raise ValueError("atomic must be a bool and k_lanes must be None, 2, 4 or 8")
    config = Config() if config is None else config
    down_config = config if down_config is None else down_config
    _validate_config(config)
    _validate_config(down_config)
    if config.block_m != down_config.block_m:
        raise ValueError("Both projections must share worklist block_m")
    supplied_out = out is not None
    out, shape, workspace, buffers = prepare(
        hidden_states, w1, w2, topk_ids, topk_weights, out, workspace
    )
    tokens, hidden, experts, _, top_k = shape
    dispatch = _dispatch(shape, dispatch)
    if not tokens:
        return out

    def finish(contributions, stream):
        _launch_moe_bf16(
            contributions,
            topk_ids.view(-1),
            out,
            tokens,
            hidden,
            experts,
            top_k,
            atomic,
            stream,
        )

    if dispatch == "gemv":
        if k_lanes is None:
            k_lanes = 8 if tokens * top_k <= 4 else 2
        _run_gemv(
            hidden_states,
            w1,
            w2,
            topk_ids,
            topk_weights,
            shape,
            workspace,
            buffers,
            finish,
            atomic,
            k_lanes,
        )
    else:
        _grouped_pipeline(
            hidden_states,
            w1,
            w2,
            topk_ids,
            topk_weights,
            shape,
            workspace,
            buffers,
            config,
            down_config,
            direct=dispatch == "direct-wmma",
            atomic=atomic,
            finish=finish,
        )
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out


def reference(x, router_weight, w_gate_up, w_down, top_k):
    """Run the routed MoE in Torch from hidden states and model weights."""
    router_logits = torch.nn.functional.linear(x, router_weight)
    router_probs = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(router_probs, top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    tokens, hidden = x.shape
    experts = w_down.shape[0]
    routes = torch.zeros(
        (*topk_ids.shape, hidden), dtype=torch.float32, device=x.device
    )
    for expert in range(experts):
        token, slot = torch.where(topk_ids == expert)
        gate, up = (
            torch.nn.functional.linear(x[token].float(), w_gate_up[expert].float())
            .bfloat16()
            .float()
            .chunk(2, dim=-1)
        )
        silu = torch.nn.functional.silu(gate).bfloat16().float()
        activated = (silu * up).bfloat16()
        down = torch.nn.functional.linear(activated.float(), w_down[expert].float())
        routes[token, slot] = (
            (down * topk_weights[token, slot, None]).bfloat16().float()
        )
    return routes.sum(dim=1).bfloat16().view(tokens, hidden)


def router_example():
    x = torch.tensor([[1, 0], [0, 1]], dtype=torch.bfloat16)
    router_weight = torch.tensor([[2, 0], [1, 1], [0, 2]], dtype=x.dtype)
    gate_up = torch.tensor(
        [[[1, 0], [2, 0]], [[1, 1], [1, 1]], [[0, 1], [0, 2]]], dtype=x.dtype
    )
    down = torch.tensor([[[1], [0]], [[1], [1]], [[0], [1]]], dtype=x.dtype)
    return x, router_weight, gate_up, down, 2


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


def make_inputs(tokens, hidden, experts, intermediate, top_k, *, seed=15):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=gen).bfloat16()
    router_weight = (
        torch.randn(experts, hidden, generator=gen) / hidden**0.5
    ).bfloat16()
    gate_up = (
        torch.randn(experts, 2 * intermediate, hidden, generator=gen) / hidden**0.5
    ).bfloat16()
    down = (
        torch.randn(experts, hidden, intermediate, generator=gen) / intermediate**0.5
    ).bfloat16()
    return x, router_weight, gate_up, down, top_k


def route_on_gpu(inputs):
    x, router_weight, gate_up, down = (tensor.cuda() for tensor in inputs[:-1])
    top_k = inputs[-1]
    logits = torch.nn.functional.linear(x, router_weight)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(probs, top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return (x, router_weight, gate_up, down, top_k), (
        x,
        gate_up,
        down,
        topk_weights,
        topk_ids.to(torch.int32),
    )


def solve():
    cases = [
        router_example(),
        make_inputs(0, 19, 4, 23, 2),
        make_inputs(1, 19, 4, 23, 1),
        make_inputs(3, 48, 16, 32, 8),
        make_inputs(17, 31, 5, 37, 3),
        make_inputs(41, 28, 4, 34, 2),
        make_inputs(64, 64, 8, 96, 2),
        make_inputs(79, 127, 7, 65, 4),
    ]
    launches = (moe_bf16,) + tuple(
        partial(moe_bf16, dispatch=dispatch, atomic=atomic)
        for dispatch, atomic in (
            ("grouped", False),
            ("grouped", True),
            ("gemv", False),
            ("gemv", True),
            ("direct-wmma", False),
        )
    )
    for index, inputs in enumerate(cases):
        gpu_inputs, expert_inputs = route_on_gpu(inputs)
        expected = reference(*gpu_inputs)
        x = expert_inputs[0]
        output_storage = torch.full(
            (x.numel() + 16,), float("nan"), device=x.device, dtype=x.dtype
        )
        out = output_storage[: x.numel()].view_as(x)
        for launch in launches:
            out.fill_(float("nan"))
            assert launch(*expert_inputs, out=out) is out
            torch.testing.assert_close(out, expected, atol=0.008, rtol=0.018)
            assert torch.isnan(output_storage[-16:]).all()
        if index == 0:
            router_output = out.clone()

    trace = tuple(tensor.cuda() for tensor in trace_inputs())
    invalid_ids = trace[-1].clone()
    invalid_ids[0, 0] = -1
    invalid_ids[0, 1] = trace[2].shape[0]
    dtype = trace[0].dtype
    trace_expected = torch.tensor([0.73046875, 5.28125, 4.28125], dtype=dtype)
    invalid_expected = trace_expected.clone()
    invalid_expected[0] = 0
    routed = router_output.cpu()
    torch.testing.assert_close(
        routed,
        torch.tensor([[1.265625, 0.1962890625], [0.1962890625, 1.265625]], dtype=dtype),
    )
    for launch in launches:
        result = launch(*trace).cpu().view(-1)
        torch.testing.assert_close(result, trace_expected)
        result = launch(*trace[:-1], invalid_ids).cpu().view(-1)
        torch.testing.assert_close(result, invalid_expected)
    return {"router_output": routed.tolist(), "output_column": trace_expected.tolist()}


if __name__ == "__main__":
    try:
        checkpoint = solve()
    except NotImplementedError as error:
        print(f"Practice not finished: {error}")
        raise SystemExit(1) from None
    print(f"Exercise passed: {checkpoint}")
