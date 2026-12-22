"""Run both BF16 expert projections with a GPU worklist and wave32 WMMA."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

THREADS = 128
CHANNELS_PER_THREAD = 4
BLOCK_H = THREADS * CHANNELS_PER_THREAD
MMA = 16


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
def _moe_bf16(
    a: fx.Tensor,
    b: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    tile_count: fx.Tensor,
    c: fx.Tensor,
    T: fx.Constexpr,
    K: fx.Constexpr,
    N: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    PAIR: fx.Constexpr,
    A_WIDTH: fx.Constexpr,
    B_WIDTH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    GROUP_M: fx.Constexpr,
):
    # 1. Gate/up gathers token rows. Down reads the compact activation rows.
    R = T * TOP_K
    A_ROWS = T if PAIR else R
    PACKED_N = 2 * N if PAIR else N
    a_global_view = fx.make_view(
        fx.get_iter(a), fx.make_ordered_layout((A_ROWS, K), (1, 0))
    )
    b_global_view = fx.make_view(
        fx.get_iter(b), fx.make_ordered_layout((E, PACKED_N, K), (2, 1, 0))
    )
    route_layout = fx.make_ordered_layout((T, TOP_K), (1, 0))
    if fx.const_expr(PAIR):
        pair_global_view = fx.make_view(
            fx.get_iter(c), fx.make_ordered_layout((R, 2 * N), (1, 0))
        )
        pair_elements = fx.flat_divide(pair_global_view, (1, 1))
    else:
        contributions_global_view = fx.make_view(
            fx.get_iter(c), fx.make_ordered_layout((T, TOP_K, N), (2, 1, 0))
        )
        contribution_elements = fx.flat_divide(contributions_global_view, (1, 1, 1))

    # 2. A block owns one worklist tile and BN output channels.
    N_TILES = fx.ceildiv(N, BN)
    block_layout = fx.make_ordered_layout((CAPACITY, N_TILES), (1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    tile = fx.get_scalar(block_coords[0])
    column_tile = fx.get_scalar(block_coords[1])
    thread = fx.thread_idx.x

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

    # The grid covers capacity. Only populated descriptors own rows.
    if tile < tile_count[0]:
        if fx.const_expr(GROUP_M > 1):
            # A contiguous run of tile IDs belongs to this expert. Swizzle
            # only within that run, using its actual final group height.
            first = tiles[tile, 3]
            count = tiles[tile, 4]
            local = fx.block_idx.x - first * N_TILES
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
        col_base = column_tile * BN

        # The descriptor selects one expert. Every valid A row shares its weights.
        expert_weights = fx.slice(b_global_view, (expert, None, None))
        b_projections = fx.flat_divide(expert_weights, (N, K))
        gate_or_down_view = fx.slice(b_projections, (None, None, 0, 0))
        b_block_tiles = fx.flat_divide(gate_or_down_view, (BN, BK))
        if fx.const_expr(PAIR):
            up_global_view = fx.slice(b_projections, (None, None, 1, 0))
            up_block_tiles = fx.flat_divide(up_global_view, (BN, BK))

        # 3. WMMA assigns accumulator coordinates and K fragments to each lane.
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

        # 4. Apply the same native copy plan to data and identity coordinates.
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
                                route_coords = fx.idx2crd(sorted_ids[source_row], route_layout)
                                source_row = fx.get_scalar(route_coords[0])
                            a_row = fx.slice(a_global_view, (source_row, None))
                            a_row_chunks = fx.flat_divide(a_row, (A_WIDTH,))
                            source = fx.slice(a_row_chunks, (None, inner // A_WIDTH))
                            target = fx.slice(a_fragment, (None, row_tile, k_tile))
                            fx.copy(a_atom, source, target)

            if b_staging_lane:
                b_block = fx.slice(b_block_tiles, (None, None, column_tile, stage))
                b_source = staging_copies[1].partition_S(b_block)
                if fx.const_expr(PAIR):
                    up_block = fx.slice(
                        up_block_tiles, (None, None, column_tile, stage)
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

        # 5. Reduce over K, reusing each A fragment for both projections.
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

        # 6. Map the WMMA fragment back to compact rows or original token slots.
        c_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        c_copy = fx.make_tiled_copy_C(c_copy_atom, mma).get_slice(thread)
        local_coordinates = c_copy.partition_D(c_coordinates)
        gate_or_down = c_copy.retile(c_accum)
        if fx.const_expr(PAIR):
            up_values = c_copy.retile(up_accum)
        bf16_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
        store_reg = fx.make_rmem_tensor(1, fx.BFloat16)
        down_reg = fx.make_rmem_tensor(1, fx.Float32)
        VALUES = fx.size(local_coordinates.layout).to_py_value()
        for element in fx.range_constexpr(VALUES):
            coordinate = local_coordinates[element]
            row = fx.get_scalar(coordinate[0])
            channel = col_base + fx.get_scalar(coordinate[1])
            if (row < rows) & (channel < N):
                if fx.const_expr(PAIR):
                    gate_dest = fx.slice(pair_elements, (None, 0, start + row, channel))
                    up_dest = fx.slice(pair_elements, (None, 0, start + row, N + channel))
                    store_reg[0] = gate_or_down[element].to(fx.BFloat16)
                    fx.copy(bf16_atom, store_reg, gate_dest)
                    store_reg[0] = up_values[element].to(fx.BFloat16)
                    fx.copy(bf16_atom, store_reg, up_dest)
                else:
                    # TODO 1: Recover the original route from the compact row.
                    route = None
                    if route is None:
                        raise NotImplementedError(
                            "Recover the original route from the compact row."
                        )
                    route_coords = fx.idx2crd(route, route_layout)
                    token = fx.get_scalar(route_coords[0])
                    route_slot = fx.get_scalar(route_coords[1])
                    dest = fx.slice(
                        contribution_elements, (None, 0, 0, token, route_slot, channel)
                    )
                    down_reg[0] = gate_or_down[element]
                    fx.copy(c_copy_atom, down_reg, dest)


@flyc.jit
def _launch_moe_bf16(
    a: fx.Tensor,
    b: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    tile_count: fx.Tensor,
    c: fx.Tensor,
    T: fx.Constexpr,
    K: fx.Constexpr,
    N: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    PAIR: fx.Constexpr,
    A_WIDTH: fx.Constexpr,
    B_WIDTH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    stream: fx.Stream,
):
    n_tiles = fx.ceildiv(N, BN)
    grid = (n_tiles * CAPACITY, 1, 1)
    _moe_bf16(
        a,
        b,
        sorted_ids,
        tiles,
        tile_count,
        c,
        T,
        K,
        N,
        E,
        TOP_K,
        BM,
        BN,
        BK,
        CAPACITY,
        PAIR,
        A_WIDTH,
        B_WIDTH,
        PREFETCH,
        GROUP_M,
    ).launch(grid=grid, block=(BN // MMA * 32, 1, 1), stream=stream)


@flyc.kernel
def _combine_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    weights: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    WEIGHTED: fx.Constexpr,
):
    # Keep the slot axis on the inputs. Only the output drops it.
    contributions_global_view = fx.make_view(
        fx.get_iter(contributions), fx.make_ordered_layout((T, TOP_K, H), (2, 1, 0))
    )
    ids_global_view = fx.make_view(
        fx.get_iter(ids), fx.make_ordered_layout((T, TOP_K), (1, 0))
    )
    weights_global_view = fx.make_view(
        fx.get_iter(weights), fx.make_ordered_layout((T, TOP_K), (1, 0))
    )
    out_global_view = fx.make_view(
        fx.get_iter(out), fx.make_ordered_layout((T, H), (1, 0))
    )

    # Qwen4 block 6 combines all eight slots for token 1, hidden tile 2.
    blocks_per_token = fx.ceildiv(H, BLOCK_H)
    block_layout = fx.make_ordered_layout((T, blocks_per_token), (1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    token = fx.get_scalar(block_coords[0])
    tile = fx.get_scalar(block_coords[1])

    contribution_tiles = fx.flat_divide(contributions_global_view, (1, TOP_K, BLOCK_H))
    ids_block_tiles = fx.flat_divide(ids_global_view, (1, TOP_K))
    weights_block_tiles = fx.flat_divide(weights_global_view, (1, TOP_K))
    out_block_tiles = fx.flat_divide(out_global_view, (1, BLOCK_H))

    block_contributions = fx.slice(contribution_tiles, (0, None, None, token, 0, tile))
    block_ids = fx.slice(ids_block_tiles, (0, None, token, 0))
    block_weights = fx.slice(weights_block_tiles, (0, None, token, 0))
    block_out = fx.slice(out_block_tiles, (None, None, token, tile))

    # Thread 3 reads channels 1036..1039 from every slot and writes one row.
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
        weight_tiles = fx.flat_divide(block_weights, (1,))
        slot_tiles = fx.flat_divide(thread_contributions, (1, CHANNELS_PER_THREAD))
        id_reg = fx.make_rmem_tensor(1, fx.Int32)
        weight_reg = fx.make_rmem_tensor(1, fx.Float32)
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
                if fx.const_expr(WEIGHTED):
                    for j in fx.range_constexpr(CHANNELS_PER_THREAD):
                        total[0, j] = total[0, j] + contribution_reg[0, j]
                else:
                    # Broadcast one weight and round each product before summing.
                    weight_source = fx.slice(weight_tiles, (None, slot))
                    fx.copy(fp32_atom, weight_source, weight_reg)
                    for j in fx.range_constexpr(CHANNELS_PER_THREAD):
                        weighted = (contribution_reg[0, j] * weight_reg[0]).to(fx.BFloat16)
                        total[0, j] = total[0, j] + weighted.to(fx.Float32)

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
    weights: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    WEIGHTED: fx.Constexpr,
    stream: fx.Stream,
):
    _combine_impl(contributions, ids, weights, out, T, H, E, TOP_K, WEIGHTED).launch(
        grid=(T * fx.ceildiv(H, BLOCK_H), 1, 1),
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


@flyc.kernel
def _activate_impl(
    pair: fx.Tensor,
    activated: fx.Tensor,
    tile_count: fx.Tensor,
    R: fx.Constexpr,
    I: fx.Constexpr,
):
    # Gate and up share the same compact row until down restores the route.
    pair_view = fx.make_view(
        fx.get_iter(pair), fx.make_ordered_layout((R, 2 * I), (1, 0))
    )
    activated_view = fx.make_view(
        fx.get_iter(activated), fx.make_ordered_layout((R, I), (1, 0))
    )
    block_layout = fx.make_ordered_layout((R, fx.ceildiv(I, THREADS)), (1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    row = fx.get_scalar(block_coords[0])
    tile = fx.get_scalar(block_coords[1])
    projections = fx.flat_divide(pair_view, (1, I))
    gate_row = fx.slice(projections, (0, None, row, 0))
    up_row = fx.slice(projections, (0, None, row, 1))
    out_row = fx.slice(activated_view, (row, None))

    def thread_element(source):
        tiles = fx.flat_divide(source, (THREADS,))
        block = fx.slice(tiles, (None, tile))
        return fx.slice(fx.flat_divide(block, (1,)), (None, fx.thread_idx.x))

    channel_layout = fx.make_ordered_layout((fx.ceildiv(I, THREADS), THREADS), (1, 0))
    channel = fx.get_scalar(fx.crd2idx((tile, fx.thread_idx.x), channel_layout))
    if (row < tile_count[1]) & (channel < I):
        atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
        gate = fx.make_rmem_tensor(1, fx.BFloat16)
        up = fx.make_rmem_tensor(1, fx.BFloat16)
        result = fx.make_rmem_tensor(1, fx.BFloat16)
        fx.copy(atom, thread_element(gate_row), gate)
        fx.copy(atom, thread_element(up_row), up)
        result[0] = (_silu(gate[0].to(fx.Float32)) * up[0].to(fx.Float32)).to(fx.BFloat16)
        fx.copy(atom, result, thread_element(out_row))


@flyc.jit
def _launch_activate_impl(
    pair: fx.Tensor,
    activated: fx.Tensor,
    tile_count: fx.Tensor,
    R: fx.Constexpr,
    I: fx.Constexpr,
    stream: fx.Stream,
):
    _activate_impl(pair, activated, tile_count, R, I).launch(
        grid=(R * fx.ceildiv(I, THREADS), 1, 1), block=(THREADS, 1, 1), stream=stream
    )


def _workspace_spec(shape, block_m):
    tokens, hidden, experts, intermediate, top_k = shape
    routes = tokens * top_k
    return [
        ("pair", (routes, 2 * intermediate), torch.bfloat16),
        ("activated", (routes, intermediate), torch.bfloat16),
        ("contributions", (tokens, top_k, hidden), torch.float32),
        *_routing_workspace_spec(routes, experts, block_m),
    ]


def _pipeline(
    x, w_gate_up, w_down, topk_ids, topk_weights, out, shape,
    workspace, buffers, gate_config, down_config,
):
    tokens, hidden, experts, intermediate, top_k = shape
    routes = tokens * top_k
    spec = _workspace_spec(shape, gate_config.block_m)
    pair, activated, contributions, counts, offsets, cursors, sorted_ids, tiles, tile_count = (
        scratch(spec, x.device, workspace, buffers)
    )
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        _launch_worklist(
            topk_ids.view(-1), counts, offsets, cursors, sorted_ids, tiles,
            tile_count, routes, experts, gate_config.block_m, stream,
        )

        def project(a, b, c, k, n, config, pair_projection):
            _launch_moe_bf16(
                a, b, sorted_ids, tiles, tile_count, c,
                tokens, k, n, experts, top_k,
                config.block_m, config.block_n, config.stage_k,
                tiles.shape[0], pair_projection,
                _copy_width(k, a.data_ptr()), _copy_width(k, b.data_ptr()),
                config.prefetch, config.group_m, stream,
            )

        project(x, w_gate_up, pair, hidden, intermediate, gate_config, True)
        _launch_activate_impl(pair, activated, tile_count, routes, intermediate, stream)
        project(activated, w_down, contributions, intermediate, hidden, down_config, False)
        _launch_combine_impl(
            contributions, topk_ids, topk_weights, out,
            tokens, hidden, experts, top_k, False, stream,
        )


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
):
    """Group routes and run two BF16 WMMA projections with separate epilogues."""
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError("hidden_states must be a tensor")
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
    if shape[0]:
        _pipeline(
            hidden_states,
            w1,
            w2,
            topk_ids,
            topk_weights,
            out,
            shape,
            workspace,
            buffers,
            config,
            down_config,
        )
        if supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def solve():
    cases = [
        expert_example(),
        make_inputs(0, 19, 4, 23, 2),
        make_inputs(2, 515, 3, 131, 2),
        make_inputs(1, 19, 4, 23, 1),
        make_inputs(3, 48, 16, 32, 8),
        make_inputs(17, 31, 5, 37, 3),
        make_inputs(41, 28, 4, 34, 2),
        make_inputs(64, 64, 8, 96, 2),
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
        result = launch(*trace, workspace={"contributions": contributions}).cpu().view(-1)
        assert contributions[1, 1, 0].item() == 7.03125
        torch.testing.assert_close(result, trace_expected)
        result = launch(*trace[:-1], invalid_ids).cpu().view(-1)
        torch.testing.assert_close(result, invalid_expected)

    config = Config(16, 32, 32, True, 4)
    inputs = make_inputs(111, 48, 5, 40, 3)
    inputs[-1][:] = torch.tensor([0, 1, 2])
    expert_inputs = tuple(tensor.cuda() for tensor in inputs)
    spec = _workspace_spec((111, 48, 5, 40, 3), config.block_m)
    workspace = {
        name: torch.empty(dims, dtype=dtype, device="cuda")
        for name, dims, dtype in spec
    }
    result = moe_bf16(*expert_inputs, config=config, workspace=workspace)
    torch.testing.assert_close(
        result, reference(*expert_inputs), atol=0.008, rtol=0.018
    )
    ids = expert_inputs[-1].cpu().flatten()
    counts = torch.bincount(ids.long(), minlength=5)
    torch.testing.assert_close(workspace["counts"].cpu(), counts.int())
    tiles_per_expert = (counts + config.block_m - 1) // config.block_m
    assert (
        (tiles_per_expert > config.group_m) & (tiles_per_expert % config.group_m != 0)
    ).any()
    tile_count, valid_routes = workspace["tile_count"].tolist()
    tiles = workspace["tiles"][:tile_count].tolist()
    sorted_ids = workspace["sorted_ids"][:valid_routes].cpu().long()
    torch.testing.assert_close(sorted_ids.sort().values, torch.arange(ids.numel()))
    for expert, start, rows, _, _ in tiles:
        assert 0 < rows <= config.block_m
        assert (ids[sorted_ids[start : start + rows]] == expert).all()
    return {"example_output": routed.tolist(), "output_column": trace_expected.tolist()}


if __name__ == "__main__":
    try:
        checkpoint = solve()
    except NotImplementedError as error:
        print(f"Practice not finished: {error}")
        raise SystemExit(1) from None
    print(f"Exercise passed: {checkpoint}")
