"""Implement BF16 MoE in route order with scalar dot products."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

# Qwen4-35B-A3B walkthrough dimensions
T = 16  # Token rows in this example
H = 2048  # Hidden width
I = 512  # Intermediate channels per expert
E = 256  # Routed experts
TOP_K = 8  # Experts selected per token

THREADS = 128
CHANNELS_PER_THREAD = 4
BLOCK_I = THREADS * CHANNELS_PER_THREAD
BLOCK_H = THREADS * CHANNELS_PER_THREAD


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
def _moe_bf16(
    tokens: fx.Tensor,
    w_gate_up: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    R: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    # Follow block 10, thread 3 in the 16-token Qwen4 case below.
    # Tokens [16, 2048], expert weights [256, 1024, 2048], IDs [16, 8].
    tokens_global_view = fx.make_view(
        fx.get_iter(tokens), fx.make_ordered_layout((T, H), (1, 0))
    )
    w_gate_up_global_view = fx.make_view(
        fx.get_iter(w_gate_up), fx.make_ordered_layout((E, 2 * I, H), (2, 1, 0))
    )
    ids_global_view = fx.make_view(
        fx.get_iter(ids), fx.make_ordered_layout((T, TOP_K), (1, 0))
    )
    # This kernel writes intermediate activations, one vector per token and slot.
    # Output shape (T, TOP_K, I) = (16, 8, 512).
    out_global_view = fx.make_view(
        fx.get_iter(out), fx.make_ordered_layout((T, TOP_K, I), (2, 1, 0))
    )

    # Channel tiles vary fastest, followed by slots and then tokens.
    # With one tile per route, block 10 selects (token 1, slot 2, tile 0).
    blocks_per_route = fx.ceildiv(I, BLOCK_I)
    block_layout = fx.make_ordered_layout((T, TOP_K, blocks_per_route), (2, 1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    # TODO 1: Decode the token from the block coordinates.
    token = None
    token = fx.get_scalar(block_coords[0])
    if token is None:
        raise NotImplementedError("Decode the token from the block coordinates.")
    slot = fx.get_scalar(block_coords[1])
    tile = fx.get_scalar(block_coords[2])

    # Block 10 reads tokens[1, :] and ids[1, 2] and writes out[1, 2, :].
    # Blocks on the same route share both inputs and write distinct channel tiles.
    tokens_block_tiles = fx.flat_divide(tokens_global_view, (1, H))
    ids_block_tiles = fx.flat_divide(ids_global_view, (1, 1))
    out_block_tiles = fx.flat_divide(out_global_view, (1, 1, BLOCK_I))

    block_tokens = fx.slice(tokens_block_tiles, (0, None, token, 0))
    block_ids = fx.slice(ids_block_tiles, (None, None, token, slot))
    block_out = fx.slice(out_block_tiles, (None, 0, None, token, slot, tile))

    id_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
    id_register = fx.make_rmem_tensor(fx.make_layout((1, 1), (1, 1)), fx.Int32)
    fx.copy(id_atom, block_ids, id_register)
    block_selected_expert = id_register[0, 0]
    if (block_selected_expert >= 0) & (block_selected_expert < E):
        # Select the (2 * I, H) weights for this block’s expert.
        expert_weights = fx.slice(w_gate_up_global_view, (block_selected_expert, None, None))

        # Split at I before tiling so a partial gate tile cannot shift the up rows.
        projections = fx.flat_divide(expert_weights, (I, H))
        gate_weights_block_view = fx.slice(projections, (None, None, 0, 0))
        up_weights_block_view = fx.slice(projections, (None, None, 1, 0))

        # Tile each projection along its channel axis.
        gate_block_tiles = fx.flat_divide(gate_weights_block_view, (BLOCK_I, H))
        up_block_tiles = fx.flat_divide(up_weights_block_view, (BLOCK_I, H))
        block_gate_view = fx.slice(gate_block_tiles, (None, None, tile, 0))
        block_up_view = fx.slice(up_block_tiles, (None, None, tile, 0))

        # Thread 3 owns channels 12..15 within this tile.
        gate_thread_tiles = fx.flat_divide(block_gate_view, (CHANNELS_PER_THREAD, H))
        up_thread_tiles = fx.flat_divide(block_up_view, (CHANNELS_PER_THREAD, H))
        out_thread_tiles = fx.flat_divide(block_out, (1, CHANNELS_PER_THREAD))

        thread_gate = fx.slice(gate_thread_tiles, (None, None, fx.thread_idx.x, 0))
        thread_up = fx.slice(up_thread_tiles, (None, None, fx.thread_idx.x, 0))
        thread_out = fx.slice(out_thread_tiles, (None, None, 0, fx.thread_idx.x))

        channel_layout = fx.make_ordered_layout(
            (blocks_per_route, THREADS, CHANNELS_PER_THREAD), (2, 1, 0)
        )
        first_channel = fx.get_scalar(
            fx.crd2idx((tile, fx.thread_idx.x, 0), channel_layout)
        )
        if first_channel < I:
            # Ownership is already per thread. One logical copy thread moves
            # a column of weights or a row of outputs, one BF16 per atom.
            bf16_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
            copy_threads = fx.make_layout((1, 1), (1, 1))
            weight_values = fx.make_ordered_layout((CHANNELS_PER_THREAD, 1), (1, 0))
            weight_tile, weight_tv = fx.make_layout_tv(copy_threads, weight_values)
            weight_plan = fx.make_tiled_copy(bf16_atom, weight_tv, weight_tile)
            weight_copy = weight_plan.get_slice(0)

            out_values = fx.make_ordered_layout((1, CHANNELS_PER_THREAD), (1, 0))
            out_tile, out_tv = fx.make_layout_tv(copy_threads, out_values)
            out_plan = fx.make_tiled_copy(bf16_atom, out_tv, out_tile)
            out_copy = out_plan.get_slice(0)

            # One predicate per BF16 protects both loads and the final store.
            valid = fx.make_rmem_tensor(
                fx.make_layout(((1, CHANNELS_PER_THREAD), 1, 1), ((0, 1), 0, 0)),
                fx.Boolean,
            )
            for j in fx.range_constexpr(CHANNELS_PER_THREAD):
                valid[j, 0, 0] = first_channel + j < I

            gate_columns = fx.flat_divide(thread_gate, (CHANNELS_PER_THREAD, 1))
            up_columns = fx.flat_divide(thread_up, (CHANNELS_PER_THREAD, 1))
            token_tiles = fx.flat_divide(block_tokens, (1,))

            def weight_source(columns, k):
                column = fx.slice(columns, (None, None, 0, k))
                return weight_copy.partition_S(column)

            token_reg = fx.make_rmem_tensor(1, fx.BFloat16)
            gate_reg = fx.make_fragment_like(weight_source(gate_columns, 0), fx.BFloat16)
            up_reg = fx.make_fragment_like(weight_source(up_columns, 0), fx.BFloat16)
            gate = fx.make_rmem_tensor(CHANNELS_PER_THREAD, fx.Float32)
            up = fx.make_rmem_tensor(CHANNELS_PER_THREAD, fx.Float32)
            gate.fill(0)
            up.fill(0)

            # Thread 3 reuses token[k] across gate rows 12..15 and up rows 524..527.
            for k in range(H):
                token_source = fx.slice(token_tiles, (None, k))
                gate_source = weight_source(gate_columns, k)
                up_source = weight_source(up_columns, k)
                fx.copy(bf16_atom, token_source, token_reg)
                fx.copy(bf16_atom, gate_source, gate_reg, pred=valid)
                fx.copy(bf16_atom, up_source, up_reg, pred=valid)

                value = token_reg[0].to(fx.Float32)
                for j in fx.range_constexpr(CHANNELS_PER_THREAD):
                    gate[j] = gate[j] + value * gate_reg[j].to(fx.Float32)
                    up[j] = up[j] + value * up_reg[j].to(fx.Float32)

            out_reg = fx.make_rmem_tensor(out_values, fx.BFloat16)
            for j in fx.range_constexpr(CHANNELS_PER_THREAD):
                g = gate[j].to(fx.BFloat16).to(fx.Float32)
                u = up[j].to(fx.BFloat16).to(fx.Float32)
                out_reg[0, j] = (_silu(g) * u).to(fx.BFloat16)

            out_source = out_copy.partition_S(out_reg)
            out_dest = out_copy.partition_D(thread_out)
            fx.copy(bf16_atom, out_source, out_dest, pred=valid)


@flyc.kernel
def _down_impl(
    activated: fx.Tensor,
    w_down: fx.Tensor,
    ids: fx.Tensor,
    contributions: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    # Keep token and slot fixed while projecting I features to H channels.
    activated_global_view = fx.make_view(
        fx.get_iter(activated), fx.make_ordered_layout((T, TOP_K, I), (2, 1, 0))
    )
    w_down_global_view = fx.make_view(
        fx.get_iter(w_down), fx.make_ordered_layout((E, H, I), (2, 1, 0))
    )
    ids_global_view = fx.make_view(
        fx.get_iter(ids), fx.make_ordered_layout((T, TOP_K), (1, 0))
    )
    contributions_global_view = fx.make_view(
        fx.get_iter(contributions), fx.make_ordered_layout((T, TOP_K, H), (2, 1, 0))
    )

    # Qwen4 block 42 selects token 1, slot 2, hidden tile 2 of route 10.
    blocks_per_route = fx.ceildiv(H, BLOCK_H)
    block_layout = fx.make_ordered_layout((T, TOP_K, blocks_per_route), (2, 1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    token = fx.get_scalar(block_coords[0])
    slot = fx.get_scalar(block_coords[1])
    tile = fx.get_scalar(block_coords[2])

    activated_block_tiles = fx.flat_divide(activated_global_view, (1, 1, I))
    ids_block_tiles = fx.flat_divide(ids_global_view, (1, 1))
    out_block_tiles = fx.flat_divide(contributions_global_view, (1, 1, BLOCK_H))

    block_activated = fx.slice(activated_block_tiles, (0, 0, None, token, slot, 0))
    block_ids = fx.slice(ids_block_tiles, (None, None, token, slot))
    block_out = fx.slice(out_block_tiles, (None, 0, None, token, slot, tile))

    id_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
    id_register = fx.make_rmem_tensor(fx.make_layout((1, 1), (1, 1)), fx.Int32)
    fx.copy(id_atom, block_ids, id_register)
    block_selected_expert = id_register[0, 0]
    if (block_selected_expert >= 0) & (block_selected_expert < E):
        expert_weights = fx.slice(w_down_global_view, (block_selected_expert, None, None))
        down_block_tiles = fx.flat_divide(expert_weights, (BLOCK_H, I))
        block_down_view = fx.slice(down_block_tiles, (None, None, tile, 0))

        # Thread 3 owns rows 12..15 of tile 2, hidden channels 1036..1039.
        down_thread_tiles = fx.flat_divide(block_down_view, (CHANNELS_PER_THREAD, I))
        out_thread_tiles = fx.flat_divide(block_out, (1, CHANNELS_PER_THREAD))
        thread_down = fx.slice(down_thread_tiles, (None, None, fx.thread_idx.x, 0))
        thread_out = fx.slice(out_thread_tiles, (None, None, 0, fx.thread_idx.x))

        channel_layout = fx.make_ordered_layout(
            (blocks_per_route, THREADS, CHANNELS_PER_THREAD), (2, 1, 0)
        )
        first_channel = fx.get_scalar(
            fx.crd2idx((tile, fx.thread_idx.x, 0), channel_layout)
        )
        if first_channel < H:
            # Ownership is already per thread. One logical copy thread moves
            # a column of weights or a row of outputs, one channel per atom.
            bf16_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
            copy_threads = fx.make_layout((1, 1), (1, 1))
            weight_values = fx.make_ordered_layout((CHANNELS_PER_THREAD, 1), (1, 0))
            weight_tile, weight_tv = fx.make_layout_tv(copy_threads, weight_values)
            weight_plan = fx.make_tiled_copy(bf16_atom, weight_tv, weight_tile)
            weight_copy = weight_plan.get_slice(0)

            # Keep the dot products in FP32 until the combine kernel weights them.
            fp32_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
            out_values = fx.make_ordered_layout((1, CHANNELS_PER_THREAD), (1, 0))
            out_tile, out_tv = fx.make_layout_tv(copy_threads, out_values)
            out_plan = fx.make_tiled_copy(fp32_atom, out_tv, out_tile)
            out_copy = out_plan.get_slice(0)

            # One predicate per channel protects the BF16 load and FP32 store.
            valid = fx.make_rmem_tensor(
                fx.make_layout(((1, CHANNELS_PER_THREAD), 1, 1), ((0, 1), 0, 0)),
                fx.Boolean,
            )
            for j in fx.range_constexpr(CHANNELS_PER_THREAD):
                valid[j, 0, 0] = first_channel + j < H

            down_columns = fx.flat_divide(thread_down, (CHANNELS_PER_THREAD, 1))
            activated_tiles = fx.flat_divide(block_activated, (1,))

            def weight_source(columns, k):
                column = fx.slice(columns, (None, None, 0, k))
                return weight_copy.partition_S(column)

            activated_reg = fx.make_rmem_tensor(1, fx.BFloat16)
            down_reg = fx.make_fragment_like(weight_source(down_columns, 0), fx.BFloat16)
            out_reg = fx.make_rmem_tensor(out_values, fx.Float32)
            out_reg.fill(0)

            # Reuse one activation across four dot products, reducing over I.
            for k in range(I):
                activated_source = fx.slice(activated_tiles, (None, k))
                down_source = weight_source(down_columns, k)
                fx.copy(bf16_atom, activated_source, activated_reg)
                fx.copy(bf16_atom, down_source, down_reg, pred=valid)

                value = activated_reg[0].to(fx.Float32)
                for j in fx.range_constexpr(CHANNELS_PER_THREAD):
                    out_reg[0, j] = out_reg[0, j] + value * down_reg[j].to(fx.Float32)

            out_source = out_copy.partition_S(out_reg)
            out_dest = out_copy.partition_D(thread_out)
            fx.copy(fp32_atom, out_source, out_dest, pred=valid)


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
def _launch_moe_bf16(
    x: fx.Tensor,
    w_gate_up: fx.Tensor,
    ids: fx.Tensor,
    activated: fx.Tensor,
    T: fx.Constexpr,
    R: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_bf16(x, w_gate_up, ids, activated, T, R, H, I, E, TOP_K).launch(
        # Qwen4 launches 16 * 8 * 1 = 128 blocks, one per token and slot.
        grid=(R * fx.ceildiv(I, BLOCK_I), 1, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


@flyc.jit
def _launch_down_impl(
    activated: fx.Tensor,
    w_down: fx.Tensor,
    ids: fx.Tensor,
    contributions: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _down_impl(activated, w_down, ids, contributions, T, H, I, E, TOP_K).launch(
        grid=(T * TOP_K * fx.ceildiv(H, BLOCK_H), 1, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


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


def _workspace_spec(shape):
    tokens, hidden, _, intermediate, top_k = shape
    return [
        ("activated", (tokens, top_k, intermediate), torch.bfloat16),
        ("contributions", (tokens, top_k, hidden), torch.float32),
    ]


def moe_bf16(tokens, w1, w2, topk_weights, topk_ids, *, out=None, workspace=None):
    """Run three kernels on the current stream; route IDs outside [0,E) are skipped."""
    if not isinstance(tokens, torch.Tensor):
        raise TypeError("tokens must be a tensor")
    supplied_out = out is not None
    out, shape, workspace, buffers = prepare(
        tokens, w1, w2, topk_ids, topk_weights, out, workspace
    )
    T, hidden, experts, intermediate, top_k = shape
    if not T:
        return out
    routes = T * top_k
    activated, contributions = scratch(
        _workspace_spec(shape), tokens.device, workspace, buffers
    )
    with torch.cuda.device(tokens.device):
        stream = fx.Stream(torch.cuda.current_stream(tokens.device))
        _launch_moe_bf16(
            tokens,
            w1,
            topk_ids,
            activated,
            T,
            routes,
            hidden,
            intermediate,
            experts,
            top_k,
            stream,
        )
        _launch_down_impl(
            activated,
            w2,
            topk_ids,
            contributions,
            T,
            hidden,
            intermediate,
            experts,
            top_k,
            stream,
        )
        _launch_combine_impl(
            contributions,
            topk_ids,
            topk_weights,
            out,
            T,
            hidden,
            experts,
            top_k,
            False,
            stream,
        )
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out


def solve():
    cases = [
        expert_example(),
        # Qwen4-35B-A3B, 16 token rows.
        make_inputs(T, H, E, I, TOP_K),
        make_inputs(0, 19, 4, 23, 2),
        make_inputs(2, 17, 3, 513, 2),
        make_inputs(2, 515, 3, 17, 2),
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

    return {"example_output": routed.tolist(), "output_column": trace_expected.tolist()}


if __name__ == "__main__":
    try:
        checkpoint = solve()
    except NotImplementedError as error:
        print(f"Practice not finished: {error}")
        raise SystemExit(1) from None
    print(f"Exercise passed: {checkpoint}")
