"""Implement BF16 MoE in route order with scalar dot products."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

THREADS = 128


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
    x: fx.Tensor,
    w_gate_up: fx.Tensor,
    ids: fx.Tensor,
    activated: fx.Tensor,
    R: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    route, channel = _output_coordinates(R, I, THREADS)
    if channel < I:
        # TODO 1: Decode the token from the flattened route.
        token = None
        if token is None:
            raise NotImplementedError("Decode the token from the flattened route.")
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            x_row = fx.slice(x, (token, None))
            expert_weights = fx.slice(w_gate_up, (expert, None, None))
            gate = fx.Float32(0)
            up = fx.Float32(0)
            for k in range(H):
                value = x_row[k].to(fx.Float32)
                gate = gate + value * expert_weights[channel, k].to(fx.Float32)
                up = up + value * expert_weights[I + channel, k].to(fx.Float32)
            gate = gate.to(fx.BFloat16).to(fx.Float32)
            up = up.to(fx.BFloat16).to(fx.Float32)
            activated[route, channel] = (_silu(gate) * up).to(fx.BFloat16)


@flyc.kernel
def _down_impl(
    activated: fx.Tensor,
    w_down: fx.Tensor,
    ids: fx.Tensor,
    contributions: fx.Tensor,
    R: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
):
    route, channel = _output_coordinates(R, H, THREADS)
    if channel < H:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            a_row = fx.slice(activated, (route, None))
            b_row = fx.slice(w_down, (expert, channel, None))
            total = fx.Float32(0)
            for k in range(I):
                total = total + a_row[k].to(fx.Float32) * b_row[k].to(fx.Float32)
            contributions[route, channel] = total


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
    token, channel = _output_coordinates(T, H, THREADS)
    if channel < H:
        total = fx.Float32(0)
        for slot in fx.range_constexpr(TOP_K):
            route = token * TOP_K + slot
            expert = ids[route]
            if (expert >= 0) & (expert < E):
                value = contributions[route, channel]
                if fx.const_expr(WEIGHTED):
                    total = total + value
                else:
                    weighted = (value * weights[route]).to(fx.BFloat16)
                    total = total + weighted.to(fx.Float32)
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _launch_moe_bf16(
    x: fx.Tensor,
    w_gate_up: fx.Tensor,
    ids: fx.Tensor,
    activated: fx.Tensor,
    R: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_bf16(x, w_gate_up, ids, activated, R, H, I, E, TOP_K).launch(
        grid=(fx.ceildiv(I, THREADS), R, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


@flyc.jit
def _launch_down_impl(
    activated: fx.Tensor,
    w_down: fx.Tensor,
    ids: fx.Tensor,
    contributions: fx.Tensor,
    R: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    E: fx.Constexpr,
    stream: fx.Stream,
):
    _down_impl(activated, w_down, ids, contributions, R, H, I, E).launch(
        grid=(fx.ceildiv(H, THREADS), R, 1),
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
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


def _workspace_spec(shape):
    tokens, hidden, _, intermediate, top_k = shape
    routes = tokens * top_k
    return [
        ("activated", (routes, intermediate), torch.bfloat16),
        ("contributions", (routes, hidden), torch.float32),
    ]


def moe_bf16(
    hidden_states, w1, w2, topk_weights, topk_ids, *, out=None, workspace=None
):
    """Run three kernels on the current stream; route IDs outside [0,E) are skipped."""
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError("hidden_states must be a tensor")
    supplied_out = out is not None
    out, shape, workspace, buffers = prepare(
        hidden_states, w1, w2, topk_ids, topk_weights, out, workspace
    )
    tokens, hidden, experts, intermediate, top_k = shape
    if not tokens:
        return out
    routes = tokens * top_k
    activated, contributions = scratch(
        _workspace_spec(shape), hidden_states.device, workspace, buffers
    )
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(hidden_states.device):
        stream = fx.Stream(torch.cuda.current_stream(hidden_states.device))
        _launch_moe_bf16(
            hidden_states,
            w1,
            ids,
            activated,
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
            ids,
            contributions,
            routes,
            hidden,
            intermediate,
            experts,
            stream,
        )
        _launch_combine_impl(
            contributions,
            ids,
            weights,
            out,
            tokens,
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
        make_inputs(0, 19, 4, 23, 2),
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
        result = launch(*trace).cpu().view(-1)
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
