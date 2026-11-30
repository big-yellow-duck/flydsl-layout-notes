"""Implement BF16 MoE in route order with scalar dot products."""

import runpy
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

COMMON = runpy.run_path(str(Path(__file__).resolve().parents[1] / "common.py"))
THREADS = 128
_output_coordinates = COMMON["output_coordinates"]


def _silu(gate):
    return gate / (1.0 + fx.exp2(gate * -1.4426950408889634))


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
                gate = gate + value * expert_weights[k, channel].to(fx.Float32)
                up = up + value * expert_weights[k, I + channel].to(fx.Float32)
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
            b_column = fx.slice(w_down, (expert, None, channel))
            total = fx.Float32(0)
            for k in range(I):
                total = total + a_row[k].to(fx.Float32) * b_column[k].to(fx.Float32)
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
                    total = total + value * weights[route]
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


def moe_bf16(x, w_gate_up, w_down, topk_ids, topk_weights, *, out=None, workspace=None):
    """Run three kernels on the current stream; route IDs outside [0,E) are skipped."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a tensor")
    supplied_out = out is not None
    out, shape, workspace, buffers = COMMON["prepare"](
        x, w_gate_up, w_down, topk_ids, topk_weights, out, workspace
    )
    tokens, hidden, experts, intermediate, top_k = shape
    if not tokens:
        return out
    routes = tokens * top_k
    activated, contributions = COMMON["scratch"](
        _workspace_spec(shape), x.device, workspace, buffers
    )
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        _launch_moe_bf16(
            x,
            w_gate_up,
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
            w_down,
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


def reference(x, w_gate_up, w_down, topk_ids, topk_weights):
    """Independent per-expert Torch reference using the actual BF16 inputs."""
    tokens, hidden = x.shape
    experts = w_down.shape[0]
    routes = torch.zeros(
        (*topk_ids.shape, hidden), dtype=torch.float32, device=x.device
    )
    for expert in range(experts):
        token, slot = torch.where(topk_ids == expert)
        gate, up = (x[token].float() @ w_gate_up[expert].float()).chunk(2, dim=-1)
        activated = (torch.nn.functional.silu(gate) * up).bfloat16()
        routes[token, slot] = (
            activated.float() @ w_down[expert].float()
        ) * topk_weights[token, slot, None]
    return routes.sum(dim=1).bfloat16().view(tokens, hidden)


def trace_inputs():
    x = torch.tensor([[1], [2], [3]], dtype=torch.bfloat16)
    # Zero gate for experts 1–3 makes the trace depend only on expert 0.
    gate_up = torch.tensor([[[1, 2]], [[0, 3]], [[0, 4]], [[0, 5]]], dtype=x.dtype)
    down = torch.tensor([[[1]], [[2]], [[3]], [[4]]], dtype=x.dtype)
    ids = torch.tensor([[0, 1], [1, 0], [0, 2]], dtype=torch.int32)
    weights = torch.tensor([[0.5, 0.5], [0.25, 0.75], [0.25, 0.75]])
    return x, gate_up, down, ids, weights


def make_inputs(
    tokens, hidden, experts, intermediate, top_k, *, routing="balanced", seed=15
):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=gen).bfloat16()
    gate_up = (
        torch.randn(experts, hidden, 2 * intermediate, generator=gen) / hidden**0.5
    ).bfloat16()
    down = (
        torch.randn(experts, intermediate, hidden, generator=gen) / intermediate**0.5
    ).bfloat16()
    row = torch.arange(tokens)[:, None]
    slot = torch.arange(top_k)[None, :]
    if routing == "balanced":
        ids = (row * top_k + slot) % experts
    elif routing == "skewed":
        ids = (row * (row % 5 == 0) + slot) % experts
    else:
        raise ValueError(f"Unknown routing distribution {routing}")
    weights = torch.softmax(torch.randn(tokens, top_k, generator=gen), dim=1)
    return x, gate_up, down, ids.int(), weights


def solve():
    cases = [
        trace_inputs(),
        make_inputs(0, 19, 4, 23, 2),
        make_inputs(1, 19, 4, 23, 1),
        make_inputs(17, 31, 5, 37, 3, routing="skewed"),
        make_inputs(41, 28, 4, 34, 2),
        make_inputs(64, 64, 8, 96, 2),
        make_inputs(79, 127, 7, 65, 4, routing="skewed"),
    ]
    invalid = list(make_inputs(9, 18, 5, 27, 2))
    invalid[3][0] = torch.tensor([-1, 5], dtype=torch.int32)
    cases.append(invalid)
    for inputs in cases:
        expected = reference(*inputs)
        gpu = tuple(t.cuda() for t in inputs)
        output_storage = torch.full(
            (gpu[0].numel() + 16,), float("nan"), device="cuda", dtype=gpu[0].dtype
        )
        out = output_storage[: gpu[0].numel()].view_as(gpu[0])
        assert moe_bf16(*gpu, out=out) is out
        torch.testing.assert_close(out.cpu(), expected, atol=0.008, rtol=0.018)
        assert torch.isnan(output_storage[-16:]).all()
    result = moe_bf16(*(t.cuda() for t in cases[0])).cpu().view(-1)
    return result.tolist()


if __name__ == "__main__":
    try:
        checkpoint = solve()
    except NotImplementedError as error:
        print(f"Practice not finished: {error}")
        raise SystemExit(1) from None
    print(f"Exercise passed: output column = {checkpoint}")
