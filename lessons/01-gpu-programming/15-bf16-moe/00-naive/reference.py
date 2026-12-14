"""Run a complete routed SwiGLU layer on CPU with PyTorch."""

import torch


def make_inputs(tokens, hidden, experts, intermediate, top_k):
    gen = torch.Generator().manual_seed(15)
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


def reference(x, router_weight, w_gate_up, w_down, top_k):
    """Follow the routed MoE forward pass from token rows to output rows."""
    # Score all experts and normalize the selected probabilities.
    logits = torch.mm(x, router_weight.T)
    probs = torch.softmax(logits, dim=1, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(probs, top_k, dim=1)
    topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)

    tokens, hidden = x.shape
    experts = w_down.shape[0]
    routes = torch.empty((tokens, top_k, hidden), device=x.device, dtype=torch.float32)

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


def router_example():
    x = torch.tensor([[1, 0], [0, 1]], dtype=torch.bfloat16)
    router_weight = torch.tensor([[2, 0], [1, 1], [0, 2]], dtype=x.dtype)
    gate_up = torch.tensor(
        [[[1, 0], [2, 0]], [[1, 1], [1, 1]], [[0, 1], [0, 2]]], dtype=x.dtype
    )
    down = torch.tensor([[[1], [0]], [[1], [1]], [[0], [1]]], dtype=x.dtype)
    return x, router_weight, gate_up, down, 2


def solve():
    output = reference(*router_example())
    expected = torch.tensor(
        [[1.265625, 0.1962890625], [0.1962890625, 1.265625]], dtype=torch.bfloat16
    )
    torch.testing.assert_close(output, expected)
    # Selecting every expert makes their weights equal when all logits are zero.
    x, router, gate_up, down, _ = make_inputs(4, 16, 3, 8, 2)
    router.zero_()
    rows = []
    for expert in range(3):
        gate, up = torch.nn.functional.linear(x, gate_up[expert]).chunk(2, dim=1)
        activated = torch.nn.functional.silu(gate) * up
        result = torch.nn.functional.linear(activated.float(), down[expert].float())
        rows.append((result / 3).bfloat16())
    expected = torch.stack(rows).float().sum(dim=0).bfloat16()
    torch.testing.assert_close(reference(x, router, gate_up, down, 3), expected)
    return output.tolist()


if __name__ == "__main__":
    print("Routed MoE output", solve())
