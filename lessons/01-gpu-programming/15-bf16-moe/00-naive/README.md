# 00 · Run one expert per route

A dense feed-forward layer sends every token through the same weights. A mixture-of-experts layer uses a learned router to choose which experts run for each token. Follow the hidden states through the router, each selected expert's gate, up, and down projections, and the weighted sum that produces one output row per token.

## Start with the matrix multiply

For a dense projection, think of the product as `A[M,K] @ B[K,N] → C[M,N]`. `M` counts input rows, `K` is the dimension summed over, and `N` counts output channels. PyTorch's `linear(A, W)` stores `W` in `[N,K]` order and computes `A @ W.T`. The lesson uses that same weight layout, so the `K` values for one dot product are contiguous in memory.

**`E` is the number of experts.** It has two roles worth distinguishing.

- The **router** computes one score per expert for each token. Its logical matmul is `[T,H] @ [H,E] → [T,E]`, so here `M=T`, `K=H`, and `N=E`. Top-k selection gives two `[T, top_k]` tensors containing the selected expert IDs and their coefficients. These tensors are the inputs to the FlyDSL expert kernel alongside the hidden states and expert weights.
- The **expert projections** use `E` as a leading axis that selects a weight matrix. Gate/up weights have shape `[E,2I,H]`. Down weights have shape `[E,H,I]`. Indexing either tensor with expert ID `e` selects a two-dimensional `[N,K]` matrix. Gate and up each produce `I` channels, so their fused projection has `2I` output channels.

## Put in real model dimensions

Take 16 token rows from one Qwen3.5-35B-A3B layer. The hidden width is `H = 2048`. Each routed expert has intermediate width `I = 512`. There are `E = 256` routed experts and each token selects 8, giving `16 × 8 = 128` routes. A **route** is one token paired with one of its top-k slots. [Qwen3.5 model configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)

| Step | Input and weights | Result |
| --- | --- | --- |
| Router | Tokens `[16, 2048]` and stored router weights `[256, 2048]` | Logits `[16, 256]`, then expert IDs and coefficients each `[16, 8]` |
| Gate/up for one route | One token row `[1, 2048]` and one expert's stored matrix `[1024, 2048]` selected from `[256, 1024, 2048]` | `[1, 1024]`, split into gate and up rows of 512 values |
| SwiGLU for one route | Gate and up rows `[1, 512]` each | Activation `[1, 512]` |
| Down for one route | Activation `[1, 512]` and one expert's stored matrix `[2048, 512]` selected from `[256, 2048, 512]` | Route result `[1, 2048]` |
| Combine all routes | Route results viewed as `[16, 8, 2048]` and coefficients `[16, 8]` | Weighted sum over the 8 slots gives `[16, 2048]` |

The naive kernel stores all activations in `[128, 512]` and all down results in `[128, 2048]`. The flattened row number is `token * top_k + slot`. The expert ID stored at that position selects the weights. Qwen's shared-expert output is added separately from the routed result shown here.

## Trace a token through the router and experts

`reference(x, router_weight, w_gate_up, w_down, top_k)` always starts with hidden states and model weights. The runnable `router_example()` uses two token rows `[[1, 0], [0, 1]]` and three experts. Each row of the router weight matrix scores one expert.

```python
router_logits = torch.nn.functional.linear(x, router_weight)
router_probs = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
topk_weights, topk_ids = torch.topk(router_probs, top_k, dim=-1)
topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
```

1. **Score all experts.** With router rows `[[2, 0], [1, 1], [0, 2]]`, token 0 produces logits `[2, 1, 0]` and token 1 produces `[0, 1, 2]`. The softmax runs across experts for each token. For token 0 the probabilities are approximately `[0.6652, 0.2447, 0.0900]`.
2. **Choose and normalize.** Top-2 selects experts `[0, 1]` for token 0 and `[2, 1]` for token 1. Divide each selected probability by the sum of the selected probabilities. Both tokens get coefficients about `[0.7311, 0.2689]` in slot order. The kernel receives these as FP32 and the expert IDs as int32. [vLLM softmax router](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py)
3. **Run and combine the chosen experts.** For token 0, expert 0 projects to gate `1` and up `2`. After SwiGLU and down projection its row is `[1.4609375, 0]`. Expert 1 projects to gate `1` and up `1` and produces `[0.73046875, 0.73046875]`. Apply the coefficients, round each weighted row to BF16, and sum the two rows in FP32. The BF16 output for token 0 is `[1.265625, 0.1962890625]`. Token 1 selects expert 2 in its first slot and gets `[0.1962890625, 1.265625]`.

## Read the expert computation in the Torch reference

After routing, [`reference`](solution.py) continues with a loop over experts. For each `e`, `token, slot = torch.where(topk_ids == e)` finds every match. If expert 17 appears in two slots across the Qwen-sized batch, `x[token]` gathers two rows into `[2, 2048]`. The gate/up call to `linear` uses `w_gate_up[17]` of shape `[1024, 2048]`, so its matmul has `M=2`, `K=2048`, and `N=1024`. After SwiGLU, down projection has `M=2`, `K=512`, and `N=2048`. Another expert can have a different `M`, including zero.

The reference writes those two results back to their original `(token, slot)` positions before summing. The naive FlyDSL kernel visits the same assignments in route order. Each route uses one input row and one expert's weights. The grouped WMMA lesson will put routes that share an expert next to each other so they can reuse a weight tile.

## Match the steps to vLLM

| Step in the Torch reference | vLLM v0.32.0 |
| --- | --- |
| Compute logits from hidden states and learned router weights | The MoE runner applies its learned gate to the current hidden states. [Gate projection](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L821-L831) |
| Apply softmax, select top‑k, and renormalize | The softmax router performs these operations in a fused call with renormalization enabled for Qwen. Its default outputs are FP32 weights and int32 IDs. [Router](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py#L73-L103) · [Qwen routing configuration](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/models/qwen3_next.py#L208-L218) |
| Run the selected experts and reduce their contributions | The modular runner hands the selected IDs and coefficients to the experts. The Triton `fused_experts` entry point takes the same five tensors as the lesson's FlyDSL launcher. [Expert handoff](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L571-L585) · [Triton entry point](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/fused_moe.py#L1501-L1512) |

Read the Torch reference for the full routed forward pass. The performance benchmark starts at the expert handoff so it can time expert algorithms on identical routes.

## Trace route 3

The kernel trace uses fixed route IDs to make the thread mapping easy to follow. It shrinks the same axes to `T = 3`, `H = 1`, `I = 1`, `E = 4`, and `top_k = 2`. The input tokens are `[1, 2, 3]`. Expert 0 has gate weight `1`, up weight `2`, and down weight `1`. Follow the gold route 3 in the diagram.

![Three tokens with two expert assignments each and the six resulting route IDs](../../../../assets/01-gpu-programming/15-bf16-moe/00-naive/route-order.svg)

### 1. Select the token and expert

The launcher gives the gate/up kernel six route rows and one intermediate channel. It launches one block of 128 threads per route. The coordinate view divided into `(1, 128)` tiles maps block `(x=0, y=3)`, thread 0 to `(route=3, channel=0)`. Threads with `channel >= I` skip the dot products.

```python
token = route // TOP_K
expert = ids[route]
x_row = fx.slice(x, (token, None))
expert_weights = fx.slice(w_gate_up, (expert, None, None))
```

With top-2, `3 // 2 = 1` gives token 1 and `3 % 2 = 1` gives slot 1. Flattening the IDs gives `[0, 1, 1, 0, 0, 2]`, so `ids[3] = 0` selects expert 0. The token row contains `2`, and the expert's gate/up view has shape `[2, 1]`.

### 2. Compute gate/up and activate

For output channel 0, the gate dot uses weight row `channel = 0` and the up dot uses row `I + channel = 1`. Both dots sum over the input width `H`. Here they are `2 × 1 = 2` and `2 × 2 = 4`. The kernel rounds each dot to BF16, rounds `silu(2)` to BF16 `1.7578125`, then multiplies by `4` and writes BF16 `7.03125` to `activated[3, 0]`.

### 3. Project back to the hidden width

The down kernel selects expert 0 again, uses the intermediate row `activated[3]`, and computes one dot per hidden output channel. This time the dot sums over `I`. The only output is `7.03125 × 1`, which it stores in `contributions[3, 0]`.

### 4. Combine slots into a token row

The final kernel owns `(token, hidden_channel)`. For token 1, `route = token * TOP_K + slot` gives routes 2 and 3. Route 2 uses expert 1, whose gate weight is zero. Route 3 contributes `7.03125` with coefficient `0.75`. The kernel rounds each weighted result to BF16, sums `0 + 5.28125` in FP32, and returns BF16 `5.28125`. The full checkpoint is `[0.73046875, 5.28125, 4.28125]`.

## Practice

Fill in `token` in the gate/up kernel. The checker runs the router on the GPU, then passes its selected IDs and coefficients to the FlyDSL expert kernel and compares the result with the full Torch reference. It checks the worked example's IDs and coefficients, odd channel widths, empty inputs, and preallocated output bounds. The hand trace also exercises the expert kernel's handling of invalid IDs.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/00-naive/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/00-naive/solution.py
```

The starter prints `Practice not finished` until the expression is filled. The [solution](solution.py) prints `Exercise passed` with the router-driven output and the fixed-route output column.

## Revision question

Which matmul dimension grows if a third token selects expert 17? How does the combine kernel find the two contributions for token 2 in the runnable example?

<details><summary>Answer</summary>

Expert 17's matmul gains a row, so its `M` grows from 2 to 3. Its weight matrix and the expert count `E` stay the same.

Use `route = token * TOP_K + slot`. Token 2 owns routes 4 and 5, with expert IDs 0 and 2. The combine kernel uses those same route indices for the FP32 scratch and routing weights.

</details>

[Lesson index](../README.md) · [Next · Grouped WMMA](../01-grouped-wmma/README.md)
