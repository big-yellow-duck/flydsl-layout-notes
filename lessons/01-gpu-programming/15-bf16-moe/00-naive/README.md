# 00 · Run one expert per route

A dense feed-forward layer sends every token through the same weights. A mixture-of-experts layer uses a learned router to choose which experts run for each token. Follow the hidden states through the router, each selected expert's gate, up, and down projections, and the weighted sum that produces one output row per token.

Start with the [full PyTorch layer](reference.py). Then open [solution.py](solution.py) to see the same expert math in PyTorch and FlyDSL. You can run the first example on CPU.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/00-naive/reference.py
```

## From a dense MLP to experts

Recall the [BF16 matmul lessons](../../13-matmul/README.md). A SwiGLU MLP uses three learned projections, and we can compute them with two matrix multiplies.

```python
def mlp(x, w_gate_up, w_down):
    gate_up = torch.mm(x, w_gate_up.T)  # [M, H] → [M, 2I]
    gate, up = gate_up.chunk(2, dim=1)  # two [M, I] tensors
    activated = torch.nn.functional.silu(gate) * up
    return torch.mm(activated, w_down.T)  # [M, I] → [M, H]
```

Each of the `M` rows starts with `H` hidden features. The first `I` weight rows compute the gate and the next `I` compute up. They have independent learned weights and share the input. Packing the weights saves a separate matmul launch. The intermediate width `I` can be smaller or larger than `H`.

For each intermediate feature, SiLU computes `gate * sigmoid(gate)`. A gate of 2 gives a multiplier of about 1.76, a gate of zero gives zero, and a negative gate can reverse the sign. The down projection mixes these features back into the hidden width.

In a dense layer all tokens share that MLP. In this MoE layer every expert owns an MLP. **The router chooses experts per token. The SwiGLU gate scales features inside one expert.** The example below makes the BF16 rounding steps explicit.

## Trace a token through the router and experts

`reference(x, router_weight, w_gate_up, w_down, top_k)` always starts with hidden states and model weights. The runnable `router_example()` uses two token rows `[[1, 0], [0, 1]]` and three experts. Each row of the router weight matrix scores one expert. We transpose it so that each **column** of the result holds one expert’s scores.

```python
logits = torch.mm(x, router_weight.T)
probs = torch.softmax(logits, dim=1, dtype=torch.float32)
topk_weights, topk_ids = torch.topk(probs, top_k, dim=1)
topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)
```

1. **Score all experts.** With router rows `[[2, 0], [1, 1], [0, 2]]`, token 0 produces logits `[2, 1, 0]` and token 1 produces `[0, 1, 2]`. The softmax runs across experts for each token. For token 0 the probabilities are approximately `[0.6652, 0.2447, 0.0900]`.
2. **Choose and normalize.** Top-2 selects experts `[0, 1]` for token 0 and `[2, 1]` for token 1. Divide each selected probability by the sum of the selected probabilities. Both tokens get coefficients about `[0.7311, 0.2689]` in slot order. The GPU fixture supplies these weights in FP32 and the expert IDs in int32. [vLLM softmax router](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py)

Here `top_k = 2` means two experts **per token**. Softmax gives every expert a probability. Top-k decides which MLPs actually run. Renormalization gives the surviving pair a total weight of one. Both run their full MLP, even when one receives a small coefficient.

![Two weighted expert outputs for token zero, rounded for display](../../../../assets/01-gpu-programming/15-bf16-moe/00-naive/router.svg)

### Run the selected experts

Each token has two slots, one for each chosen expert. In `reference`, `routes[token, slot]` holds the output row for that choice.

```python
for expert in range(experts):
    token, slot = torch.where(topk_ids == expert)
    if token.numel() == 0:
        continue

    rows = x[token].float()

    gate_up = torch.mm(rows, w_gate_up[expert].float().T)
    gate, up = gate_up.bfloat16().chunk(2, dim=1)
    activated = torch.nn.functional.silu(gate) * up

    routes[token, slot] = torch.mm(activated.float(), w_down[expert].float().T)
```

`torch.where` returns the token and slot indices for every match. If no token chose this expert, both index tensors are empty. The check `token.numel() == 0` detects that case, and `continue` skips both matrix multiplies for this expert.

Expert 0 appears only in token 0’s first slot. It receives `[1, 0]`. The first multiply gives `[1, 2]`, so the gate is `1` and up is `2`. SwiGLU computes `silu(1) * 2`, giving `1.4609375` in BF16. The down projection returns `[1.4609375, 0]` to slot 0.

Expert 1 appears in slot 1 of both tokens. The same code gathers **two rows** and processes them together. For token 0 it returns `[0.73046875, 0.73046875]` to slot 1.

### Combine the slots

```python
weighted = (routes * topk_weights.unsqueeze(-1)).bfloat16()
return weighted.float().sum(dim=1).bfloat16()
```

`unsqueeze(-1)` gives each slot one coefficient that multiplies every channel in its row. For token 0, multiply the first row by `0.7311` and the second by `0.2689` (rounded here for display). Round each weighted row to BF16 and add across slots in FP32. The final BF16 rows are `[1.265625, 0.1962890625]` for token 0 and `[0.1962890625, 1.265625]` for token 1.

## Scale up the matrix multiplies

For a dense projection, think of the product as `A[M,K] @ B[K,N] → C[M,N]`. `M` counts input rows, `K` is the dimension summed over, and `N` counts output channels. We store `W` in `[N,K]` order and call `torch.mm(A, W.T)` so the `K` values for one dot product are contiguous in memory.

**`E` is the number of experts.** It has two roles worth distinguishing.

- The **router** computes one score per expert for each token. Its logical matmul is `[T,H] @ [H,E] → [T,E]`, so here `M=T`, `K=H`, and `N=E`. Top-k selection gives two `[T, top_k]` tensors containing the selected expert IDs and their coefficients. These tensors are the inputs to the FlyDSL expert kernel alongside the hidden states and expert weights.
- The **expert projections** use `E` as a leading axis that selects a weight matrix. Gate/up weights have shape `[E,2I,H]`. Down weights have shape `[E,H,I]`. Indexing either tensor with expert ID `e` selects a two-dimensional `[N,K]` matrix. Gate and up each produce `I` channels, so their fused projection has `2I` output channels.

## Thread ownership for Qwen4-35B-A3B

The second test uses synthetic BF16 weights with the [Qwen4-35B-A3B dimensions](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json). Each token selects 8 of 256 routed experts. The hidden width is 2048 and each routed expert has 512 intermediate channels. We choose 16 token rows for this exercise.

The ID view is `[16, 8]`. Dividing it into `(1, 1)` tiles gives `[1, 1, 16, 8]`. Each block selects one ID using its token and slot.

The activation buffer is `[16, 8, 512]`. Each thread computes four consecutive channels, reusing each token value across four gate and four up accumulators. A block of 128 threads owns all 512 channels of one slot. Eight blocks cover one token and 128 blocks cover the batch.

For block 0, thread 0 writes `activated[0, 0, 0:4]` and thread 127 writes `activated[0, 0, 508:512]`. Block 1 starts slot 1 and block 8 starts token 1. For other widths the launcher rounds up the block count separately for each slot. The 513-channel test exercises a second block with just one valid channel.

## Compare with Qwen3.5-35B-A3B

Take 16 token rows from one Qwen3.5-35B-A3B layer. The hidden width is `H = 2048`. Each routed expert has intermediate width `I = 512`. There are `E = 256` routed experts and each token selects 8, giving `16 × 8 = 128` routes. A **route** is one token paired with one of its top-k slots. [Qwen3.5 model configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)

| Step | Input and weights | Result |
| --- | --- | --- |
| Router | Tokens `[16, 2048]` and stored router weights `[256, 2048]` | Logits `[16, 256]`, then expert IDs and coefficients each `[16, 8]` |
| Gate/up for one route | One token row `[1, 2048]` and one expert's stored matrix `[1024, 2048]` selected from `[256, 1024, 2048]` | `[1, 1024]`, split into gate and up rows of 512 values |
| SwiGLU for one route | Gate and up rows `[1, 512]` each | Activation `[1, 512]` |
| Down for one route | Activation `[1, 512]` and one expert's stored matrix `[2048, 512]` selected from `[256, 2048, 512]` | Route result `[1, 2048]` |
| Combine all routes | Route results `[16, 8, 2048]` and coefficients `[16, 8]` | Weighted sum over the 8 slots gives `[16, 2048]` |

The naive kernel stores all activations in `[16, 8, 512]` and all down results in `[16, 8, 2048]`. The routing IDs and weights keep their original `[T, top_k]` shape. Each `activated[token, slot, :]` holds the SwiGLU vector for the expert selected by `topk_ids[token, slot]`. The same expert writes its down projection to `contributions[token, slot, :]`. Qwen's shared-expert output is added separately from the routed result shown here.

If two tokens select expert 17, its gate/up multiply has `M=2`, `K=2048`, and `N=1024`. Its down multiply has `M=2`, `K=512`, and `N=2048`. The naive FlyDSL kernel processes each route separately. The next lesson groups routes by expert to reuse a weight tile.

## Why optimize the experts?

Count one multiply and one add as two FLOPs. For one token, the router scores every expert, while each selected expert computes gate, up and down.

| Projections | FLOPs per token | BF16 weights touched |
| --- | ---: | ---: |
| Router | `2 × H × E` = 1,048,576 | 1 MiB |
| Eight expert MLPs | `2 × top_k × 3 × H × I` = 50,331,648 | 48 MiB |

The expert matmuls use **48 times the arithmetic** in this example. These are projection counts. They exclude selection, activation and reduction. The weight column counts each needed weight once. Actual memory traffic depends on cache and reuse. A single decode token offers little reuse. During prefill many tokens can select the same expert and share a weight tile. Measure both regimes before choosing a kernel.

## Match the steps to vLLM

| Step in the Torch reference | vLLM v0.32.0 |
| --- | --- |
| Compute logits from hidden states and learned router weights | The MoE runner applies its learned gate to the current hidden states. [Gate projection](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L821-L831) |
| Apply softmax, select top‑k, and renormalize | The softmax router performs these operations in a fused call with renormalization enabled for Qwen. Its default outputs are FP32 weights and int32 IDs. [Router](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py#L73-L103) · [Qwen routing configuration](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/models/qwen3_next.py#L208-L218) |
| Run the selected experts and reduce their contributions | The modular runner hands the selected IDs and coefficients to the experts. The Triton `fused_experts` entry point takes the same five tensors as the lesson's FlyDSL launcher. [Expert handoff](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L571-L585) · [Triton entry point](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/fused_moe.py#L1501-L1512) |

Read the Torch reference for the full routed forward pass. The performance benchmark starts at the expert handoff so it can time expert algorithms on identical routes.

## Start the GPU lesson with selected routes

In [solution.py](solution.py) and [practice.py](practice.py), the local PyTorch `reference` and the public launcher take the same inputs in the same order.

```python
expected = reference(x, gate_up, down, topk_weights, topk_ids)
actual = moe_bf16(x, gate_up, down, topk_weights, topk_ids)
```

In the [FlyDSL solution](solution.py), read `_moe_bf16` for gate/up and activation, `_down_impl` for down projection and `_combine_impl` for weighting and reduction. The launcher `moe_bf16` runs them in that order.

| Name in the reference | Launcher argument | Meaning |
| --- | --- | --- |
| `x` | `hidden_states` | One input row per token |
| `w_gate_up` | `w1` | Stacked gate and up rows for each expert |
| `w_down` | `w2` | One down projection per expert |
| `topk_weights` | `topk_weights` | One multiplier per slot |
| `topk_ids` | `topk_ids` | The expert to run in each slot |

The two-token fixture supplies the IDs and coefficients from the walkthrough. Larger checks generate distinct synthetic assignments per token with seed 15. In the expert reference, `torch.where` gathers routes by expert. The naive kernel instead reads one assignment at a time. Both restore the slots to their original token before reduction. IDs outside the expert range contribute zero.

## Trace route 3

The kernel trace uses fixed route IDs to make the thread mapping easy to follow. It shrinks the same axes to `T = 3`, `H = 1`, `I = 1`, `E = 4`, and `top_k = 2`. The input tokens are `[1, 2, 3]`. Expert 0 has gate weight `1`, up weight `2`, and down weight `1`. Follow the gold route 3 in the diagram.

![Three tokens with two expert assignments each and the six resulting route IDs](../../../../assets/01-gpu-programming/15-bf16-moe/00-naive/route-order.svg)

### 1. Select the token and expert

The gate/up kernel launches a 1D grid with six blocks in this trace. Each slot has only one channel. In block 3, thread 0 computes channel 0 for route 3. Its other three channels and all other threads in the block fall outside the output.

```python
blocks_per_route = fx.ceildiv(I, BLOCK_I)
block_layout = fx.make_ordered_layout((T, TOP_K, blocks_per_route), (2, 1, 0))
block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
token = fx.get_scalar(block_coords[0])
slot = fx.get_scalar(block_coords[1])
tile = fx.get_scalar(block_coords[2])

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
```

The block layout follows the last three axes of `out_block_tiles`. With shape `(3, 2, 1)`, `fx.idx2crd` maps block 3 to token 1, slot 1, tile 0. For a wider expert with 513 channels, the shape becomes `(3, 2, 2)`. Blocks 6 and 7 then cover route 3. In block 7, `fx.crd2idx` maps tile 1, thread 0, element 0 to channel 512, the only valid channel left.

The token tile spans all `H` features and the ID tile holds just the selected slot. Blocks 6 and 7 read the same input row and expert ID. Each uses its own `tile` to select matching gate, up and output channels. With `I = 513`, the up projection starts at row 513. Block 7 uses local row 0 of both weight tiles to read gate row 512 and up row 1025.

In the single-channel trace, the second row of `topk_ids` is `[1, 0]`, so `ids_global_view[1, 1]` selects expert 0. The token row contains `2`, and the expert's gate/up view has shape `[2, 1]`.

### 2. Compute gate/up and activate

Each thread already owns four rows of each weight matrix and one row of four output channels. As in [vectorized matmul](../../13-matmul/04-vectorized-copy/README.md), the copy plan describes which values move together. Here each hardware thread works on its own views, so it uses logical copy thread 0.

```python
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
```

At each `k`, the four weights in a column are `H` elements apart. The `(4, 1)` plan uses four scalar BF16 copies. The same plan works for gate and up. The helper `weight_source` slices one column and calls `weight_copy.partition_S`. The kernel allocates matching register fragments once before the loop.

```python
token_source = fx.slice(token_tiles, (None, k))
gate_source = weight_source(gate_columns, k)
up_source = weight_source(up_columns, k)
fx.copy(bf16_atom, token_source, token_reg)
fx.copy(bf16_atom, gate_source, gate_reg, pred=valid)
fx.copy(bf16_atom, up_source, up_reg, pred=valid)
```

The thread reuses `token_reg[0]` across all four pairs of FP32 accumulators. After activation, the `(1, 4)` plan copies the BF16 register row into the output. Using one atom per channel lets both plans share the same mask. In this trace, thread 0 has mask `[True, False, False, False]`, so only the first weight in each column and the first output element are accessed.

```python
out_source = out_copy.partition_S(out_reg)
out_dest = out_copy.partition_D(thread_out)
fx.copy(bf16_atom, out_source, out_dest, pred=valid)
```

For output channel 0, the gate dot uses weight row `channel = 0` and the up dot uses row `I + channel = 1`. Both dots sum over the input width `H`. Here they are `2 × 1 = 2` and `2 × 2 = 4`. The kernel rounds each dot to BF16, rounds `silu(2)` to BF16 `1.7578125`, then multiplies by `4` and writes BF16 `7.03125` to `activated[1, 1, 0]`.

### 3. Project back to the hidden width

The down kernel selects expert 0 again, uses the intermediate row `activated[1, 1, :]`, and computes one dot per hidden output channel. This time the dot sums over `I`. The only output is `7.03125 × 1`, which it stores in `contributions[1, 1, 0]`.

For Qwen4, follow route 10 from the gate/up kernel. Each down block reads the same 512 activations for that route and computes 512 of the 2048 hidden channels. The grid has `16 × 8 × 4 = 512` blocks. Blocks 40 through 43 cover route 10.

```python
blocks_per_route = fx.ceildiv(H, BLOCK_H)
block_layout = fx.make_ordered_layout((T, TOP_K, blocks_per_route), (2, 1, 0))
block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
token = fx.get_scalar(block_coords[0])
slot = fx.get_scalar(block_coords[1])
tile = fx.get_scalar(block_coords[2])
out_block_tiles = fx.flat_divide(contributions_global_view, (1, 1, BLOCK_H))
block_out = fx.slice(out_block_tiles, (None, 0, None, token, slot, tile))
```

Block 42 selects token 1, slot 2 and hidden tile 2. The activation, ID and output views all use the same `(token, slot)` coordinates. A preallocated `workspace["contributions"]` must have shape `(T, TOP_K, H)` and dtype `torch.float32`.

| Operand | Block 42 | Thread 3 |
| --- | --- | --- |
| Activation | `activated[1, 2, :]` | All 512 values, one per step |
| Down weights | `w_down[ids[1, 2], 1024:1536, :]` | Rows 1036 through 1039 of that expert |
| Contribution | `contributions[1, 2, 1024:1536]` | `contributions[1, 2, 1036:1040]` |

At each step the thread copies one BF16 activation and a `(4, 1)` column of BF16 weights into registers. It reuses the activation across four dot products. After all `I` steps, the `(1, 4)` output copy uses a 32-bit atom to keep each result in FP32 for the combine kernel.

```python
out_source = out_copy.partition_S(out_reg)
out_dest = out_copy.partition_D(thread_out)
fx.copy(fp32_atom, out_source, out_dest, pred=valid)
```

With `H = 515`, thread 0 of the second tile owns channels 512 through 515. The mask `[True, True, True, False]` skips weight row 515 and the corresponding store.

### 4. Combine slots into a token row

The combine kernel reduces `(T, TOP_K, H)` to `(T, H)`. Each block owns one token and one hidden tile. It needs all slots for that token, so the ID and weight tiles both span `TOP_K`.

```python
blocks_per_token = fx.ceildiv(H, BLOCK_H)
block_layout = fx.make_ordered_layout((T, blocks_per_token), (1, 0))
block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
token = fx.get_scalar(block_coords[0])
tile = fx.get_scalar(block_coords[1])
```

For Qwen4, the grid has `16 × 4 = 64` blocks. Block 6 selects token 1 and hidden tile 2. Thread 3 reads the four channels that thread 3 of down block 42 wrote for slot 2, along with those same channels from the other seven slots.

| View | Block 6 | Thread 3 |
| --- | --- | --- |
| Contributions | `[1, :, 1024:1536]` | `[1, :, 1036:1040]` |
| IDs and weights | `[1, :]` | One ID and weight per slot |
| Output | `[1, 1024:1536]` | `[1, 1036:1040]` |

For each valid expert ID, a `(1, 4)` tiled copy loads four FP32 contributions into registers. The thread reuses one routing weight across those four channels. It rounds each product to BF16 before adding it to the channel’s FP32 sum.

```python
for j in fx.range_constexpr(CHANNELS_PER_THREAD):
    weighted = (contribution_reg[0, j] * weight_reg[0]).to(fx.BFloat16)
    total[0, j] = total[0, j] + weighted.to(fx.Float32)
```

After all slots, the thread stores four BF16 outputs. A shared channel mask guards both the FP32 loads and BF16 stores on a partial tile. Invalid expert IDs skip the contribution load entirely.

For token 1, slot 0 uses expert 1, whose gate weight is zero. Slot 1 contributes `7.03125` with coefficient `0.75`. The kernel rounds each weighted result to BF16, sums `0 + 5.28125` in FP32, and returns BF16 `5.28125`. The full checkpoint is `[0.73046875, 5.28125, 4.28125]`.

## Practice

For TODO 1, fill in `token` in the gate/up kernel. The checker compares the FlyDSL result with the expert-only Torch reference for the worked example, odd channel widths, empty inputs and preallocated output buffers. The hand trace also exercises the expert kernel's handling of invalid IDs.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/00-naive/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/00-naive/solution.py
```

The starter prints `Practice not finished` until the expression is filled. The [solution](solution.py) prints `Exercise passed` with the two-token output and the fixed-route output column.

## Revision question

Which matmul dimension grows if a third token selects expert 17? In the separate three-token hand trace, how does the combine kernel find the two contributions for token 2?

<details><summary>Answer</summary>

Expert 17's matmul gains a row, so its `M` grows from 2 to 3. Its weight matrix and the expert count `E` stay the same.

For token 2, read `contributions[2, 0, :]` and `contributions[2, 1, :]` from experts 0 and 2. Apply the corresponding coefficients `weights[2, 0]` and `weights[2, 1]` before summing.

</details>

[Lesson index](../README.md) · [Next · Expert WMMA](../expert-ownership/01-expert-wmma/README.md) · [Alternative · Grouped WMMA](../01-grouped-wmma/README.md)
