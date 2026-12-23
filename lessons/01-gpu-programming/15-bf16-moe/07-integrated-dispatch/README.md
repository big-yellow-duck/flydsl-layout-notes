# 07 · Choose a BF16 expert graph and replay it with new routes

A batch can keep its shape while one expert gains a row. **Which part of the schedule can change on replay?** Choose the kernel family from tensor dimensions before capture. Let its workgroups decide which rows to process from the IDs in GPU memory on each invocation.

The [standalone solution](solution.py) brings together the four schedules from the [Qwen4 comparison](../expert-ownership/results/README.md). Copy that one file to use the selector. The [five input tensors](../README.md) cover the routed SwiGLU experts from hidden states and routing decisions through the final weighted sum. The caller supplies the router and any shared expert.

## Select by token count

```python
from solution import Config, moe_bf16, select_config

assert select_config(316) is Config.MIXED
out = moe_bf16(x, w1, w2, topk_weights, topk_ids)
```

`select_config(T, H, E, I, S)` defaults to the Qwen4-35B-A3B routed dimensions `(H, E, I, S) = (2048, 256, 512, 8)`. The launcher reads all five dimensions from its inputs. Use the number of input tokens `T` before expanding the `S` slots.

| Tokens at these dimensions | Preset | Work in the graph |
| --- | --- | --- |
| 1–128 | [`COUNTED`](../expert-ownership/08-counted-decode/README.md) | Compact assignments by expert, run fused batches, combine slots. |
| 129–512 | [`MIXED`](../prefil/medium/01-tile-dispatch/README.md) | Fuse tiles of at most 16 live rows in LDS. Use separate grouped projections for the rest. |
| 513–1,023 | [`SORTED`](../prefil/04-sorted-weights/README.md) | Scatter IDs with their coefficients, run grouped projections and check each slot during reduction. |
| 1,024 and above | [`VALID`](../prefil/05-valid-routes/README.md) | Use the current valid-route count to skip the ID checks when every slot is valid. |

`T = 0` returns an empty BF16 output without a launch. Other widths, expert counts or slot counts default to `COUNTED`, following the [original policy](../../../../tools/compare_expert_ownership.py). The grouped tile `(M,N,K)` is `(64,32,128)` through 2,048 Qwen4 tokens and `(128,64,64)` above that. A forced grouped call at other dimensions uses `(16,32,32)`. The fused paths check the 64 KiB LDS budget. Use a grouped preset if the intermediate width exceeds it. The lesson also checks for signed 32-bit element offsets.

To compare schedules at a fixed shape, pass `config=Config.SORTED` or another member of this file's `Config`. A preset identifies a whole sequence of launches. The tile choices are internal to that sequence.

## Move a tile between workgroups

Take [the 316-token recording](../../../../experiments/qwen4-bf16-comparison/routing/replays/queue1/mixed-129-512-p50.npz). The contiguous BF16 input `x[316,2048]` has element strides `(2048,1)`. The int32 IDs and FP32 coefficients both have shape `[316,8]` and strides `(8,1)`. Token 4, slot 3 is route `4 × 8 + 3 = 35`. It selects expert 225 at weight about 0.13944.

The host selects `MIXED`. Its worklist reserves `ceil(2528 / 64) + 255 = 295` records. The GPU counts 211 live tiles. One record contains `[expert, first sorted row, live rows, first tile for this expert, tile count for this expert]`.

![The same 316-token graph moves expert 98 from 16 fused rows to 17 grouped rows after the ID at route 35 changes.](../../../../assets/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/switch.svg)

1. **Recorded IDs.** Expert 98 has one record, `tiles[84] = [98,924,16,84,1]`. In the contiguous `[295,5]` descriptor view its row count sits at int32 offset `84 × 5 + 2 = 422`. The fused grid has `min(295 × 16, 256 × 16 + 128) = 4224` workgroups of 64 threads. Workgroup `84 × 16 = 1344` takes the tile. The waves share the activation in LDS.
2. **Controlled edit.** Set only `topk_ids[4,3] = 98`. The next replay builds `[98,924,17,84,1]`. The fused grid skips it. The grouped gate/up and down grids now handle it, using 16 and 64 column tiles respectively. For this single-tile expert, the first gate/up block is `84 × 16 = 1344` in the **other** grid. Its output goes through the global BF16 activation buffer.
3. **Restore.** Set the ID back to 225. The old split returns. Only token 4's output changed during the edit. For example, `out[4,5]` moved from 0.1962890625 to 0.24609375 and back. The precise order of rows inside one expert can vary because the scatter uses atomics.

The two GPU tests in [`_fused_batch_impl` and `_grouped_projection_impl`](solution.py) are complementary. The grouped grid reads `rows` after permuting tiles within an expert.

```python
fuse_tile = (task % SPACING == 0) & (rows <= FUSE_ROWS)
```

```python
if fx.const_expr(MIXED):
    active = active & (rows > FUSE_ROWS)
```

Reproduce the [one-slot replay](../../../../experiments/moe-integrated-dispatch/switch_route.py) or inspect the [recorded descriptors](../../../../experiments/moe-integrated-dispatch/results/switch.json). The experiment uses recorded routing and seeded expert weights. The edit is a test of dispatch.

## Allocate for one capture

Pass the same preset to workspace sizing and launch. For automatic dispatch, omit it in both places. This example assumes the inputs are already on the current ROCm device and the warm-up and capture run on the same side stream.

```python
import torch
from solution import _workspace_spec

shape = (x.shape[0], x.shape[1], w2.shape[0], w2.shape[2], topk_ids.shape[1])
preset = select_config(*shape)
workspace = {
    key: torch.empty(size, device=x.device, dtype=dtype)
    for key, size, dtype in _workspace_spec(shape, preset)
}
out = torch.empty_like(x)
inputs = (x, w1, w2, topk_weights, topk_ids)


def call():
    return moe_bf16(*inputs, config=preset, out=out, workspace=workspace)


call()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
    call()
graph.replay()
```

Keep input, output and workspace storage alive and at fixed addresses. Copy the next IDs and coefficients into the existing tensors before replay. Use a separate workspace for concurrent graphs. Changing the shape or preset needs another capture. See [the paired experiment](../../../../experiments/moe-integrated-dispatch/README.md) for a complete driver and graph-only measurements.

## Check the result by hand

`trace_inputs()` uses `(T,H,E,I,S) = (3,1,4,1,2)`, so the default is `COUNTED` with local enumeration. The fused grid has four 32-thread workgroups. The combine grid has three, one per token. The BF16 gate/up weights have shape `[4,2,1]` and strides `(2,1,1)`. Down uses `[4,1,1]` and `(1,1,1)`.

Token 1 has input 2, IDs `[1,0]` and weights `[0.25,0.75]`. Route 2 sees a zero gate. Route 3 reads expert 0's gate and up weights 1 and 2. Its rounded SiLU is 1.7578125. Multiplying by 4 gives 7.03125. The down weight is 1, so `7.03125 × 0.75 = 5.2734375` rounds to BF16 5.28125.

![The output at token 1, channel 0 is 5.28125 with both routes and zero after masking the only nonzero slot.](../../../../assets/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/result.svg)

The exercise also pins `VALID`. It fills the old contribution buffer with NaNs and changes route 3 to −1. The GPU counts five valid slots out of six. Reduction checks each ID and skips the stale value.

## Check the integrated graph

The [paired tests](../../../../experiments/moe-integrated-dispatch/README.md) matched the selected standalone kernels exactly on 125 fixed replay entries and 372 changing 64-token calls. In the [native vLLM comparison](../../../../experiments/moe-integrated-dispatch/README.md#native-vllm-comparison), the integrated BF16 launcher was 1.08× to 2.22× as fast as its default Triton control on eight recorded sizes, with a median of 1.26×. The Radeon 8060S had no matching vLLM tuning file. The timing covers complete graph replays of the routed layer, including scheduling and reduction.

## Practice

1. **TODO 1** — Fill in `use_counted`. Select the counted path for every shape outside the measured dimensions and for Qwen4 batches through 128 tokens. Use `tokens` directly.

The [starter](practice.py) supplies all kernels and checks. Run it and the [solution](solution.py) from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/practice.py
pixi run --frozen python lessons/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/solution.py
```

Expect `Practice not finished: Fill in use_counted.` until you fill the TODO. The completed exercise checks selector edges, both grouped tile sizes, all four presets, output reuse and the masked result against PyTorch. It prints `Exercise passed: out[1, 0] = 5.28125, masked = 0.0`.

<details>
<summary>Can the 316-token graph switch to COUNTED when every token chooses the same eight experts?</summary>

No. Its captured launches stay fixed. The counts, the active tiles and the split between fused and grouped work can all change. To change the family, choose a different preset and capture it.

</details>

[FlyDSL](https://github.com/ROCm/FlyDSL) · [AMD WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous · Adaptive dispatch](../06-adaptive-dispatch/README.md) · [BF16 MoE](../README.md) · [Next · Attention decode](../../16-attention/README.md) · [NVFP4 integration](../../17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md)
