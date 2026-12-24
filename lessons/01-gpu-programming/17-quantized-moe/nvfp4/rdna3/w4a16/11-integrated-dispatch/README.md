# 11 · Dispatch NVFP4 routed experts from one file

[Direct routes](../decode/small/07-direct-routes/README.md) and [cooperative prefill](../prefil/10-down-tails/README.md) consume the same checkpoint bytes. They use very different workgroups. This lesson puts six measured schedules behind `moe_nvfp4` and shows when the GPU can change work assignments inside a captured graph.

Copy the [standalone solution](solution.py) for all six paths. It embeds the [replay policy](../../../../../../../experiments/nvfp4-moe-rdna3/replay.py) and uses the [W4A16 input contract](../README.md#one-launcher-throughout). For the byte format, see [NVFP4 matmul](../../../../../14-quantized-matmul/nvfp4/format/README.md).

## Select the graph from shape

```python
from solution import Schedule, moe_nvfp4, select_schedule

assert select_schedule(316) is Schedule.MIXED
out = moe_nvfp4(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids)
```

The launcher infers `(T,H,E,I,S)` from the tensors. `select_schedule(T)` defaults the remaining dimensions to `(2048,256,512,8)`, as measured for Qwen4-35B-A3B on gfx1151. The following table shows the default schedule for each token range. The number of route slots `R = T × S` determines buffer sizes and how the GPU builds its lists.

| Tokens | Schedule | Main work |
| --- | --- | --- |
| 1–3 | [`DIRECT`](../decode/small/07-direct-routes/README.md) | One original route per group of columns, with no sort. |
| 4–12 | [`STRIPS`](../decode/small/08-column-strips/README.md) | Visit column strips across the original routes. |
| 13–128 | [`BATCHED`](../decode/batched/07-buffer-down/README.md) | Four-row gate/up dots and a 16-row WMMA down projection. |
| 129–512 | [`MIXED`](../decode/batched/09-common-down/README.md) | Split gate/up by each expert's live count. Join the two lists for down. |
| 513–1,536 | [`MEDIUM`](../prefil/medium/06-buffer-loads/README.md) | One wave computes two 16-row WMMA bands for both projections. |
| 1,537 and above | [`LONG`](../prefil/10-down-tails/README.md) | Four waves share a 96-row gate/up tile. Down uses 64 rows and a separate grid for tails of 1–32. |

Zero tokens return an empty output. To pin the whole graph, including its workspace, pass `config=Schedule.BATCHED` or another member of `Schedule`. The older names `Config` and `select_config` remain aliases for replay scripts.

### Shape-specific limits on gfx1151

Each number is the last token count assigned to that schedule. Larger batches use `LONG`. The selector looks up the exact tuple of widths, expert count and top-k. Unlisted tuples and other supported devices use the first row.

| Shape (H, E, I, S) | DIRECT | STRIPS | BATCHED | MIXED | MEDIUM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default, including (2048, 256, 512, 8) | 3 | 12 | 128 | 512 | 1536 |
| (2048, 256, 512, 2) | 3 | 48 | 128 | 1024 | 1536 |
| (2048, 256, 512, 16) | 3 | 12 | 96 | 256 | 1536 |
| (2048, 512, 512, 8) | 3 | 12 | 128 | 640 | 1536 |
| Inkling 2 Mini (2304, 128, 1152, 8) | 2 | 8 | 40 | 192 | 1023 |

At 54 tokens both top-8 models have 432 slots. The Qwen4 shape takes `BATCHED`. Inkling 2 Mini takes `MIXED`, so its gate can use WMMA for experts with at least five live rows. The [Inkling measurements](../../../../../../../experiments/moe-integrated-dispatch/README.md#inkling-2-mini) show the effect of changing the load pattern and schedule separately.

## Follow one packed row

Use contiguous BF16 activations, packed uint8 weights, uint8 or E4M3FN scales, two FP32 global multiplier vectors and FP32 coefficients with int32 expert IDs. Both widths must be positive multiples of 16. Use `1 ≤ S ≤ E`. The call starts after routing and ends at the reduced BF16 token output.

Expert IDs remain int32. In a gate/up bank with `H = I = 2048`, one expert spans `2I × H/2 = 4,194,304` bytes. Expert 512 starts at byte 2³¹. The helper `_expert_rows` widens the ID before the slice applies the expert stride. For a large bank the WMMA path then builds the buffer descriptor from that expert's matrix.

```python
index64 = expert.to(fx.Int64)
weight_rows = fx.slice(packed, (index64, None, None))
groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
```

The last axis of `groups` selects the packed K window. The signed 32-bit limits apply to `H × I`, `R × H` and `R × I` individually. Grouped schedules use a global worklist when there are more than 1024 routes, at least 1024 experts, or a cooperative `LONG` launch. This keeps a count of 1024 distinct tiles out of the local scan's ten-bit field.

### Choose a WMMA load for each projection

A schedule decides how to assign rows. Inside `_wave_impl`, `wave_layout(K)` chooses the first matching row below, independently for gate/up (`K = H`) and down (`K = I`). One K16 group holds eight packed bytes and one scale byte.

| K divisible by | Groups per lane | Half-waves sharing the window | K values per iteration | Example K |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 8 | 2 | 256 | 2304 |
| 128 | 4 | 2 | 128 | 1152 |
| 64 | 4 | 1 | 64 | 704 |
| 16 | 1 | 1 | 16 | 80 |

For Inkling's down projection a packed row contains 576 bytes and 72 scales. Lanes 3 and 19 own the same output column. In the first iteration they fetch bytes 0–31 and 32–63 respectively, with scales 0–3 and 4–7. A shuffle with XOR mask 16 lets both halves consume both groups of four scales in order. Nine iterations cover the row. At K = 704, each lane reads all four groups itself for 11 iterations. Unaligned inputs retain narrow copies.

### Share the dot product and choose the activation

`_dot_impl` specializes the same packed BF16 dot loop for one original route or four sorted gate rows. The direct path receives IDs and weights. The grouped path receives sorted IDs, tiles and counts. Only the direct down projection applies the route coefficient in this kernel.

Gate/up produces two halves of width `I` for each token and expert. All three kernel families call `_activate_and_mul` on the corresponding gate and up values after BF16 projection rounding. The checkpoint rows stay in gate-then-up order. Convert interleaved checkpoints before passing them to this lesson.

```python
assert select_schedule(54, 2304, 128, 1152, 8) is Schedule.MIXED  # gfx1151
out = moe_nvfp4(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids,
                activation=("situ", 4.0, 25.0))
```

The default `"silu"` and optional `"gelu_tanh"` round the activated gate to BF16 before multiplying by up. For SiTU, let `cap(x,b) = b × tanh(x/b)`. Inkling computes `cap(gate,4) × sigmoid(gate) × cap(up,25)` in FP32 and rounds the product to BF16. The sigmoid sees the original gate. Use `None` as the third tuple entry to leave up uncapped.

## Watch one expert switch gate kernels

Start with the [316-token recording](../../../../../../../experiments/qwen4-bf16-comparison/routing/replays/queue1/mixed-129-512-p50.npz). Both routing tensors are contiguous `[316,8]` with strides `(8,1)`. Token 4, slot 3 occupies offset 35. Its ID is 225 and the coefficient is about 0.13944. The host selects `MIXED`.

The 2,528 routes need four scheduling launches to clear, count, index and scatter. The result is one sorted array of original route IDs and two int32 descriptor lists. Each descriptor holds `[expert, first sorted row, live rows]`. Its final axis has stride 1 and a new record starts every three elements.

![The recorded call has 95 dot tiles and 195 WMMA gate tiles. A fifth route moves expert 28 to the WMMA gate and leaves the down grid at 290 live tiles.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/switch.svg)

1. **Recorded IDs.** Expert 28 has four rows starting at sorted position 154. The GPU writes `light[11] = [28,154,4]`. Gate/up uses 32 lanes per output column at `K = 2048`. The first column belongs to workgroup `11 × 512 = 5632` of the dot grid.
2. **Controlled edit.** Set only `topk_ids[4,3] = 28`. The fifth row moves the whole expert into `tiles[13] = [28,154,5]`. A single-wave WMMA workgroup covers 16 columns. Workgroup `13 × (512 / 16) = 416` now owns its first gate/up columns. Both gate paths write into `activated[2528,512]` with strides `(512,1)`.
3. **Common down.** The same graph sees `total = [195,2528,95]` and then `[196,2528,94]`. Both give 290 live descriptors for down. Its 16-row capacity is `ceil(2528 / 16) + 255 = 413`. Surplus groups return before reading a descriptor.

In [`_wave_impl`](solution.py), `JOIN` is a compile-time constant for the mixed down projection. The values in `total` come from this replay.

```python
tasks = total[0]
if fx.const_expr(JOIN):
    tasks = tasks + total[2]
```

The [one-slot driver](../../../../../../../experiments/moe-integrated-dispatch/switch_route.py) restores ID 225 and checks that the original output returns. The [saved results](../../../../../../../experiments/moe-integrated-dispatch/results/switch.json) include the descriptors from all three invocations. The recorded inputs supply the routes and coefficients. The driver uses seeded weights and hidden states.

### Why can another token change?

`out[4,5]` moves from 0.1962890625 to 0.12890625. Token 215 already selected expert 28, so its gate also switches from dots to WMMA. These algorithms accumulate in a different order. For route 1723, the activation at channel 9 changes from 0.0751953125 to 0.07568359375. Five final channels of token 215 change, by at most 0.001953125. The other 314 token outputs stay identical.

The driver matches the four pre-existing expert 28 activation rows to a forced `BATCHED` call before the edit and a forced `MEDIUM` call afterward. Both comparisons are exact. Both full results pass the independent PyTorch check. See [the rounding check](../../../../../../../experiments/moe-integrated-dispatch/README.md#change-one-route-in-the-same-graph).

## Reuse storage during capture

Use the same schedule for allocation and launch. Notice that `w2` stores two weights per byte, so its last extent is `I / 2`. Here all input buffers are ready on one non-default ROCm stream.

```python
import torch
from solution import _workspace_spec

shape = (x.shape[0], x.shape[1], w2.shape[0], 2 * w2.shape[2], topk_ids.shape[1])
schedule = select_schedule(*shape)
workspace = {
    key: torch.empty(size, device=x.device, dtype=dtype)
    for key, size, dtype in _workspace_spec(shape, schedule)
}
out = torch.empty_like(x)
inputs = (x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids)


def call():
    return moe_nvfp4(*inputs, config=schedule, out=out, workspace=workspace)


call()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
    call()
graph.replay()
```

Keep the tensors alive and copy new values into their existing storage. Each replay rebuilds the palette from the global multipliers. The sorted paths also regenerate their worklists. Give concurrent graphs separate scratch and outputs. A change of shape, schedule or activation needs another capture. The [paired replay experiment](../../../../../../../experiments/moe-integrated-dispatch/README.md) includes a complete driver.

## Check two slots by hand

`trace_inputs()` gives `(T,H,E,I,S) = (2,256,3,256,2)`. The default `DIRECT` graph has six palette workgroups of 256 threads, 128 wave32 groups in each projection and four 128-thread reduction groups. Each projection has four K64 chunks. Four lanes cooperate on a column and one wave covers eight columns.

Token 0 has `x[0,163] = 2`, IDs `[2,0]` and coefficients `[0.75,0.25]`. The contiguous packed `w1[3,512,128]` has byte strides `(65536,128,1)`. For expert 2 the gate byte `w1[2,3,81]` holds `0x20`. The up byte `w1[2,259,81]` holds `0x60`. K index 163 uses both high nibbles. Scale group 10 has byte `0x38`, and the global multiplier is 0.5. The decoded weights are 0.5 and 2.

Gate 1 and up 4 produce BF16 activation 2.921875. The contiguous `w2[3,256,128]` has strides `(32768,128,1)`. Intermediate index 3 uses the high nibble in byte 1. At output channel 5, expert 2 reads `0xC0` and expert 0 reads `0x40`. Their scaled down weights are −1 and +1.

![After weighting and rounding, the slots contribute minus 2.1875 and plus 0.73046875. Masking slot zero leaves the positive contribution.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/result.svg)

The slot sum rounds to −1.453125. The exercise also forces `LONG` on this tiny input, fills the old contribution buffer with NaNs and masks route 0. Three valid routes remain. Only slot 1 contributes to token 0.

## Check the integrated graph

The [original paired tests](../../../../../../../experiments/moe-integrated-dispatch/README.md) matched the selected standalone kernels exactly on 125 fixed replay entries and 372 changing 64-token calls. In the [native vLLM comparison](../../../../../../../experiments/moe-integrated-dispatch/README.md#native-vllm-comparison), the integrated NVFP4 W4A16 launcher was 3.11× to 5.32× as fast as its default Triton control on eight recorded sizes, with a median of 3.79×. The Radeon 8060S had no matching vLLM tuning file. The timing covers complete graph replays of the routed layer, including scheduling and reduction.

## Practice

1. **TODO 1** — Fill in `fits` in `select_schedule`. Compare the token count with each inclusive limit. If no limit matches, the supplied final return picks `LONG`.

The [starter](practice.py) includes all kernels, fixtures and checks. Compare with the [solution](solution.py). Run from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py
```

Expect `Practice not finished: Fill in fits.` at first. The completed exercise checks both sides of every cutoff, compares the default and all six forced schedules with a separate PyTorch decode, reuses output storage and tests a masked slot. It also checks SiTU and GELU-tanh on both four-group WMMA layouts. It prints `Exercise passed: out[0, 5] = -1.453125, masked = 0.73046875`.

<details>
<summary>Does a fifth row for expert 28 require another graph capture?</summary>

No. The selected graph already contains both gate grids. The scheduler emits a WMMA descriptor instead of a dot descriptor. The common down grid can read either list.

</details>

[FlyDSL](https://github.com/ROCm/FlyDSL) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous · Down tails](../prefil/10-down-tails/README.md) · [W4A16 MoE](../README.md) · [Next · Prefill row reuse](../12-prefill-row-reuse/README.md) · [Graph results](../results/README.md) · [BF16 integration](../../../../../15-bf16-moe/07-integrated-dispatch/README.md)
