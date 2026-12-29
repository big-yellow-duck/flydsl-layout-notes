# NVFP4 W4A16 routed experts

One token can send eight rows of work to eight different experts. Which of those experts will have enough rows to fill a matrix tile? The router decides that at runtime. This track shows how the answer changes the choice of instructions, tile sizes and shared storage.

Carry the scaled BF16 lookup from [format lesson 06](../format/06-route-palettes/README.md) into both projections. The common path groups routes by expert, so all routes for an expert can reuse one palette per projection. Each standalone lesson includes its own decoder.

Start with [01 · Routed WMMA](01-routed-wmma/README.md), then follow the common sequence to 04. Each numbered step changes one strategy. Two branches after 04 handle different row counts. A branch compares with its own predecessor on its declared workload. All examples run independently.

| Common path | What changes |
| --- | --- |
| [01 · Routed WMMA](01-routed-wmma/README.md) | Decode K32 windows with expert palettes, fuse gate/up with SiLU and restore the weighted route order. |
| [02 · Wide loads](02-wide-loads/README.md) | Widen gate/up to K64 while keeping down at K32. |
| [03 · Expert palettes](03-expert-palettes/README.md) | Share a K128 gate/up window between paired lanes. Each reads the scale keys. |
| [04 · Half-wave loads](04-half-wave-loads/README.md) | Share both packed data and scales in both projections, with K128 per lane. |

| Workload | Where to go next |
| --- | --- |
| Few rows per expert | [Decode](decode/README.md) splits K across lanes for packed dot products. Follow the [small](decode/small/README.md) and [batched](decode/batched/README.md) examples to see why the two projections can need different shapes. |
| More rows per expert | [Prefill](prefil/README.md) reuses each decoded weight across more rows. The longest prompts share both operands in LDS. |
| [11 · Integrated dispatch](11-integrated-dispatch/README.md) | Choose one of four schedules before capture and follow a changed expert count through the live worklist. |
| [12 · Tuned dispatch](12-tuned-dispatch/README.md) | Reuse a gate panel across up to 48 live rows per wave. Share the down route and coefficient across both output panels. |
| Choosing a path | [Graph timings, counter evidence and validation](results/README.md) cover the recorded workload and crossover points. |

## One launcher throughout

```python
out = moe_nvfp4(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids)
```

[Column strips](decode/small/08-column-strips/README.md#read-the-launcher) prepares `palette = prepare_palette(g1, g2)` once per layer and passes `palette` in place of the two tensor scales.

Here `T` counts tokens, `H` is hidden width, `I` is intermediate width, `E` counts experts and `S` counts selected slots. The inputs are contiguous in the axis order shown.

| Tensor | Shape | Storage and meaning |
| --- | --- | --- |
| `x`, `out` | `[T, H]` | BF16 hidden states |
| `w1` | `[E, 2I, H/2]` | uint8, gate then up in the row dimension |
| `w2` | `[E, H, I/2]` | uint8 down weights |
| `s1`, `s2` | `[E, 2I, H/16]`, `[E, H, I/16]` | E4M3FN bytes or `torch.float8_e4m3fn` views |
| `g1`, `g2` | `[E]` each | FP32 multipliers, one per expert for each projection |
| `topk_ids`, `topk_weights` | `[T, S]` | int32 expert IDs and FP32 coefficients, aligned by slot |

The low nibble holds even K, the high nibble odd K. For row `n` of expert `e`, reconstruct the weight at `k` as `BF16(E2M1(code) × (E4M3FN(s[e,n,k//16]) × g[e]))`. If a checkpoint stores reciprocal factors, pass the actual multipliers. See [NVFP4 format](../../../../14-quantized-matmul/nvfp4/format/README.md) and the [matmul LUT](../../../../14-quantized-matmul/nvfp4/rdna3/format/07-dequant-lookup/README.md).

All lessons require positive multiples of 16 for both widths and `1 ≤ S ≤ E`. Expert IDs stay in int32. For large banks, the kernels widen the expert index to int64 before applying the weight and scale strides. Within a single expert and in the route buffers, element offsets still use signed int32. This requires `H × I`, `R × H` and `R × I` each to be below `2**31`. The [integrated launcher](11-integrated-dispatch/README.md#follow-one-packed-row) supports SiLU, GELU-tanh and SiTU. All lessons support `T = 0`. Use one ROCm device with autocast off for inference. [Column strips](decode/small/08-column-strips/README.md#reuse-scratch-memory) accepts `workspace13=` and `workspace2=` and allows output to reuse `workspace13`. In other lessons, pass a non-overlapping `out=` or a `workspace=` dictionary to reuse allocations. Omitted entries are allocated as needed. The private `_workspace_spec((T,H,E,I,S))` gives the sizes for that lesson. Palette storage needs 16-byte alignment.

## What is inside a replay?

1. Flatten a route as `r = token × S + slot`. Count IDs in `[0,E)`, group their route IDs by expert and describe each tile with `(expert, first, rows)`. Duplicate choices retain their own slots. Negative and oversized IDs contribute zero.
2. Rebuild the scale lookup from both vectors of global multipliers on each replay. Two sets of E banks cost 2 MiB at E = 256. Weight rows stay in the original packed layout.
3. Gather `x[r // S]`. Accumulate the gate and up projections in FP32, round each to BF16, round SiLU to BF16, then round its product with up to BF16. Store that activation at the compact sorted row.
4. Accumulate down in FP32, multiply by `topk_weights.flatten()[r]` once and round to BF16. Write `parts[r]`.
5. Sum the original slots in FP32 and round once to BF16. The valid-route count lets the reducer skip ID tests when every route is valid.

[Column strips](decode/small/08-column-strips/README.md) and its direct order skip the histogram, sort and tile lists entirely. They index activations and down outputs by the original route. When there are fewer routes than experts, a route owns a private palette bank. Otherwise each expert owns a bank. These versions check the original IDs in the reducer.

Most sorted kernels use one workgroup when both routes and experts fit. The scheduler rounds `max(R, E)` up to a multiple of 32 threads and pads the expert histogram to a whole number of waves. For example, 48 routes and 513 experts need 544 threads. The palette still has 256 rows per bank because a scale byte has 256 possible values.

The local scan handles up to 1,024 routes and 1,024 experts. Kernels that pack two tile counts into ten bits each switch to the global worklist at 1,024 experts so neither field overflows. Outside the local range, separate GPU launches clear and count, index the experts, then scatter the route IDs. [Down tails](prefil/10-down-tails/README.md) uses those four launches at every size because it keeps three tile counts and one row count. A projection with row tile `B` needs `sum_e ceil(count[e] / B)` work items along M. Capture reserves at most `min(R, ceil(R / B) + min(E,R) − 1)` entries for `R = T × S > 0`. Unused blocks check the device count and return. A graph can therefore change its active experts without a host readback.

[Counted experts](decode/batched/08-counted-experts/README.md) and [common down](decode/batched/09-common-down/README.md) split short and large experts into two lists from the same row counts. The [96-row gate](prefil/08-gate-rows/README.md) uses separate row counts per tile for gate/up and down. [Active waves](prefil/09-active-waves/README.md) skips private math for empty wave rows. [Down tails](prefil/10-down-tails/README.md) sends the last 1–32 rows of a down tile to a separate cooperative grid. All sorted variants preserve a single compact activation order, even with different tile sizes.

The benchmark supplies the router's outputs. Router logits, top-k selection, a shared expert, expert parallelism and serving overhead are outside this operation. The [replay harness](../../../../../../experiments/nvfp4-moe-rdna3/README.md) uses real choices and coefficients with a seeded NVFP4 checkpoint and BF16 activations. It tests the routed layer only.

## Pick a kernel for a recorded shape

Copy the [latest standalone solution](12-tuned-dispatch/solution.py) for automatic selection. Allocate any reusable workspace with that same file. Its `ShapeConfig` selector uses tuned `gfx1151` presets for shape-specific token cutoffs, gate tile heights and dot layouts, and the [default selector table](12-tuned-dispatch/README.md#choose-a-schedule) elsewhere. The [integration lesson](11-integrated-dispatch/README.md) shows how to override the preset, allocate scratch and capture one graph. For the recorded Qwen4 shape, a 64-token graph uses [four-row gate dots with a 16-row down projection](decode/batched/07-buffer-down/solution.py). A 316-token graph uses [two gate paths and one common down projection](decode/batched/09-common-down/solution.py). An 8,027-token graph uses [cooperative LDS tiles and a short down grid](prefil/10-down-tails/solution.py).

The [original experiment driver](../../../../../../experiments/nvfp4-moe-rdna3/replay.py) uses the historical six-way policy from `x.shape[0]` before capture. To reuse the graph, keep tensor addresses and shapes fixed, update the contents of the input buffers and replay. The graph rebuilds the worklist from those values. The [changing-route test](../../../../../../experiments/nvfp4-moe-rdna3/changing.py) shows how to update IDs and coefficients without recapturing.

## Try the example

Run from the repository root with the course environment. Each practice stops at its numbered TODO until you supply the expression.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/01-routed-wmma/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/01-routed-wmma/solution.py
```

[RDNA 3](../README.md) · [Start · Routed WMMA](01-routed-wmma/README.md) · [Results](results/README.md)
