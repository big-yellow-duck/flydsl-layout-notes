# FP8 projection measurements on gfx1151

Both optimization steps passed **54 of 54 cases** on the Radeon 8060S, including the 27 primary cases and 27 additional shapes. In runs through M = 1,024, the [dispatcher](../03-dispatch/solution.py) passed **51 of 51** comparisons with per-call FP8 decode and BF16 matmul. It passed **38 of 51** comparisons with BF16 weights kept resident. See the [longer prefill experiment](../../../../../../../experiments/fp8-w8a16-rdna3/README.md#longer-prefill) for M up to 8,192.

[All times and paired ratios](timings.md) · [Raw graph samples](gfx1151.json) · [Weight inventory](inventory.json) · [Experimental schedules](../../../../../../../experiments/fp8-w8a16-rdna3/README.md)

## How much did each step help?

Ratios are paired within each round, with the earlier time divided by the later time. The range and median summarize the 27 case medians. Each case counts once regardless of FLOPs or projection frequency.

| Comparison | Minimum | Median | Maximum | Cases clearing the win rule |
| --- | ---: | ---: | ---: | ---: |
| 01 register decode / 02 packed decode | 1.24× | 1.85× | 2.90× | 27 / 27 |
| 02 packed decode / 03 dispatch | 1.81× | 4.10× | 6.58× | 27 / 27 |
| Separate decode and BF16 matmul / 03 | 1.11× | 3.87× | 5.30× | 27 / 27 |
| Resident BF16 matmul / 03 | 0.89× | 1.75× | 2.23× | 21 / 27 |

Only the first two comparisons determine the lesson sequence. The [two BF16 controls](#what-is-timed) illuminate the cost of weight storage and the effect of rounding.

For example, QKV expands 73,400,320 weight bytes per matrix. The ratio to the resident path changes as more rows reuse the weights.

| QKV M | 03 schedule | 03 µs | Separate µs | Resident µs | 03 TFLOP/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | dot4 | 313.5 | 1,611.7 | 610.4 | 0.47 |
| 32 | pair | 351.2 | 1,646.6 | 643.2 | 13.38 |
| 64 | batch | 379.9 | 1,693.0 | 698.6 | 24.73 |
| 128 | wide | 644.9 | 1,839.2 | 903.0 | 29.14 |
| 256 | tall | 1,183.7 | 2,364.2 | 1,510.5 | 31.75 |
| 512 | tall | 2,494.8 | 3,176.6 | 2,224.1 | 30.13 |
| 1024 | tall | 4,815.3 | 5,306.0 | 4,438.7 | 31.22 |

At M = 1 the three resident matmuls took 1.95× to 2.23× as long as the fused path. At M = 1,024, QKV took 4.82 ms fused and 4.44 ms resident. The smaller FP8 weight payload matters most when each weight serves few rows. As M grows the library matmul can reuse its already expanded tiles. These measurements cannot establish a model-wide token rate.

## Additional row counts

Two follow-up runs used the same three solutions, seeds and timing method. The first added M = 4, 12, 24, 48, 96, 192, 384 and 768. The second measured just the three fused lessons at M = 2,048. Each report computes its own comparison count for the rank rule.

| Workloads | 01 → 02 | 02 → 03 | 03 over separate | 03 over resident |
| --- | ---: | ---: | ---: | ---: |
| [Primary](timings.md) · [samples](gfx1151.json) | 27 / 27 | 27 / 27 | 27 / 27 | 21 / 27 |
| [Intermediate](intermediate.md) · [samples](gfx1151-intermediate.json) | 24 / 24 | 24 / 24 | 24 / 24 | 17 / 24 |
| [M = 2,048](2048.md) · [samples](gfx1151-2048.json) | 3 / 3 | 3 / 3 | — | — |

Counting each projection and M pair once across all 54 cases, the median paired speedups were **1.86×** from 01 to 02 and **4.09×** from 02 to 03. Across the 51 cases with both controls, the medians were **3.74×** over separate decode and **1.61×** over resident BF16. All three projections passed the resident comparison at every tested M through 128.

![Paired speedups against resident BF16 across the primary and intermediate runs](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/resident.svg)

Read each cell as a paired ratio. At M = 1 on the output projection the resident path takes 2.23 times as long as the fused one. Blue marks a ratio above one that falls short of the win rule. Gold identifies a median ratio below one.

At M = 2,048, one BF16 library control value missed the numerical tolerance in the [original extra run](../../../../../../../experiments/fp8-w8a16-rdna3/results/extra-m.txt). Predecoded and per-forward decoded library outputs agreed exactly. The [reproduction and FP64 comparison](../../../../../../../experiments/fp8-w8a16-rdna3/README.md#additional-correctness-check-at-m--2048) identify the affected entry. The rerun kept the same tolerance for the three fused implementations and omitted both library controls. The final kernel took 4.23 ms for output, 9.04 ms for QKV and 10.23 ms for QKVZ. The separate prefill experiment compares the two wider projections with both controls in new, interleaved runs.

## Inputs

The [loader](../fixtures.py) reads the local [NVIDIA Qwen3.8-27B-NVFP4-QAD snapshot](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD/tree/cd46ab575a5a687f0bc3e54251016fc2cc1a6aef). Each timed graph rotates three independent layers. For a stacked projection the loader first verifies that the original FP32 multipliers agree within that layer. It concatenates complete channel rows in the order shown. These are the same contiguous input matrices for every kernel. The graphs keep weights and scales on the GPU.

| Name | Tensor names under the language model layer | Layers | N | K |
| --- | --- | --- | ---: | ---: |
| out | `self_attn.o_proj` | 3, 7, 11 | 5,120 | 6,144 |
| qkv | `self_attn.q_proj`, `k_proj`, `v_proj` | 3, 7, 11 | 14,336 | 5,120 |
| qkvz | `linear_attn.in_proj_qkv`, `in_proj_z` | 0, 1, 2 | 16,384 | 5,120 |

The [inventory](inventory.json) accounts for 94 FP8 weight matrices in the checkpoint. The 2,831,155,200 one-byte values take 2.64 GiB. Expanding all of them to BF16 doubles the raw payload to 5.27 GiB. The difference excludes scale metadata, activations, allocator overhead and all other weights. The benchmark allocates the reference matrices alongside the FP8 matrices for comparison.

Activations are seeded standard-normal samples rounded to BF16. For each seed (619, 2501, 5393) the three matrices use offsets 0, 1 and 2. The inputs model a weight-only projection. They omit activation quantization and model bias. No checkpoint weights are included in the repository.

### Do these layers represent the checkpoint?

The full-graph and long-prefill experiments use the archived dispatcher from before the launch settings were spelled out. The [original projection timings](../../../../../../../experiments/fp8-w8a16-rdna3/results/ownership-timings.tar.xz) supply the estimates in those experiments. The 54 lesson comparisons above were rerun with the explicit settings.

An [independent experiment with all 94 matrices](../../../../../../../experiments/fp8-w8a16-rdna3/README.md#all-94-fp8-matrices) groups them into 52 projections. At M = 1 the graph took **12.34 ms fused**, 64.45 ms with separate decode and 25.18 ms with resident BF16. At M = 64 the corresponding times were 19.58, 66.80 and 27.98 ms. Across ten row counts through M = 2,048, the largest difference from the estimate obtained by weighting the three sampled shapes by their checkpoint counts was 21.7%. The experiment records every BF16 control miss separately and excludes those controls from timing comparisons. These times cover only the independent FP8 projections.

A [paired replay of all 52 projections](../../../../../../../experiments/fp8-w8a16-rdna3/README.md#how-much-did-the-new-dispatcher-change-the-full-graph) compares the previous and final versions of lesson 03 at all 18 row counts. At M = 128, their median times were 33.94 and 26.00 ms respectively. The final version won at M = 12, 16, 24, 32, 96 and 128. The other 12 results were inconclusive.

## What is timed?

- **01, 02 and 03** each launch one FlyDSL kernel per projection. All three read the same BF16 A, raw FP8 B and FP32 scale, accumulate in FP32, scale the sum and write BF16 C. The operation includes all conversion work and any split-K reduction. No dense weight workspace is present on these paths.
- **Separate** uses [a FlyDSL decoder](../separate.py) to expand, scale and round all of B to a dense BF16 matrix on every replay, followed by `torch.mm(a, w.T, out=c)`. The graph includes both operations.
- **Resident** starts with `w = (b.float() * scale).bfloat16()` prepared once, then times just the same library matmul. This models the weight memory and forward timing of a load-time BF16 expansion. Its setup cost is excluded.

The two controls round each scaled weight to BF16 before multiplying. Their FP32 reference uses that rounded weight. The fused reference multiplies FP32 representations of A and unscaled B, then applies the multiplier. This distinction matters for cancellation. All primary outputs satisfy `abs(error) ≤ 0.0001 + 0.004 × abs(reference)` elementwise. Replays vary the activations, flip the sign bits of the FP8 inputs and halve the scale to expose stale data. Guard rows detect stray stores. These validation passes are outside the timed samples.

### Rounding against one FP32 reference

[precision.py](../precision.py) compares both outputs with the same FP32 calculation, `(A.float() @ B.float().T) * scale`. The [numerical comparison](precision.json) covers all three projections at M = 1, 64, 384, 1,024, 2,048, 4,097 and 8,192. Each of the 21 cases pools squared errors and reference energy across three layers with activation seeds 619, 620 and 621. The relative L2 error is `||output − reference||₂ / ||reference||₂`.

The median relative error was **0.166%** for the fused dispatcher and **0.230%** for resident BF16. Applying the scale after accumulation gave a smaller error in all 21 cases. The two outputs differed in 41.1% of their BF16 elements. The fused path passed the elementwise tolerance throughout this check. These results describe rounding on these inputs. They do not measure model accuracy.

### Timing and promotion rule

[benchmark.py](../benchmark.py) warms each path, captures the three forwards and changes activation values by copying into the captured buffers. Each timing synchronizes the replay stream before and after a batch of graph replays. The host monotonic clock includes replay submission and the final wait. Divide elapsed time by three times the replay count to obtain µs per projection. For M ≤ 64 use three replays, through M = 256 use two, and above that use one. Compilation, file reads, stacking the checkpoint matrices and reference checks are outside the timed interval.

For each seed, 11 rounds interleave the implementations. Each even-indexed round shuffles the order and the next round reverses it. The first two rows of the summary require a win for every individual workload. For each case the three seed medians of the paired ratios must **each exceed 1.05×**, and a conservative lower order statistic of the pooled 33 ratios must **exceed 1.02×**.

The primary report uses the sixth smallest ratio. The rank is chosen from a binomial sign bound with a 0.01 error budget divided across 108 comparisons, including the controls. The smallest lower statistics across cases were 1.19× for 01 / 02 and 1.79× for 02 / 03. Shared clocks, thermal state and neighboring graph replays can correlate observations. The rule is an empirical screen for repeatability on this machine. Its statistical interpretation assumes independent pairs.

### Device and assembly

Recorded on AMD Radeon 8060S Graphics (gfx1151), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. The [gfx1151](gfx1151-isa.json) and [gfx1100](gfx1100-isa.json) compile-only audits cover 36 builds per target. Two check the earlier lessons. The dispatcher contributes 17 combinations of tile and row grouping, each compiled with both scalar and per-channel scales. The [audit](../inspect_isa.py) checks the required block dimensions, BF16 dot or WMMA instructions and the dispatcher's 44-byte argument segment. Four buffer pointers and the two live row extents account for the arguments and alignment padding. The builds have zero private bytes and no scratch loads or stores. The counts are static instruction occurrences. Each dispatcher row includes the explicit launch settings and the SHA-256 of the generated assembly. All 68 hashes match the corresponding `adjacent` entries in `naming/assembly.json` in the [ownership archive](../../../../../../../experiments/fp8-w8a16-rdna3/results/ownership.tar.xz). Hardware timing and numerical validation cover gfx1151 only.

The [comparison with the previous dispatcher](../../../../../../../experiments/fp8-w8a16-rdna3/README.md#explicit-copy-ownership) uses the same three-layer timing boundaries. It includes the tile changes and the explicit copy plans. The final version passed the win rule in **14 of 54 cases**. The other 40 were inconclusive. These measurements compare two versions of lesson 03. The promotion comparison uses lesson 02.

## Reproduce the measurements

Run from the repository root in the locked environment. `--snapshot` alone uses the cached revision above. Provide the directory explicitly if stored elsewhere. The loader never downloads weights.

```bash
track=lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16
pixi run --locked python "$track/fixtures.py"
pixi run --locked python "$track/verify.py"
pixi run --locked python "$track/benchmark.py" --snapshot --separate > /tmp/fp8.json
pixi run --locked python "$track/report.py" /tmp/fp8.json --m 1 8 16 32 64 128 256 512 1024
```

The follow-up runs use the same driver.

```bash
pixi run --locked python "$track/benchmark.py" --snapshot --separate \
  --m 4 12 24 48 96 192 384 768 > /tmp/fp8-intermediate.json
pixi run --locked python "$track/benchmark.py" --snapshot --without-resident --m 2048 > /tmp/fp8-2048.json
pixi run --locked python "$track/precision.py" --m 1 64 384 1024 2048 4097 8192
```

[report.py](../report.py) verifies the source hashes, sample counts, medians and paired comparisons before printing Markdown. To inspect one path without the checkpoint, run a short synthetic example. Two rounds are sufficient for a smoke check.

```bash
pixi run --locked python "$track/benchmark.py" --kernel "03=$track/03-dispatch/solution.py" \
  --projections out --m 1 16 64 512 --rounds 2 --replays 1 > /tmp/fp8-smoke.json
```

[Back to dispatch](../03-dispatch/README.md) · [FP8 W8A16](../README.md)
