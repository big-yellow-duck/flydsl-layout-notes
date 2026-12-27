# BF16 MoE · Expert ownership and fusion

Start with [00 · Naive](../00-naive/README.md). Then follow route 3 through the eight lessons below. The inputs are the original BF16 tokens and weights plus preselected IDs and FP32 coefficients. Every launch count includes all work after routing, from the first scan or worklist initialization through the final store.

| Stage | Launches | What changes |
| --- | ---: | --- |
| [01 · Expert WMMA](01-expert-wmma/README.md) | 3 | Split route scans into 128-route windows. Each expert-window pair gets a wave. |
| [02 · Register weights](02-register-weights/README.md) | 3 | Gather eight aligned BF16 inputs per lane and load full weight tiles directly into WMMA registers. |
| [03 · Fused expert](03-fused-expert/README.md) | 2 | Reuse one complete activation tile in LDS across all down columns. |
| [04 · Register gather](04-register-gather/README.md) | 2 | Gather each complete input row directly into the two gfx11 lanes that consume it. |
| [05 · Column waves](05-column-waves/README.md) | 2 | Split output columns across waves sharing one activation tile. |
| [06 · Clamped gather](06-clamped-gather/README.md) | 2 | Repeat a valid input row for WMMA padding and mask the stores. |
| [07 · Route ranks](07-route-ranks/README.md) | 2 | Count earlier matches with a wave ballot and distribute route batches by rank. |
| [08 · Workgroup scheduling](08-counted-decode/README.md) | 3 or 2 | Share live batches across experts. Use one GPU preparation pass at the Qwen4 decode shape or build small lists in LDS. |

## A route through the layer

In `trace_inputs()`, token 1 selects experts 1 and 0. Slot 1 has route ID 3 and coefficient 0.75. Expert 0 gets input 2. Its gate and up dots are 2 and 4. Rounding SiLU to BF16 gives 1.7578125, so SwiGLU gives 7.03125. Down multiplies by 1. Applying the routing coefficient and rounding to BF16 gives 5.28125. Slot 0 contributes zero.

All eight lessons apply the weight in the down epilogue. The preallocated FP32 `contributions` buffer contains BF16-rounded **weighted** results. Each route owns one `[token, slot, :]` row. The last step adds the valid slots in order in FP32 and rounds the result to BF16. Invalid expert IDs skip both the write and the read.

| Tensor | Shape | Layout |
| --- | --- | --- |
| Tokens | `(T, H)` | Contiguous BF16 |
| Expert matrices | `(E, 2I, H)` and `(E, H, I)` | Contiguous BF16 with the reduction dimension last |
| IDs and coefficients | `(T, TOP_K)` | Int32 and FP32 |
| Weighted contributions | `(T, TOP_K, H)` | Contiguous FP32 |
| Output | `(T, H)` | Contiguous BF16 |

Each wave of 32 lanes computes a 16×16 output tile, reducing in steps of 16. A single WMMA operation uses BF16 inputs and FP32 accumulators. The [matrix instruction lesson](../../13-matmul/05-matrix-instructions/README.md) covers the fragment layout. The [original grouped path](../01-grouped-wmma/README.md) distributes output columns across workgroups and uses wider aligned loads.

Lessons 03–08 keep all 16 intermediate rows in LDS alongside the staging buffers and local route list. They check the 64 KiB budget before launching. Lessons 01–04 use a single wave. From 05, the workgroup can contain several waves. Lessons 01–06 pack matches serially. Lesson 07 lets all lanes in the first wave rank matches in parallel. Lesson 08 shares a live task list across workers. All variants guard partial tiles.

## Measurements

**Keep a lesson only if it beats the preceding retained lesson on every case.** Start with [00 · Naive](../00-naive/README.md). Each column is a separate comparison. The original benchmark requires a lower median and wins in at least five of nine paired rounds. Ties fail. The same rule applies when a variant removes a launch.

Median microseconds per complete graph replay on AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1. Percentages show the reduction in elapsed time from the row above.

| Stage | 16 balanced | 16 skewed | 337 balanced | 337 skewed |
| --- | ---: | ---: | ---: | ---: |
| 00-naive | 394,586.36 | 105,894.08 | 428.67 | 309.63 |
| 01-expert-wmma | 7,565.67 (−98.1%) | 8,613.06 (−91.9%) | 66.63 (−84.5%) | 160.74 (−48.1%) |
| 02-register-weights | 7,059.06 (−6.7%) | 3,414.09 (−60.4%) | 37.63 (−43.5%) | 61.84 (−61.5%) |
| 03-fused-expert | 6,711.28 (−4.9%) | 2,712.01 (−20.6%) | 26.45 (−29.7%) | 44.69 (−27.7%) |
| 04-register-gather | 5,118.19 (−23.7%) | 2,098.39 (−22.6%) | 24.06 (−9.0%) | 39.54 (−11.5%) |
| 05-column-waves | 4,907.72 (−4.1%) | 2,029.56 (−3.3%) | 20.51 (−14.7%) | 26.56 (−32.8%) |
| 06-clamped-gather | 4,438.45 (−9.6%) | 1,671.90 (−17.6%) | 19.11 (−6.8%) | 24.11 (−9.3%) |
| 07-route-ranks | 4,272.41 (−3.7%) | 1,650.00 (−1.3%) | 15.70 (−17.9%) | 21.11 (−12.4%) |

Through lesson 07, all 28 comparisons passed in both the [first run](results/gfx1151.csv) and [confirmation](results/gfx1151-confirm.csv). The largest absolute error in the first run was 0.00390625. The earlier runs through lesson 04 remain available [here](gfx1151.csv) and [here](gfx1151-confirm.csv).

[08 · Workgroup scheduling](08-counted-decode/README.md) passed all eight cases in the [paired comparison](results/graphs-08.json), [confirmation](results/graphs-08-confirm.json) and [FlyDSL 0.5.5 run](results/graphs-08-flydsl055.json). On 200 more recorded calls at 64 tokens it beat 07 on every case with a 1.026× geometric mean speedup. The [recorded-route benchmark](../../../../experiments/bf16-expert-ownership/08-counted-decode/README.md) includes the IDs, coefficients, raw timings and counter measurements.

The [full run through 08](results/gfx1151-08.csv) also passed all 32 comparisons. These medians in microseconds come from the same nine rounds per case, separately from the earlier table.

| Stage | 16 balanced | 16 skewed | 337 balanced | 337 skewed |
| --- | ---: | ---: | ---: | ---: |
| 07-route-ranks | 4,298.36 | 1,605.79 | 15.64 | 20.79 |
| 08-counted-decode | 4,219.58 | 1,569.71 | 14.73 | 17.44 |
| Faster pairs for 08 | 9/9 | 8/9 | 9/9 | 9/9 |

The [Qwen4 graph comparison](results/README.md) adds a second set of route patterns, vLLM Triton and hardware counters. The [medium branch](../prefil/medium/README.md) compares a workgroup schedule selected from each tile’s row count with lesson 07. The [prefill track](../prefil/README.md) starts from lesson 07's timings on longer prompts.

- **16 tokens** use H=2048, I=512, E=256 and top-8. With balanced routing, each active expert gets one route. Lesson 08 builds one list across all 128 routes.
- **337 tokens** use H=128, I=64, E=16 and top-4. The 1,348 routes take 11 windows of 128 through lesson 07. Lesson 08 uses six windows of 256. More than one block can work on a busy expert.
- Balanced IDs cycle through all experts. Skewed IDs send the first `floor(4T/5)` tokens to the same first `TOP_K` experts. Each graph replays both assignments by changing IDs in place.

### Reproduce the comparison

```bash
pixi run python tools/bench_expert_ownership.py > /tmp/ownership.csv
```

The [harness](../../../../tools/bench_expert_ownership.py) checks each output against the Torch expert reference with absolute tolerance 0.008 and relative tolerance 0.018. It returns a failing status for a correctness or performance regression. Run on an idle GPU and check the exit status before publishing the CSV.

All variants receive identical input tensors. Allocation, graph capture and correctness checks occur before timing. Every replay includes route preparation, both projections, SwiGLU, weighting and reduction. The harness rotates and reverses the order across rounds. A synchronized host clock includes graph submission and completion. Each sample covers one replay on the larger matrices or 20 replays on the smaller matrices, divided by the replay count.

### Earlier tuning experiments

The [original six lessons](https://github.com/big-yellow-duck/flydsl-layout-notes/tree/e98f24f835a5c935211c8518324eeeb37527547d/lessons/01-gpu-programming/15-bf16-moe/expert-ownership) and [original measurements](before-tuning.csv) show why the order changed. The earlier per-expert scan regressed on 337 tokens. Windowing moved into the first WMMA lesson. Fusion follows direct weight loads so it improves every measured case.

The following alternatives were tested with the register gather and direct weight loads. The [separate tuning sweep](alternatives.csv) includes its own lesson 04 control. Use that control for comparisons within the sweep.

| Candidate | Reason for exclusion |
| --- | --- |
| Global worklist | With 337 tokens it improved skewed routing but took 31.84 µs versus 23.81 µs on balanced routing. |
| Persistent worklist | Limiting workers to 1, 2, 4 or 8 times the reported compute units lost to the control on balanced inputs. |
| Single launch | Assigning all slots of 16 tokens to one wave limited parallelism. Balanced 16-token time was 185.24 ms versus 5.05 ms for the control. |

The [DeepGEMM scheduler](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh) tracks dependencies across workgroups. Its multi-GPU communication schedule was outside this single-device experiment.

[MoE index](../README.md) · [Prefill](../prefil/README.md) · [Alternative dispatch strategies](../06-adaptive-dispatch/README.md) · [Integrated dispatch](../07-integrated-dispatch/README.md)
