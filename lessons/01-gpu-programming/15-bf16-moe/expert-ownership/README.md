# BF16 MoE · Expert ownership and fusion

Start with [00 · Naive](../00-naive/README.md). Then follow route 3 through the four lessons below. The inputs are the original BF16 tokens and weights plus preselected IDs and FP32 coefficients. Every launch count includes all work after routing, from the first scan or worklist initialization through the final store.

| Stage | Launches | What changes |
| --- | ---: | --- |
| [01 · Expert WMMA](01-expert-wmma/README.md) | 3 | Split route scans into 128-route windows. Each expert-window pair gets a wave. |
| [02 · Register weights](02-register-weights/README.md) | 3 | Gather eight aligned BF16 inputs per lane and load full weight tiles directly into WMMA registers. |
| [03 · Fused expert](03-fused-expert/README.md) | 2 | Reuse one complete activation tile in LDS across all down columns. |
| [04 · Register gather](04-register-gather/README.md) | 2 | Gather each complete input row directly into the two gfx11 lanes that consume it. |

## A route through the layer

In `trace_inputs()`, token 1 selects experts 1 and 0. Slot 1 has route ID 3 and coefficient 0.75. Expert 0 gets input 2. Its gate and up dots are 2 and 4. Rounding SiLU to BF16 gives 1.7578125, so SwiGLU gives 7.03125. Down multiplies by 1. Applying the routing coefficient and rounding to BF16 gives 5.28125. Slot 0 contributes zero.

All four lessons apply the weight in the down epilogue. The preallocated FP32 `contributions` buffer contains BF16-rounded **weighted** results. Each route owns one `[token, slot, :]` row. The last step adds the valid slots in order in FP32 and rounds the result to BF16. Invalid expert IDs skip both the write and the read.

| Tensor | Shape | Layout |
| --- | --- | --- |
| Tokens | `(T, H)` | Contiguous BF16 |
| Expert matrices | `(E, 2I, H)` and `(E, H, I)` | Contiguous BF16 with the reduction dimension last |
| IDs and coefficients | `(T, TOP_K)` | Int32 and FP32 |
| Weighted contributions | `(T, TOP_K, H)` | Contiguous FP32 |
| Output | `(T, H)` | Contiguous BF16 |

Each workgroup has one wave of 32 lanes. The wave computes a 16×16 output tile, reducing in steps of 16. A single WMMA operation uses BF16 inputs and FP32 accumulators. The [matrix instruction lesson](../../13-matmul/05-matrix-instructions/README.md) covers the fragment layout. The [original grouped path](../01-grouped-wmma/README.md) distributes output columns across workgroups and uses wider aligned loads.

Lessons 03 and 04 require all 16 intermediate rows to fit in the 64 KiB LDS budget along with staging and any local route lists. They reject oversized intermediates. Local scans pack matches serially in lane 0. All four lessons use one wave per workgroup and guard partial tiles. Lessons 02–04 check alignment before selecting 128-bit input copies.

## Measurements

**Keep a lesson only if it beats the preceding retained lesson on every case.** Start with [00 · Naive](../00-naive/README.md). Each column is a separate comparison. The benchmark requires a lower median and wins in at least five of nine paired rounds. Ties fail. The same rule applies when a variant removes a launch.

Median microseconds per complete graph replay on AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1. Percentages show the reduction in elapsed time from the row above.

| Stage | 16 balanced | 16 skewed | 337 balanced | 337 skewed |
| --- | ---: | ---: | ---: | ---: |
| 00-naive | 417,345.60 | 107,484.12 | 427.97 | 307.42 |
| 01-expert-wmma | 7,481.06 (−98.2%) | 8,716.89 (−91.9%) | 66.09 (−84.6%) | 160.46 (−47.8%) |
| 02-register-weights | 7,025.31 (−6.1%) | 3,444.68 (−60.5%) | 37.56 (−43.2%) | 62.06 (−61.3%) |
| 03-fused-expert | 6,599.89 (−6.1%) | 2,770.73 (−19.6%) | 26.54 (−29.4%) | 44.70 (−28.0%) |
| 04-register-gather | 5,118.77 (−22.4%) | 2,090.89 (−24.5%) | 24.17 (−8.9%) | 39.66 (−11.3%) |

Both runs passed all 16 comparisons. The largest absolute error in the first run was 0.00390625. The full-precision samples are in the [first run](gfx1151.csv) and [confirmation run](gfx1151-confirm.csv).

- **16 tokens** use H=2048, I=512, E=256 and top-8. With balanced routing, each active expert gets one route. The first wave per expert covers the entire list of 128 routes.
- **337 tokens** use H=128, I=64, E=16 and top-4. The 1,348 routes need 11 windows. More than one block can work on a busy expert.
- Balanced IDs cycle through all experts. Skewed IDs send the first `floor(4T/5)` tokens to the same first `TOP_K` experts. Each graph replays both assignments by changing IDs in place.

### Reproduce the comparison

```bash
pixi run python tools/bench_expert_ownership.py > /tmp/ownership.csv
```

The [harness](../../../../tools/bench_expert_ownership.py) checks each output against the Torch expert reference with absolute tolerance 0.008 and relative tolerance 0.018. It returns a failing status for a correctness or performance regression. Run on an idle GPU and check the exit status before publishing the CSV.

All variants receive identical input tensors. Allocation, graph capture and correctness checks occur before timing. Every replay includes route preparation, both projections, SwiGLU, weighting and reduction. The harness rotates and reverses the order across rounds. A synchronized host clock includes graph submission and completion. Each sample covers one replay on the larger matrices or 20 replays on the smaller matrices, divided by the replay count.

### Why the progression stops here

The [original six lessons](https://github.com/big-yellow-duck/flydsl-layout-notes/tree/e98f24f835a5c935211c8518324eeeb37527547d/lessons/01-gpu-programming/15-bf16-moe/expert-ownership) and [original measurements](before-tuning.csv) show why the order changed. The earlier per-expert scan regressed on 337 tokens. Windowing moved into the first WMMA lesson. Fusion follows direct weight loads so it improves every measured case.

The following alternatives were tested with the register gather and direct weight loads. The [separate tuning sweep](alternatives.csv) includes its own lesson 04 control. Use that control for comparisons within the sweep.

| Candidate | Reason for exclusion |
| --- | --- |
| Global worklist | With 337 tokens it improved skewed routing but took 31.84 µs versus 23.81 µs on balanced routing. |
| Persistent worklist | Limiting workers to 1, 2, 4 or 8 times the reported compute units lost to the control on balanced inputs. |
| Single launch | Assigning all slots of 16 tokens to one wave limited parallelism. Balanced 16-token time was 185.24 ms versus 5.05 ms for the control. |

The [DeepGEMM scheduler](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh) tracks dependencies across workgroups. Its multi-GPU communication schedule was outside this single-device experiment.

[MoE index](../README.md) · [Alternative dispatch strategies](../06-adaptive-dispatch/README.md)
