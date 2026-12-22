# BF16 MoE · Expert ownership and fusion

Start with [00 · Naive](../00-naive/README.md). Then follow route 3 through the six lessons below. The inputs are the original BF16 tokens and weights plus preselected IDs and FP32 coefficients. Every launch count includes all work after routing, from the first scan or worklist initialization through the final store.

| Lesson | Launches | Change in ownership |
| --- | ---: | --- |
| [01 · Expert WMMA](01-expert-wmma/README.md) | 3 | Gather up to 16 matching routes at a time. Keep a global activation between projections. |
| [02 · Fused expert](02-fused-expert/README.md) | 2 | Keep the activation in LDS until down finishes. |
| [03 · Expert tiling](03-expert-tiling/README.md) | 2 | Split busy experts across 128-route windows. |
| [04 · Prefill](04-prefill/README.md) | 6 | Build a global worklist and assign a block to each live descriptor. |
| [05 · Persistent workers](05-persistent/README.md) | 6 | Reuse a bounded grid across the worklist. |
| [06 · Single-launch Mega MoE](06-mega-moe/README.md) | 1 | Give one worker every slot of its token tile and reduce inside the block. |

## A route through the layer

In `trace_inputs()`, token 1 selects experts 1 and 0. Slot 1 has route ID 3 and coefficient 0.75. Expert 0 gets input 2. Its gate and up dots are 2 and 4. Rounding SiLU to BF16 gives 1.7578125, so SwiGLU gives 7.03125. Down multiplies by 1. Applying the routing coefficient and rounding to BF16 gives 5.28125. Slot 0 contributes zero.

Unlike the scalar baseline, all six lessons apply the weight in the down epilogue. The preallocated FP32 `contributions` buffer contains BF16-rounded **weighted** results. Each route owns one `[token, slot, :]` row. The last step adds the valid slots in order in FP32 and rounds the result to BF16. Invalid expert IDs skip both the write and the read.

| Tensor | Shape | Layout |
| --- | --- | --- |
| Tokens | `(T, H)` | Contiguous BF16 |
| Expert matrices | `(E, 2I, H)` and `(E, H, I)` | Contiguous BF16 with the reduction dimension last |
| IDs and coefficients | `(T, TOP_K)` | Int32 and FP32 |
| Weighted contributions | `(T, TOP_K, H)` | Contiguous FP32 |
| Output | `(T, H)` | Contiguous BF16 |

Each workgroup has one wave of 32 lanes. The wave computes a 16×16 output tile, reducing in steps of 16. A single WMMA operation uses BF16 inputs and FP32 accumulators. The [matrix instruction lesson](../../13-matmul/05-matrix-instructions/README.md) covers the fragment layout. The [original grouped path](../01-grouped-wmma/README.md) distributes output columns across workgroups and uses wider aligned loads.

The fused lessons require all 16 intermediate rows to fit in the 64 KiB LDS budget along with staging and any local route lists. They reject oversized intermediates. Local scans pack matches serially in lane 0. The one-wave blocks, scalar staging and fixed 16-row tiles make the costs visible and limit throughput.

## Measurements

AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1. Times are median **microseconds per complete graph replay**, measured with a synchronized host clock over five replays after warmup and a correctness replay. Each column uses identical synthetic tensors and routes across lessons. Inputs, output and scratch are preallocated. The graph includes all route scans, compaction, projections and reduction. The timer includes submission and synchronization. Treat small differences as inconclusive.

| Stage | 16 balanced | 16 skewed | 337 balanced | 337 skewed |
| --- | ---: | ---: | ---: | ---: |
| 00-naive | 395,282.8 | 104,410.2 | 414.0 | 324.1 |
| 01-expert-wmma | 7,288.2 | 8,829.3 | 600.5 | 1,400.2 |
| 02-fused-expert | 9,811.5 | 6,895.4 | 479.1 | 1,086.0 |
| 03-expert-tiling | 9,954.8 | 7,009.1 | 65.0 | 131.3 |
| 04-prefill | 7,078.7 | 7,084.9 | 92.7 | 92.5 |
| 05-persistent | 27,743.6 | 10,939.9 | 333.4 | 341.4 |
| 06-mega-moe | 474,893.0 | 167,389.4 | 1,140.2 | 887.4 |

- **16 tokens** use H=2048, I=512, E=256 and top-8. Balanced routing gives 128 experts one route each. All 16 tokens fit in one tile, so lesson 06 runs only one wave. Lesson 04 was about 56× faster than the scalar baseline on this balanced case. Lesson 06 took longer than the baseline.
- **337 tokens** use H=128, I=64, E=16 and top-4. Lesson 03 was fastest for balanced routes. Lesson 04 won with skew, where the worklist distributes a hot expert across more blocks.
- Balanced IDs cycle through experts. Skewed IDs send the first `floor(4T/5)` tokens to the same first `TOP_K` experts. These two workloads change both batch size and matrix dimensions, so compare variants within a column.

[Raw measurements](gfx1151.csv) · [Benchmark harness](../../../../tools/bench_expert_ownership.py)

```bash
pixi run python tools/bench_expert_ownership.py
```

The benchmark checks every replayed variant against the same Torch expert computation with absolute tolerance 0.008 and relative tolerance 0.018. The largest absolute error in this run was 0.00390625.

## Sources and related paths

- [DeepGEMM BF16 inference kernel](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh) and [dependency scheduler](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh) motivate the final comparison. The single-device exercise does not implement their multi-GPU communication schedule.
- [Adaptive dispatch](../06-adaptive-dispatch/README.md) compares alternative strategies for sparse and dense workloads.
- [MoE lesson index](../README.md)
