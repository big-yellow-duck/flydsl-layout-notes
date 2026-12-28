# gfx1151 FP8 W8A16 interim results

Paused 2026-12-28 at 04:14 UTC on Radeon 8060S. The second tuning pass is incomplete.

## First selector vs adaptive repack

[Paired timings and configurations](paired.csv) cover 27 projection entries at 20 token counts each, with 480 unique M,N,K triples. The table gives each model–projection–M case equal weight. Percentages and speedups are geometric means. The last column counts cases at or above 85% before and after.

| Checkpoint | Cases | Baseline | First selector | Speedup | ≥85% |
|---|---:|---:|---:|---:|---:|
| nvidia/Qwen3.8-27B-NVFP4-QAD | 60 | 88.9% | 94.0% | 1.058× | 48 → 57 |
| hoborific/Qwen3.8-27B-W8A16-FP8 | 80 | 91.1% | 95.6% | 1.050× | 66 → 78 |
| RedHatAI/Qwen3.5-9B-FP8-dynamic | 80 | 84.2% | 89.7% | 1.065× | 44 → 63 |
| ibm-granite/granite-4.1-30b-fp8 | 80 | 80.0% | 87.7% | 1.096× | 37 → 59 |
| RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic | 120 | 77.3% | 85.9% | 1.112× | 54 → 83 |
| RedHatAI/gemma-4-31B-it-FP8-dynamic | 120 | 84.8% | 92.5% | 1.091× | 79 → 106 |
| All | 540 | 83.6% | 90.5% | 1.082× | 328 → 446 |

Each timing is the median of seven interleaved rounds in one run, with rotating packed weights, synthetic BF16 activations, HIP graphs and sampled correctness checks. Setup, packing and compilation are excluded. The common M values are 1, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192. The seven extra Qwen M=33 observations are excluded from this grid. Low and high columns in this single run coincide and do not measure uncertainty.

The measured roof uses 245.00 GB/s and 42.8524 BF16 TFLOP/s from [device calibration](../calibration.json). Ideal time is the larger of data movement time and compute time. Effective efficiency can exceed 100% of a measured reference. Using the theoretical 256 GB/s and 59.392 TFLOP/s instead gives 69.4% → 75.1% and 108 → 180 cases at or above 85%.

## Exploratory candidates

[Fastest candidate per observed point](exploratory.csv) covers 228 points from 4,115 candidate timings in the paused sweep. Each candidate uses nine rounds. Only 139 of the 540 common points have been visited. The other 89 points are extra token counts. Per-point winners may choose incompatible packed layouts across M and have selection bias. The next selector has yet to be fixed and retested.

## Compiled vLLM pilot

On nvidia/Qwen3.8-27B-NVFP4-QAD the earlier integration gave 42.48 tokens/s for Torch BF16 expansion (seven runs) and 49.47 tokens/s for FlyDSL (two runs). Each run generated 128 tokens across four concurrent prompts including prefill and full-graph decode. The four output token sequences matched. Only 52 FP8 projections changed. The NVFP4 layers stayed on their existing path. This small pilot used separate processes and predates the second tuning pass.
