# gfx1151 NVFP4 v_dot and WMMA crossover

The paired HIP graph sweep used AMD Radeon 8060S Graphics and the same 244.71 GB/s and 33.90 BF16 TFLOP/s roof as the earlier sweep.
The catalog ran 13 paired rounds with at least 64 MiB of rotating prepared weights.
The six Qwen3.8 projections used pinned QUASAR-NVFP4 checkpoint weights. The other projections used seeded NVFP4 data. Preparation and compilation ran before capture.

| Sweep | Points | Changed schedules | Geometric mean latency reduction on changes | Points at ≥85% of roof |
| --- | ---: | ---: | ---: | ---: |
| Model shape catalog | 95 | 1 | 6.0% | 75 → 76 |
| Crossover and boundary validation | 428 | 286 | 29.2% | 0 → 1 |
| Additional wider crossover validation | 120 | 51 | 13.7% | 1 → 1 |
| Narrow prefill validation | 258 | 156 | 24.7% | 0 → 0 |
| FP16 validation | 10 | 0 | — | 1 → 1 |
| Repeated timing checks | 15 | 9 | 6.4% | 1 → 1 |
| Wider boundary timing repeats | 9 | 7 | 8.5% | 0 → 0 |
| Final gated catalog replay | 95 | 2 | 2.4% | 76 → 76 |

The final source reproduced the recorded launch schedule at all 378 reused benchmark points.

The single catalog threshold crossing was Qwen3 30B-A3B QKV at M=8192, where the launch schedule was identical and the measured ratio was close to 85%.

16 of 16 changed schedules ran faster in the 24 repeated timing checks. The largest measured increase among all repeated points was 0.76%.

## BF16 crossover

The narrow WMMA schedule reduces K slices within each output workgroup.
Widths from 36 to 48 times the reported CU count switch to this schedule at M=3 when the final 512-value dot stage has a K remainder of 256.
In the same width band with K divisible by 512, the switch is at M=6. For widths above 48 and up to 60 times the CU count, the switch is at M=6 with a K remainder and M=7 with K divisible by 512.
These gates cover BF16-aligned projections with 16-column tiles and K from 6144 to 7936.

| N × K | M | Selected | Best tested v_dot (µs) | Best tested WMMA (µs) |
| --- | ---: | --- | ---: | ---: |
| 944 × 7424 | 2 | v_dot | 21.21 | 20.67 |
| 944 × 7424 | 3 | WMMA | 21.96 | 20.78 |
| 784 × 7168 | 5 | v_dot | 19.98 | 19.86 |
| 784 × 7168 | 6 | WMMA | 21.49 | 20.09 |
| 1040 × 6912 | 4 | v_dot | 21.64 | 21.46 |
| 1040 × 6912 | 5 | v_dot | 23.05 | 21.96 |
| 1040 × 6912 | 6 | WMMA | 23.08 | 21.62 |
| 1104 × 7680 | 6 | v_dot | 25.40 | 28.07 |
| 1104 × 7680 | 7 | WMMA | 27.23 | 28.03 |
| 592 × 6912 | 4 | v_dot | 16.28 | 16.06 |
| 592 × 6912 | 5 | WMMA | 17.22 | 16.24 |
| 96 × 5120 | 20 | v_dot | 6.69 | 7.03 |
| 96 × 5120 | 21 | WMMA | 7.88 | 6.94 |

Each latency is the median of the corresponding candidate’s HIP graph samples. The two kernel families replayed the same inputs and prepared weights.
For M=4, v_dot uses eight waves when 960 < N ≤ 1280, N is divisible by 16, and K is a multiple of 256 from 6144 to 8192.

For K=7936 and widths divisible by 64, the larger prefill tiles use two K slices at widths 768 and 832 from M=65 through M=96. The four-slice range in this alignment band ends at M=64.

## Catalog roofline

Each percentage divides the roofline time by the median graph latency.

| Projection | N × K | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 76.3% | 64.3% | 85.6% | 87.7% | 94.9% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 89.2% | 75.1% | 84.1% | 82.6% | 92.0% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 93.8% | 83.6% | 90.8% | 92.6% | 91.5% |
| Mistral NeMo MLP down | 5120 × 14336 | 91.5% | 83.4% | 95.1% | 90.3% | 95.1% |
| Llama 3.1 8B QKV | 6144 × 4096 | 92.4% | 89.0% | 89.9% | 87.6% | 90.3% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 96.4% | 88.4% | 91.1% | 91.5% | 92.3% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 91.0% | 78.7% | 80.8% | 91.2% | 86.6% |
| Qwen3 14B QKV | 7168 × 5120 | 90.6% | 79.3% | 92.5% | 92.6% | 96.9% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 86.2% | 86.1% | 84.2% | 85.9% | 85.0% |
| Gemma 3 12B text QKV | 8192 × 3840 | 87.4% | 86.8% | 90.3% | 93.4% | 90.3% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 93.5% | 85.5% | 96.3% | 84.5% | 92.2% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 97.3% | 93.5% | 98.1% | 97.3% | 100.1% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 94.6% | 88.1% | 88.2% | 87.5% | 87.0% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 92.7% | 88.9% | 95.7% | 90.8% | 96.9% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 96.7% | 92.5% | 99.6% | 89.7% | 93.2% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 94.6% | 80.6% | 89.8% | 92.1% | 92.7% |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 39.6% | 62.2% | 82.6% | 76.2% | 78.3% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 89.8% | 89.8% | 95.5% | 92.4% | 95.0% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 95.0% | 83.3% | 91.0% | 93.5% | 89.2% |

19 catalog points remain below 85%. The lowest is Qwen3.8-27B Linear attention BA at M=1 and 3.91 µs (39.6% of the calibrated roof). Reaching 85% there would require 1.82 µs.
The earlier single-store and compact streaming-read graph controls took 1.71 µs and 3.35 µs, respectively. [Launch controls](gfx1151-vllm-selector-tuning.md)

## Changed catalog schedules

| Projection | M | Before (µs) | After (µs) | Paired latency change | Roof before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 128 | 51.60 | 48.49 | -6.0% | 60.4% → 64.3% |

## Additional screens

The larger M=128 WMMA tiles and the two-stage register prefetch for M=1 both stayed within 0.2% of the live selector at their best. The archive includes the cold graph repeats for these variants.

## Final selector pass (deep-K mid-prefill and Llama MLP down)

The authoritative catalog was replayed again with both new gates (`final-listed-gated.json`, seed 719332).
At fixed calibration it crossed 76/95 points at or above 85% of roof; a later replay of the same
committed selector crossed 80/95, illustrating the run-to-run drift noted below. Absolute catalog
times on this device drift by up to 20% between separate runs, so the gate decisions use paired
full-graph A/B screens where the baseline and trial run interleaved on the same 64 MiB rotating weights.

| Shape (M × N × K) | Projection | Selector change | Paired ratio | Roof before → after |
| --- | --- | --- | ---: | ---: |
| 512 × 4096 × 14336 | Llama 3.1 8B MLP down | 128×64 tile, four row waves, short staged K | 0.9017 | 80.2% → 97.3% |
| 2048 × 5120 × 32768 | Mistral Small 3.2 24B text MLP down | 128×128 tile, K unroll 4, palette in LDS, paired K16 loads | 0.9581 | 91.0% → 94.7% |
| 2048 × 6144 × 30720 | nearby deep-K | same gate | 0.9322 | 89.5% → 96.0% |
| 2048 × 4608 × 28672 | nearby deep-K | same gate | 0.9409 | 89.2% → 94.6% |
| 2560 × 5120 × 32768 | nearby deep-K | same gate | 0.9398 | 90.4% → 95.9% |
| 3072 × 6144 × 32768 | nearby deep-K | same gate | 0.9189 | 87.9% → 96.0% |

The Llama gate is limited to M=512, N=4096, K=14336 with BF16 alignment; its four neighbours at
M=448/480/544/576 stayed at 1.000 ± 0.002 in the same paired run. The deep-K gate is limited to
BF16-aligned 2048 ≤ M ≤ 3072, 224×CU ≤ N ≤ 320×CU, K ≥ 28672 with N and K 64/256 aligned.
All 18 tested shapes in that M range ran faster (ratios 0.909–0.980); M=4096 and M=8192 at N=5120
ran 2.8–6.0% slower with the same trial and were deliberately left on the old schedule.

Rejected in this pass: the Triton M=1 GEMV (best 1.10–1.21× the live v_dot), the paired two-value
FP4 lookup (1.074–2.243×, bit-exact but slower), the M=128 K-unroll/palette variants (8/33 wins,
mostly 4–260% slower), the wide-tile trials on M=512/Llama MLP-down (1.08–1.21×), and the
8192×4096×14336 unroll variant (0.994× on repeat after an initial 0.975× reading).

The final paired catalog leaves 19 points below 85% of roof. The largest gaps are launch-bound
M=1/M=128 narrow projections rather than a tuning opportunity; the M=1 BA shape needs 1.82 µs
to reach 85% and measured 3.82 µs, while single-store launch controls measured 1.71 µs.

All 19 remaining sub-85% points were screened with 282 paired A/B candidate runs (three shards,
identical-config controls). Large apparent wins (0.55–0.80×) came from too-short timing repeats and
vanished once small shapes used three repeats: controls returned to 1.00 ± 0.01 and every top
candidate became neutral or slower. The two apparently repeatable candidates — split-K4 plus LDS
palette at 8192×28672×4096 and 8192×5120×14336 — were rechecked with deterministic alternating
pairs over 31 rounds on two seeds (`strict1.json`, `strict2.json`). Their ratios collapsed to
1.000/0.996 and 1.000/0.989 with controls at 1.000/0.997, so neither was promoted. No selector
change followed this screen; the 21 targeted tests and ruff checks still pass.

[Timing samples and launch configurations](gfx1151-vllm-prefill-crossover.json.gz) · [Previous prefill results](gfx1151-vllm-prefill-tiling.md) · [Roofline calibration and model inputs](gfx1151-vllm-model-shapes.md)
