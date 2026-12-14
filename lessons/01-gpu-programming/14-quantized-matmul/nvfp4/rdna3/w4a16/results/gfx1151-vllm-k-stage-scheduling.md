# gfx1151 NVFP4 crossover and K-stage schedules

[Follow-up prefill and roofline measurements](gfx1151-vllm-prefill-tiling.md)

The paired graph sweep compares the current vLLM selector with the
previous dot and WMMA prefill selector. Both runs use the same packed
weights and BF16 activations. Every shape uses at least 64 MiB of
rotating prepared weights. Preparation and compilation run before capture.

The catalog ran 13 paired rounds on AMD Radeon 8060S Graphics (`gfx1151`) with FlyDSL 0.5.5 and PyTorch 2.13.0+rocm10.1.0.
The six Qwen3.8 shapes use pinned QUASAR-NVFP4 checkpoint weights. The other
shapes use seeded NVFP4 fixtures.

The roof is 244.71 GB/s and 33.90 BF16 TFLOP/s.
The roofline percentage divides the modeled time by the measured
median graph latency. The latency changes below use paired graph
samples.

| Sweep | Points | Schedule changes | Geometric mean latency reduction on changes | Points at ≥85% of roof |
| --- | ---: | ---: | ---: | ---: |
| Model shape catalog | 95 | 8 | 3.5% | 73 → 74 |
| Held-out decode shapes | 245 | 1 | 16.1% | 78 → 77 |

## Model shape roofline

| Projection | N × K | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 75.9% | 61.1% | 85.9% | 77.3% | 82.3% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 89.2% | 75.5% | 84.1% | 74.3% | 80.6% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 94.1% | 85.2% | 90.8% | 91.0% | 95.5% |
| Mistral NeMo MLP down | 5120 × 14336 | 92.7% | 86.3% | 96.7% | 88.1% | 87.8% |
| Llama 3.1 8B QKV | 6144 × 4096 | 92.9% | 85.5% | 87.9% | 83.6% | 87.6% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 96.5% | 79.2% | 87.9% | 87.4% | 94.6% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 91.6% | 75.7% | 84.8% | 90.7% | 90.3% |
| Qwen3 14B QKV | 7168 × 5120 | 90.7% | 86.0% | 87.5% | 86.2% | 91.7% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 85.8% | 91.0% | 89.7% | 88.5% | 86.2% |
| Gemma 3 12B text QKV | 8192 × 3840 | 87.4% | 89.8% | 91.9% | 96.2% | 94.9% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 93.1% | 85.8% | 95.2% | 87.7% | 84.1% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 97.4% | 96.6% | 101.4% | 100.1% | 94.1% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 94.6% | 81.8% | 88.9% | 88.0% | 86.2% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 92.3% | 86.0% | 91.6% | 91.8% | 91.5% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 96.8% | 81.5% | 88.9% | 90.1% | 90.4% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 95.2% | 85.0% | 92.2% | 92.1% | 96.6% |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 39.5% | 62.6% | 78.1% | 77.2% | 66.7% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 90.9% | 90.9% | 98.6% | 92.5% | 99.6% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 94.9% | 86.2% | 93.0% | 94.2% | 95.6% |

21 of the 95 catalog points remain below 85%. Qwen3.8-27B Linear attention BA at M=1 gives the largest remaining gap at 3.92 µs (39.5% of roof). Its modeled 85% budget is 1.82 µs, close to the earlier 1.71 µs single-store graph control.

1 catalog point crossed 85% between measurements with the same launch schedule.

1 held-out decode point crossed 85% between measurements with the same launch schedule.

## Changed catalog schedules

| Projection | M | Before (µs) | After (µs) | Paired latency change | Roof before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-1.7B MLP down | 2048 | 2767.31 | 2730.37 | -1.4% | 73.3% → 74.3% |
| Llama 3.1 8B QKV | 8192 | 14627.38 | 13881.67 | -5.1% | 83.2% → 87.6% |
| Llama 3.1 8B MLP down | 512 | 2112.06 | 2091.83 | -0.9% | 84.0% → 84.8% |
| Llama 3.1 8B MLP down | 2048 | 7925.47 | 7821.32 | -1.6% | 89.5% → 90.7% |
| Qwen3 30B-A3B QKV | 2048 | 1476.76 | 1431.41 | -3.0% | 85.8% → 88.5% |
| Llama 3.3 70B MLP down | 512 | 8621.31 | 7977.42 | -6.7% | 82.3% → 88.9% |
| Qwen3.8-27B Linear attention BA | 512 | 30.01 | 29.89 | -0.8% | 77.8% → 78.1% |
| Qwen3.8-27B Attention output | 8192 | 16867.56 | 15260.43 | -8.0% | 90.1% → 99.6% |

The largest paired slowdown in the repeated points was 0.58%.

## BF16 v_dot to WMMA crossover

Both kernels use the same weight panels on each row of the table. Each
latency pair is the best tested v_dot and WMMA schedule at that same M.
Timings in this table are in microseconds. The selector also requires
BF16 activation alignment and tile-compatible N and K.

On the narrow projections, reducing K slices within one workgroup makes
WMMA competitive at fewer rows. Some wider projections in this band
select v_dot at M=12, where all three four-row tiles are full.

| Projection | N × K | Last selected dot M | Dot / WMMA | First selected WMMA M | Dot / WMMA |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 4 | 15.95 / 16.64 | 5 | 16.65 / 16.79 |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 7 | 54.53 / 55.08 | 8 | 73.11 / 54.49 |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 7 | 143.74 / 150.22 | 8 | 184.81 / 152.87 |
| Mistral NeMo MLP down | 5120 × 14336 | 6 | 197.38 / 204.32 | 7 | 229.81 / 205.18 |
| Llama 3.1 8B QKV | 6144 × 4096 | 3 | 71.34 / 75.96 | 4 | 76.89 / 76.29 |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 7 | 308.73 / 327.36 | 8 | 373.22 / 326.91 |
| Llama 3.1 8B MLP down | 4096 × 14336 | 3 | 156.71 / 163.53 | 4 | 164.70 / 164.87 |
| Qwen3 14B QKV | 7168 × 5120 | 6 | 104.55 / 108.96 | 7 | 114.02 / 107.81 |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 6 | 35.45 / 35.99 | 7 | 37.80 / 36.31 |
| Gemma 3 12B text QKV | 8192 × 3840 | 2 | 84.76 / 86.13 | 3 | 88.02 / 87.08 |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 6 | 452.34 / 473.39 | 7 | 480.38 / 478.66 |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 6 | 653.65 / 688.12 | 7 | 678.52 / 690.19 |
| Llama 3.3 70B MLP down | 8192 × 28672 | 2 | 594.55 / 611.41 | 3 | 600.72 / 612.23 |
| Qwen3.8-27B MLP down | 5120 × 17408 | 6 | 235.96 / 252.18 | 7 | 280.06 / 250.75 |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 6 | 449.67 / 475.68 | 7 | 480.75 / 478.18 |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 6 | 222.21 / 236.93 | 7 | 231.25 / 237.38 |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 20 | 6.72 / 7.24 | 21 | 7.59 / 7.13 |
| Qwen3.8-27B Attention output | 5120 × 6144 | 6 | 89.77 / 95.30 | 7 | 109.12 / 94.98 |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 7 | 206.47 / 214.90 | 8 | 246.06 / 213.61 |
| Held-out projection | 48 × 5120 | 32 | 5.95 / 6.73 | 33 | 6.47 / 6.67 |
| Held-out projection | 64 × 4608 | 28 | 6.18 / 6.36 | 29 | 7.07 / 6.42 |
| Held-out projection | 80 × 5632 | 24 | 7.30 / 7.21 | 25 | 7.77 / 7.57 |

The catalog crossover sweep tested 78 points across 19 projection shapes. On 78 of the 78 points using dot or WMMA, the other family reduced paired latency by at most 3%.

The held-out crossover sweep tested 106 points across 25 projection shapes. On 102 of the 106 points using dot or WMMA, the other family reduced paired latency by at most 3%.

For the held-out 944 × 7424 projection at M=7, the best tested v_dot schedule reduced latency by 9.2% relative to the selected WMMA schedule.

## Schedule screening

The screening sweeps measured the candidate schedules before tightening
the shape guards. The raw samples include the guard rechecks.

| Sweep | Points | Schedule changes | Geometric mean latency reduction on changes | Points at ≥85% of roof |
| --- | ---: | ---: | ---: | ---: |
| Deep K with paired loads and four K stages | 162 | 162 | 6.0% | 58 → 143 |
| Long prefill with 512-column tiles and paired loads | 40 | 40 | 5.8% | 30 → 40 |
| Medium prefill with paired loads | 54 | 54 | 3.1% | 2 → 6 |
| Deep K with four K stages | 45 | 45 | 3.3% | 40 → 41 |
| Narrow prefill with 32-row tiles | 30 | 20 | 2.1% | 3 → 4 |
| Short K with paired loads | 18 | 18 | 2.0% | 1 → 6 |
| Tile and alignment boundaries | 32 | 0 | — | 8 → 7 |
| Held-out prefill shapes with the final guards | 74 | 62 | 2.9% | 28 → 36 |

[Raw timing samples and launch configurations](gfx1151-vllm-k-stage-scheduling.json.gz) · [Previous crossover and prefill sweep](gfx1151-vllm-prefill-followup.md) · [Roof calibration and model inputs](gfx1151-vllm-model-shapes.md)
