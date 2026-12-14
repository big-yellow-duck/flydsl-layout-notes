# gfx1151 NVFP4 crossover and narrow prefill follow-up

[Latest vLLM crossover and roofline measurements](gfx1151-vllm-k-stage-scheduling.md)

The BF16 dot route uses hardware buffer bounds on short tails when
the grid has at least five four-row M tiles. The selector can use dot
for up to 20 rows on narrow projections. On this 20-CU device, that band covers
N=64, 80, 96 and 112 with K from 4096 to 5632 in steps of 512.
For narrow prefill, the WMMA selector can reduce K slices inside a
workgroup or stage the decode table in LDS.

These are paired W4A16 HIP graph measurements against the previous
dot/WMMA selector. Weight preparation and compilation run before
capture. Each pair rotates at least 64 MiB of distinct prepared weights.
The Qwen3.8 rows use the pinned QUASAR-NVFP4 checkpoint. The remaining
rows use seeded NVFP4 inputs. The catalog and neighboring sweeps use
13 paired timing rounds.

| Sweep | Points | Schedule changes | Latency reduction on changed schedules¹ | Points at ≥85% of roof |
| --- | ---: | ---: | ---: | ---: |
| Final model shape catalog | 95 | 5 | 12.2% | 70 → 69 |
| First model shape catalog pass | 95 | 5 | 12.4% | 72 → 74 |
| Nearby crossover shapes | 234 | 64 | 20.5% | 0 → 0 |
| Nearby prefill shapes | 170 | 103 | 27.2% | 0 → 8 |
| Neighboring palette and tile shapes | 288 | 201 | 15.2% | 3 → 32 |

¹ Percentage reduction computed from the geometric mean of the paired median latency ratios.

## Qwen3.8 BA crossover

Dot and WMMA use the same prepared 96 × 5120 weight panels. These
paired measurements force each route at the same M. Dot is still
slightly faster at M=24. At M=25 the extra four-row tile costs more
than it saves. The selector switches at M=21 because the margin near
M=24 varies with N and K.

| M | BF16 pair dot (µs) | WMMA (µs) | Selected route |
| ---: | ---: | ---: | --- |
| 17 | 6.78 | 8.31 | v_dot |
| 20 | 7.16 | 8.56 | v_dot |
| 21 | 7.95 | 8.38 | WMMA |
| 24 | 8.09 | 8.49 | WMMA |
| 25 | 9.82 | 8.46 | WMMA |
| 28 | 9.79 | 8.62 | WMMA |

The wider decode check found a slowdown at seven rows when
descriptor bounds were also used on shorter grids. After limiting
that path to the fifth tile, the rechecked seven-row cases stayed
within 0.18% of their previous latency.

## Model shape roofline

Each entry is the roofline time divided by the median measured time.
The roof uses the same 244.71 GB/s and 33.90 BF16 TFLOP/s as the
previous sweep. It counts prepared weights, K16 scales, BF16 inputs
and BF16 outputs once.

| Projection | N × K | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 77.2% | 57.7% | 84.3% | 76.6% | 76.9% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 89.7% | 76.7% | 83.6% | 72.5% | 87.8% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 93.9% | 87.9% | 92.1% | 92.8% | 94.6% |
| Mistral NeMo MLP down | 5120 × 14336 | 93.3% | 85.1% | 97.3% | 91.6% | 95.4% |
| Llama 3.1 8B QKV | 6144 × 4096 | 92.9% | 88.5% | 89.1% | 85.7% | 84.7% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 97.0% | 78.1% | 89.3% | 88.4% | 87.9% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 91.7% | 72.5% | 82.8% | 89.9% | 92.4% |
| Qwen3 14B QKV | 7168 × 5120 | 90.5% | 86.3% | 92.4% | 93.4% | 98.3% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 85.8% | 87.6% | 83.9% | 84.1% | 86.3% |
| Gemma 3 12B text QKV | 8192 × 3840 | 87.4% | 89.2% | 92.2% | 93.6% | 97.5% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 93.7% | 84.6% | 93.5% | 88.3% | 84.7% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 97.3% | 93.3% | 97.2% | 92.9% | 95.8% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 95.0% | 88.9% | 83.4% | 86.9% | 84.0% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 92.7% | 90.1% | 95.3% | 96.5% | 97.7% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 97.2% | 92.8% | 94.2% | 97.1% | 94.7% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 95.1% | 75.9% | 87.9% | 88.9% | 89.9% |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 39.9% | 64.5% | 77.9% | 74.8% | 64.3% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 90.7% | 87.7% | 92.3% | 89.9% | 85.0% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 94.5% | 77.3% | 86.4% | 88.6% | 89.3% |

## Catalog schedule changes

| Projection | M | Before (µs) | After (µs) | Roof before → after |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 512 | 170.80 | 147.93 | 73.0% → 84.3% |
| SmolLM2-1.7B MLP down | 128 | 180.98 | 165.29 | 70.0% → 76.7% |
| Qwen3 30B-A3B QKV | 128 | 96.59 | 90.37 | 82.0% → 87.6% |
| Qwen3.8-27B Linear attention BA | 128 | 13.52 | 10.80 | 51.5% → 64.5% |
| Qwen3.8-27B Linear attention BA | 512 | 35.23 | 29.96 | 66.2% → 77.9% |

Changed schedules that crossed 85% in the catalog include Qwen3 30B-A3B QKV.

Another 2 points crossed the 85% threshold between measurements
with the same schedules. Their paired latency changes stayed within 0.42%.

The focused prefill sweep put the DeepSeek KV-A schedule at 85.3%
of roof for M=512. The table uses the timings from the full catalog
sweep for every projection.

The launch-bound BA projection at M=1 still misses the 85% target.
The model gives it a 1.82 µs latency budget. A single-store graph
control took 1.71 µs and a compact BA-sized streaming read and
reduction took 3.35 µs in the earlier calibration.

The 10 largest positive timing deviations from the catalog,
prefill and held-out decode sweeps were rechecked over 23 paired rounds. The
largest latency increase in the repeat was 0.59%.

The emitted WMMA assembly matched byte for byte on the Mistral
NeMo MLP down schedule at M=2048, one of the timing outliers.

[Paired timing samples and configurations](gfx1151-vllm-prefill-followup.json.gz) · [Previous dot/WMMA sweep](gfx1151-vllm-dot-wmma.md) · [Roofline calibration and input sources](gfx1151-vllm-model-shapes.md)
