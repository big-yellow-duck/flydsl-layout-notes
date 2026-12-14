# gfx1151 NVFP4 performance since PR readiness

[PR #73263](https://github.com/vllm-project/vllm/pull/73263) was marked ready
on December 11, 2026 at [8894199](https://github.com/vllm-project/vllm/commit/8894199edd0e5456a34e68893424ac230e2436ff).
This run compares that implementation directly with the cleaned working tree
based on `c4e86a0`. The [pre-dot comparison](gfx1151-vllm-post-dot.md)
starts later, after the first selector and Triton GEMV optimizations.
[Paired timings, schedules and source hashes](gfx1151-vllm-pr-ready.json.gz)

## Catalog

Negative changes mean lower latency. The catalog covers 19 projections
at five token counts. Qwen3.8-27B contributes six of those projections.

| Sample | Cases | Latency change | Speedup | ≥85% of roof |
| --- | ---: | ---: | ---: | ---: |
| All | 95 | -5.7% | 1.06× | 63 → 77 |
| M=1 | 19 | -12.7% | 1.15× | 3 → 15 |
| M=128 | 19 | -7.4% | 1.08× | 11 → 14 |
| M=512 | 19 | -3.1% | 1.03× | 17 → 17 |
| M=2048 | 19 | -2.8% | 1.03× | 15 → 15 |
| M=8192 | 19 | -2.0% | 1.02× | 17 → 16 |
| Qwen3.8-27B | 30 | -5.8% | 1.06× | 21 → 25 |
| Qwen3.8-27B M=1 | 6 | -14.6% | 1.17× | 2 → 5 |

## Small batches

This sweep measures M=1 independently. Only the subset using `v_dot`
switches from WMMA to BF16 pair dots. Other changes include WMMA tile
selection and workgroup reductions.

| Sample | Cases | Latency change | Speedup | ≥85% of roof |
| --- | ---: | ---: | ---: | ---: |
| All | 228 | -5.5% | 1.06× | 17 → 49 |
| Using v_dot | 108 | -8.1% | 1.09× | 10 → 41 |
| M=1 | 19 | -12.2% | 1.14× | 2 → 11 |
| M=2 | 19 | -7.4% | 1.08× | 2 → 8 |
| M=3 | 19 | -9.7% | 1.11× | 1 → 10 |
| M=4 | 19 | -4.5% | 1.05× | 3 → 5 |
| M=5 | 19 | -5.7% | 1.06× | 1 → 5 |
| M=6 | 19 | -5.7% | 1.06× | 1 → 3 |
| M=7 | 19 | -4.2% | 1.04× | 1 → 1 |
| M=8 | 19 | -4.6% | 1.05× | 2 → 1 |
| M=9 | 19 | -3.6% | 1.04× | 1 → 1 |
| M=12 | 19 | -3.1% | 1.03× | 1 → 2 |
| M=13 | 19 | -2.4% | 1.02× | 1 → 1 |
| M=16 | 19 | -2.0% | 1.02× | 1 → 1 |

## Small-batch roof utilization

Each cell gives the percentage of the empirical roof reached by the cleaned
backend. Columns show M. Bold values reach 85% before rounding. The last
column averages measured latency minus roofline time across the 12 token
counts. This idealized gap includes launch and reduction costs.

| Projection | N × K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 12 | 13 | 16 | Mean gap (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 63.0 | 55.5 | 53.7 | 55.2 | 55.4 | 56.5 | 56.4 | 56.9 | 56.7 | 58.2 | 58.5 | 59.7 | 7.5 |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 83.5 | 74.5 | 73.7 | 73.1 | 72.8 | 72.3 | 71.2 | 71.3 | 70.6 | 63.9 | 63.0 | 64.2 | 16.2 |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | **94.0** | 84.8 | **92.2** | 81.0 | 80.3 | 80.9 | 81.8 | 79.9 | 80.0 | 80.3 | 80.4 | 80.5 | 24.3 |
| Mistral NeMo MLP down | 5120 × 14336 | 79.1 | **92.0** | **91.6** | **92.1** | 84.2 | 81.5 | 78.9 | 79.4 | 78.8 | 78.8 | 79.1 | 79.5 | 35.8 |
| Llama 3.1 8B QKV | 6144 × 4096 | 76.3 | 78.2 | 76.5 | 78.8 | 78.8 | 68.9 | 78.5 | 69.3 | 75.6 | 68.2 | 69.9 | 67.9 | 20.9 |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | **91.7** | **91.2** | **91.6** | 83.1 | 84.5 | 82.1 | 81.7 | 81.6 | 81.6 | 81.0 | 81.0 | 81.6 | 51.0 |
| Llama 3.1 8B MLP down | 4096 × 14336 | **92.8** | 81.6 | 81.5 | 81.0 | 80.4 | 81.2 | 80.6 | 81.4 | 81.5 | 81.3 | 81.1 | 82.1 | 29.6 |
| Qwen3 14B QKV | 7168 × 5120 | **92.4** | 81.9 | 78.7 | 78.6 | 78.5 | 79.0 | 79.7 | 78.1 | 78.3 | 78.5 | 78.6 | 78.6 | 21.4 |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 80.6 | 79.5 | 79.5 | 68.0 | 67.9 | 68.0 | 68.1 | 69.1 | 67.7 | 68.4 | 68.5 | 68.9 | 10.1 |
| Gemma 3 12B text QKV | 8192 × 3840 | 82.9 | 80.6 | **85.3** | 79.6 | 82.7 | 80.3 | 79.9 | 81.7 | 80.2 | 80.5 | 80.6 | 80.9 | 16.9 |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | **92.1** | **90.8** | **85.0** | **85.2** | **91.8** | 84.0 | 83.8 | 83.7 | 84.4 | 77.7 | 76.1 | 70.6 | 77.9 |
| Qwen3 32B MLP gate/up | 51200 × 5120 | **96.3** | **90.2** | **89.7** | **89.1** | **85.4** | **85.6** | 84.7 | **85.7** | **85.6** | **86.5** | **85.9** | **86.2** | 86.8 |
| Llama 3.3 70B MLP down | 8192 × 28672 | **86.3** | **86.3** | 76.5 | 80.4 | 81.6 | 81.6 | 81.9 | 81.4 | 81.5 | 81.6 | 81.6 | 81.7 | 120.6 |
| Qwen3.8-27B MLP down | 5120 × 17408 | **93.5** | 85.0 | **93.7** | 82.5 | **85.7** | 82.0 | 82.2 | 81.4 | 81.5 | 81.8 | 81.7 | 82.7 | 38.5 |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | **96.7** | **89.8** | **88.9** | **88.8** | **89.0** | **89.1** | **88.9** | 82.5 | 82.6 | **86.0** | 82.8 | 83.0 | 60.7 |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | **90.8** | **89.3** | **90.3** | **88.0** | **88.1** | **88.2** | 77.1 | 78.0 | 81.6 | 78.4 | 78.6 | 78.7 | 38.2 |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 30.2 | 25.7 | 25.7 | 24.6 | 23.9 | 24.5 | 26.8 | 26.5 | 25.9 | 31.1 | 30.1 | 32.0 | 4.9 |
| Qwen3.8-27B Attention output | 5120 × 6144 | 82.3 | 78.5 | 79.3 | 81.4 | 79.6 | 79.6 | 79.6 | 79.8 | 76.1 | 68.0 | 68.2 | 68.3 | 22.6 |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | **92.3** | **92.2** | **89.7** | 79.2 | 81.5 | 79.5 | 79.4 | 78.6 | 78.4 | 78.6 | 79.0 | 78.9 | 37.4 |

## Catalog by projection

| Projection | N × K | M=1 before → after (µs) | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 17.99 → 15.10 | -28.5% | -10.4% | -7.8% | -24.3% | -22.9% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 55.03 → 46.04 | -26.7% | -13.2% | -5.6% | +1.3% | -6.7% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 145.99 → 122.52 | -13.1% | 0.0% | +0.2% | -1.2% | +0.3% |
| Mistral NeMo MLP down | 5120 × 14336 | 218.85 → 183.95 | -16.4% | -11.1% | +0.1% | -0.5% | +0.6% |
| Llama 3.1 8B QKV | 6144 × 4096 | 73.23 → 67.09 | -2.4% | -7.6% | -6.8% | -2.5% | +0.4% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 333.04 → 311.42 | -5.1% | +0.1% | 0.0% | -0.8% | -0.4% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 169.16 → 146.52 | -12.7% | -9.1% | -5.0% | -4.5% | +0.8% |
| Qwen3 14B QKV | 7168 × 5120 | 108.09 → 92.64 | -0.1% | -7.6% | -0.1% | 0.0% | +0.1% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 36.04 → 30.66 | -12.6% | -7.3% | +1.6% | -6.6% | +0.6% |
| Gemma 3 12B text QKV | 8192 × 3840 | 90.43 → 80.53 | -3.6% | -0.1% | -7.7% | +0.5% | 0.0% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 458.05 → 420.65 | -8.5% | -9.9% | -0.4% | -10.6% | -0.4% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 666.51 → 625.30 | -6.3% | -3.9% | 0.0% | -0.1% | -0.1% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 707.42 → 620.76 | -12.9% | -8.6% | -3.9% | +1.1% | +0.3% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 248.08 → 220.36 | -0.5% | -10.5% | +0.1% | -0.2% | 0.0% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 465.40 → 424.29 | -8.8% | -5.5% | +0.1% | -0.1% | 0.0% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 221.14 → 215.42 | -10.3% | -0.1% | +1.6% | 0.0% | -0.1% |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 6.69 → 5.17 | -31.7% | -20.6% | -22.2% | 0.0% | -8.2% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 92.07 → 83.60 | -13.9% | -12.9% | -0.3% | -0.9% | +1.4% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 218.67 → 180.72 | -18.8% | 0.0% | +0.9% | -0.4% | 0.0% |

The two largest small-batch slowdowns were Gemma 3 12B QKV at M=2
(+14.5%) and M=4 (+7.3%). A separate 31-round check with a second seed
measured +0.03% and +0.09%. The original sweep retains both observations.

## Method

Radeon 8060S, gfx1151, FlyDSL 0.5.5 and PyTorch 2.13.0+rocm10.1.0.
Each W4A16 HIP graph pair uses the same prepared weights and BF16 inputs.
The six Qwen3.8 projections use the pinned QUASAR checkpoint. Other weights
are seeded. The harness checks up to 32 leading and trailing rows against
the PR implementation and rotates at least 64 MiB of prepared weights.

Each case uses the median after/before latency ratio over 13 paired rounds.
The tables summarize cases by geometric mean. Separate median times can
give a different ratio. The [roof calibration](gfx1151-vllm-model-shapes.md)
uses 244.71 GB/s and 33.90 BF16 TFLOP/s. Compilation, weight preparation,
W4A4 activation rounding and serving overhead are excluded.
