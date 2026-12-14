# gfx1151 NVFP4 prefill tiling

The paired HIP graph sweep uses AMD Radeon 8060S Graphics and the same 244.71 GB/s and 33.90 BF16 TFLOP/s roof as the earlier sweep.
The catalog ran 13 paired rounds with 64 MiB or more of rotating prepared weights.
The six Qwen3.8 projections use pinned QUASAR-NVFP4 checkpoint weights.
The other projections use seeded NVFP4 data. Weight preparation and compilation run before capture.
The chunked and batched GEMM schedules decode each weight matrix once per call.

| Sweep | Points | Changed schedules | Geometric mean latency reduction on changes | Points at ≥85% of roof |
| --- | ---: | ---: | ---: | ---: |
| Model shape catalog | 95 | 8 | 9.9% | 71 → 72 |
| Held-out narrow prefill | 103 | 42 | 37.2% | 3 → 27 |
| Held-out early prefill | 110 | 80 | 16.0% | 0 → 12 |
| Held-out wider prefill | 32 | 15 | 5.9% | 20 → 24 |
| Held-out tall prefill | 40 | 28 | 5.1% | 26 → 35 |
| Held-out long prefill with deep K | 27 | 21 | 8.5% | 24 → 25 |
| Held-out GEMMs with decoded weights | 56 | 37 | 18.7% | 5 → 21 |
| Held-out decode | 245 | 0 | — | 70 → 71 |
| FP16 checks | 8 | 0 | — | 2 → 2 |

The final selector reproduced the launch configuration for all 557 points in the catalog and the reused holdout sweeps. The archive records the source hashes and the configuration comparison.

## Catalog roofline

Each percentage divides the roofline time by the median graph latency.

| Projection | N × K | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 77.2% | 65.3% | 89.8% | 87.6% | 97.3% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 89.0% | 80.6% | 90.8% | 83.8% | 92.4% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 94.5% | 84.2% | 91.5% | 91.5% | 96.7% |
| Mistral NeMo MLP down | 5120 × 14336 | 92.3% | 84.3% | 93.2% | 89.7% | 89.5% |
| Llama 3.1 8B QKV | 6144 × 4096 | 89.6% | 73.1% | 88.7% | 89.7% | 93.4% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 96.6% | 85.7% | 91.7% | 93.3% | 88.3% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 91.8% | 80.4% | 81.0% | 87.9% | 86.5% |
| Qwen3 14B QKV | 7168 × 5120 | 90.4% | 88.8% | 92.9% | 92.4% | 95.1% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 86.3% | 82.5% | 79.7% | 77.3% | 81.4% |
| Gemma 3 12B text QKV | 8192 × 3840 | 87.6% | 84.9% | 88.7% | 89.9% | 101.1% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 93.3% | 83.9% | 93.1% | 88.7% | 97.0% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 97.2% | 93.9% | 97.8% | 96.5% | 100.7% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 94.7% | 89.8% | 87.4% | 87.2% | 87.2% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 92.3% | 91.2% | 95.8% | 97.2% | 100.4% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 97.0% | 83.3% | 88.6% | 90.2% | 90.5% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 95.0% | 78.2% | 87.1% | 89.1% | 89.7% |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 39.7% | 61.8% | 82.9% | 75.9% | 78.3% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 90.2% | 87.8% | 92.5% | 89.8% | 98.8% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 92.5% | 81.5% | 91.4% | 92.7% | 92.7% |

23 catalog points remain below 85%. The largest gap is Qwen3.8-27B Linear attention BA at M=1, measured at 3.90 µs (39.7% of the calibrated roof).

## Changed catalog schedules

| Projection | M | Before (µs) | After (µs) | Paired latency change | Roof before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 2048 | 646.09 | 569.62 | -11.9% | 77.2% → 87.6% |
| DeepSeek-V3 standalone KV-A | 8192 | 2296.05 | 2051.82 | -10.6% | 86.9% → 97.3% |
| SmolLM2-1.7B MLP down | 8192 | 9205.42 | 8779.27 | -5.1% | 88.1% → 92.4% |
| Llama 3.1 8B QKV | 2048 | 3630.21 | 3389.19 | -5.2% | 83.8% → 89.7% |
| Llama 3.1 8B MLP down | 128 | 623.37 | 551.57 | -11.2% | 71.1% → 80.4% |
| Mistral Small 3.2 24B text MLP down | 8192 | 91761.84 | 83613.20 | -8.4% | 88.4% → 97.0% |
| Qwen3.8-27B Linear attention BA | 512 | 30.19 | 28.16 | -8.3% | 77.3% → 82.9% |
| Qwen3.8-27B Linear attention BA | 8192 | 543.44 | 448.02 | -17.6% | 64.5% → 78.3% |

The largest paired latency increase in the 18 repeated points was 1.28%.

[Timing samples and launch configurations](gfx1151-vllm-prefill-tiling.json.gz) · [Previous crossover and roofline measurements](gfx1151-vllm-k-stage-scheduling.md) · [Roofline calibration and model inputs](gfx1151-vllm-model-shapes.md)
