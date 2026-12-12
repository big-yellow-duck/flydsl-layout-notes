# gfx1151 NVFP4 dot and WMMA crossover

[Post-cleanup performance by projection and token count](gfx1151-vllm-post-dot.md)

[Follow-up measurements for short row tails and prefill](gfx1151-vllm-prefill-followup.md)

The vLLM selector can use FlyDSL BF16 pair dots on the same prepared NVFP4
weight panels as WMMA. It considers the number of activation rows, projection
shape, and BF16 activation alignment. The graph timings cover the matmul path
with weights prepared ahead of capture. These are W4A16 timings. The frozen
baseline uses the earlier
WMMA, Triton GEMV, and dequant-plus-matmul choices. [Paired timing samples, configurations and source hashes](gfx1151-vllm-dot-wmma.json.gz)

| Sweep | Points | Geometric mean latency reduction | Points at ≥85% of roof |
| --- | ---: | ---: | ---: |
| Model shape catalog | 95 | 1.3% | 65 → 67 |
| Model decode at M=1 | 19 | 5.6% | 14 → 17 |
| Model shapes around the crossover | 228 | 9.9% | 24 → 88 |
| Held-out crossover shapes | 420 | 13.9% | 55 → 144 |

The roof uses 244.71 GB/s and 33.90 BF16 TFLOP/s on Radeon 8060S. It counts
padded packed weights, K16 scales, BF16 inputs and BF16 outputs once. The
Qwen3.8 rows use the pinned QUASAR-NVFP4 weights. Other rows use seeded NVFP4
fixtures. Each pair rotates at least 64 MiB of distinct prepared weights. The
selector sweeps use 13 paired graph timing rounds. Follow-up measurements
for changed configurations use 17 to 23 rounds. [Roofline calibration](gfx1151-vllm-model-shapes.md#roofline-and-results)

## Selected crossover

The dot kernel reuses decoded weight pairs across the active rows of a
tile. WMMA becomes faster as more rows fill its fragments. The selector
uses a conservative cutoff for the smallest projections. For example,
`96 × 5120` also favors the best tested dot schedule at 20 rows, and by 28
rows the best WMMA schedule is faster. The table shows the selected schedule
and measured latency on both sides of each switch.

| Projection | N × K | Last dot M | Dot µs | First WMMA M | WMMA µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 4 | 15.93 | 5 | 16.58 |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 7 | 53.71 | 8 | 54.37 |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 6 | 136.95 | 7 | 148.95 |
| Mistral NeMo MLP down | 5120 × 14336 | 6 | 196.95 | 7 | 209.12 |
| Llama 3.1 8B QKV | 6144 × 4096 | 3 | 71.69 | 4 | 76.24 |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 7 | 307.66 | 8 | 330.02 |
| Llama 3.1 8B MLP down | 4096 × 14336 | 3 | 156.11 | 4 | 165.52 |
| Qwen3 14B QKV | 7168 × 5120 | 6 | 103.55 | 7 | 108.06 |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 6 | 35.13 | 7 | 35.59 |
| Gemma 3 12B text QKV | 8192 × 3840 | 2 | 85.20 | 3 | 87.56 |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 6 | 452.98 | 7 | 471.34 |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 6 | 654.72 | 7 | 683.90 |
| Llama 3.3 70B MLP down | 8192 × 28672 | 2 | 592.33 | 3 | 608.74 |
| Qwen3.8-27B MLP down | 5120 × 17408 | 6 | 235.88 | 7 | 251.50 |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 6 | 450.70 | 7 | 477.36 |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 6 | 222.40 | 7 | 238.42 |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 16 | 6.23 | 17 | 7.86 |
| Qwen3.8-27B Attention output | 5120 × 6144 | 6 | 89.49 | 7 | 95.43 |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 7 | 205.78 | 8 | 212.58 |

## Roofline by model shape

Each cell reports ideal time divided by measured time. The two M=1 columns
show the previous selector and the current selector, respectively.

| Projection | N × K | Previous M=1 | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 71.2% | 78.0% | 58.1% | 69.9% | 74.0% | 76.7% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 81.6% | 88.8% | 70.0% | 83.3% | 72.4% | 89.3% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 88.7% | 94.5% | 79.2% | 85.0% | 86.7% | 88.0% |
| Mistral NeMo MLP down | 5120 × 14336 | 89.7% | 93.0% | 81.9% | 90.9% | 88.1% | 88.8% |
| Llama 3.1 8B QKV | 6144 × 4096 | 82.4% | 93.3% | 83.6% | 86.6% | 83.4% | 86.5% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 91.2% | 96.5% | 89.1% | 95.1% | 97.8% | 96.5% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 88.2% | 90.7% | 77.6% | 86.8% | 93.1% | 86.7% |
| Qwen3 14B QKV | 7168 × 5120 | 87.0% | 90.6% | 89.0% | 92.5% | 92.7% | 94.7% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 78.8% | 86.9% | 83.7% | 83.7% | 82.1% | 84.8% |
| Gemma 3 12B text QKV | 8192 × 3840 | 87.1% | 87.5% | 87.1% | 92.9% | 93.7% | 94.7% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 93.7% | 93.7% | 84.9% | 94.1% | 86.3% | 87.0% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 94.2% | 97.6% | 94.8% | 97.9% | 100.1% | 99.0% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 92.5% | 95.1% | 90.3% | 85.8% | 87.2% | 84.5% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 90.4% | 92.5% | 93.4% | 99.1% | 102.4% | 97.9% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 92.6% | 96.9% | 93.5% | 94.9% | 92.0% | 97.6% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 88.7% | 94.9% | 84.8% | 92.0% | 93.7% | 89.8% |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 34.1% | 40.0% | 51.8% | 65.5% | 75.9% | 59.2% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 85.4% | 91.2% | 84.2% | 91.6% | 86.5% | 85.8% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 89.9% | 95.1% | 77.4% | 87.3% | 88.6% | 89.7% |

The launch-bound Qwen3.8 BA projection at M=1 runs in 3.87 µs.
The bandwidth-and-compute roof gives a 1.82 µs budget
for 85%, close to the 1.71 µs single-store graph control measured on this
GPU. The shortfall is largest on narrow projections. The table also records
the remaining prefill gaps.

[Model shapes and input sources](gfx1151-vllm-model-shapes.md) · [Previous selector tuning](gfx1151-vllm-selector-tuning.md)
