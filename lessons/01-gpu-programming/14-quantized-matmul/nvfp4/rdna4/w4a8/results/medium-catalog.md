# R9700 · Coverage after medium-batch tuning

[All layer timings](gfx1201-vllm-medium-catalog.csv) · [Latest comparison](medium.md) · [Roofline definitions](README.md#roofline-definitions)

This estimate combines the most recent measurements for each changed schedule. Each compiler has 374 entries from the [full sweep](mixed.md), 21 from [KV-A buffer reuse](reuse.md), three from [split-K read hints](hints.md) and one from [medium batches](medium.md). The CSV names the source for each measurement. Values are complete BF16 layer times under HIP graph replay.

The tables give the median efficiency and count of results reaching at least 85% for each roofline. Values above 95% also count. Shapes have equal weight. Each projection covers 21 token counts, and each token count covers 19 projections.

## FlyDSL 0.4.1 by projection

| Projection | Median ideal | ≥85% ideal | Median fused | ≥85% fused | Lowest fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 80.5% | 178/399 | 90.6% | 296/399 | 13.8% at M=1 |
| DeepSeek-V3 standalone KV-A | 50.0% | 0/21 | 53.2% | 0/21 | 41.1% at M=128 |
| Gemma 3 12B text QKV | 83.3% | 10/21 | 88.8% | 16/21 | 72.1% at M=64 |
| Llama 3.1 8B MLP down | 87.9% | 13/21 | 89.0% | 19/21 | 80.5% at M=64 |
| Llama 3.1 8B MLP gate/up | 94.9% | 13/21 | 96.8% | 20/21 | 84.4% at M=64 |
| Llama 3.1 8B QKV | 83.4% | 6/21 | 86.3% | 16/21 | 72.3% at M=64 |
| Llama 3.3 70B MLP down | 94.5% | 13/21 | 95.9% | 20/21 | 81.3% at M=64 |
| Mistral NeMo MLP down | 89.1% | 13/21 | 90.5% | 20/21 | 81.4% at M=64 |
| Mistral Small 3.2 24B text MLP down | 93.1% | 13/21 | 94.7% | 20/21 | 83.2% at M=64 |
| Phi-3.5 Mini merged gate/up | 90.2% | 12/21 | 92.7% | 19/21 | 80.4% at M=64 |
| Qwen3 14B QKV | 84.9% | 10/21 | 90.0% | 19/21 | 70.9% at M=64 |
| Qwen3 30B-A3B QKV | 72.7% | 0/21 | 74.7% | 5/21 | 62.3% at M=64 |
| Qwen3 32B MLP gate/up | 92.8% | 14/21 | 98.7% | 21/21 | 87.9% at M=64 |
| Qwen3.8-27B Attention output | 82.7% | 8/21 | 87.7% | 14/21 | 76.0% at M=64 |
| Qwen3.8-27B Full attention QKV | 88.3% | 13/21 | 94.1% | 20/21 | 79.7% at M=64 |
| Qwen3.8-27B Linear attention BA | 15.0% | 0/21 | 15.1% | 1/21 | 13.8% at M=1 |
| Qwen3.8-27B Linear attention QKVZ | 90.3% | 13/21 | 95.0% | 20/21 | 79.6% at M=64 |
| Qwen3.8-27B MLP down | 90.0% | 13/21 | 92.1% | 20/21 | 81.1% at M=64 |
| Qwen3.8-27B MLP gate/up | 91.4% | 14/21 | 97.4% | 21/21 | 86.8% at M=64 |
| SmolLM2-1.7B MLP down | 72.5% | 0/21 | 78.8% | 5/21 | 68.1% at M=64 |

## FlyDSL 0.4.1 by m

| M | Median ideal | ≥85% ideal | Median fused | ≥85% fused | Lowest fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 80.5% | 178/399 | 90.6% | 296/399 | 13.8% at Qwen3.8-27B Linear attention BA |
| 1 | 91.4% | 15/19 | 92.5% | 15/19 | 13.8% at Qwen3.8-27B Linear attention BA |
| 2 | 90.8% | 14/19 | 91.7% | 15/19 | 14.3% at Qwen3.8-27B Linear attention BA |
| 3 | 89.1% | 15/19 | 90.1% | 15/19 | 14.6% at Qwen3.8-27B Linear attention BA |
| 4 | 89.4% | 15/19 | 90.5% | 15/19 | 15.1% at Qwen3.8-27B Linear attention BA |
| 5 | 89.5% | 15/19 | 90.6% | 15/19 | 14.9% at Qwen3.8-27B Linear attention BA |
| 6 | 89.6% | 15/19 | 90.6% | 15/19 | 14.3% at Qwen3.8-27B Linear attention BA |
| 7 | 89.4% | 15/19 | 90.5% | 15/19 | 14.6% at Qwen3.8-27B Linear attention BA |
| 8 | 89.4% | 14/19 | 90.4% | 15/19 | 15.0% at Qwen3.8-27B Linear attention BA |
| 9 | 88.1% | 12/19 | 89.0% | 13/19 | 14.8% at Qwen3.8-27B Linear attention BA |
| 12 | 88.5% | 12/19 | 89.4% | 14/19 | 14.8% at Qwen3.8-27B Linear attention BA |
| 13 | 88.3% | 12/19 | 89.2% | 13/19 | 15.1% at Qwen3.8-27B Linear attention BA |
| 16 | 88.4% | 12/19 | 89.4% | 12/19 | 16.3% at Qwen3.8-27B Linear attention BA |
| 32 | 86.3% | 10/19 | 87.2% | 10/19 | 22.2% at Qwen3.8-27B Linear attention BA |
| 64 | 78.8% | 2/19 | 79.7% | 2/19 | 29.5% at Qwen3.8-27B Linear attention BA |
| 128 | 47.5% | 0/19 | 87.1% | 11/19 | 40.2% at Qwen3.8-27B Linear attention BA |
| 256 | 34.0% | 0/19 | 90.2% | 15/19 | 54.6% at DeepSeek-V3 standalone KV-A |
| 512 | 35.9% | 0/19 | 96.4% | 17/19 | 62.8% at DeepSeek-V3 standalone KV-A |
| 1024 | 36.0% | 0/19 | 96.0% | 17/19 | 65.6% at DeepSeek-V3 standalone KV-A |
| 2048 | 36.3% | 0/19 | 95.9% | 18/19 | 63.5% at DeepSeek-V3 standalone KV-A |
| 4096 | 36.5% | 0/19 | 96.6% | 17/19 | 67.8% at Qwen3.8-27B Linear attention BA |
| 8192 | 36.5% | 0/19 | 97.2% | 17/19 | 75.0% at DeepSeek-V3 standalone KV-A |

## FlyDSL 0.5.5 by projection

| Projection | Median ideal | ≥85% ideal | Median fused | ≥85% fused | Lowest fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 80.7% | 180/399 | 90.7% | 296/399 | 13.9% at M=1 |
| DeepSeek-V3 standalone KV-A | 50.1% | 0/21 | 53.4% | 0/21 | 40.7% at M=128 |
| Gemma 3 12B text QKV | 84.1% | 9/21 | 88.6% | 17/21 | 72.0% at M=64 |
| Llama 3.1 8B MLP down | 87.9% | 13/21 | 89.1% | 19/21 | 80.8% at M=64 |
| Llama 3.1 8B MLP gate/up | 94.9% | 13/21 | 96.7% | 20/21 | 84.5% at M=64 |
| Llama 3.1 8B QKV | 83.3% | 7/21 | 86.6% | 14/21 | 72.5% at M=64 |
| Llama 3.3 70B MLP down | 94.5% | 13/21 | 96.1% | 20/21 | 80.7% at M=64 |
| Mistral NeMo MLP down | 89.2% | 13/21 | 90.7% | 20/21 | 81.1% at M=64 |
| Mistral Small 3.2 24B text MLP down | 93.3% | 13/21 | 94.8% | 20/21 | 83.4% at M=64 |
| Phi-3.5 Mini merged gate/up | 90.8% | 12/21 | 92.9% | 20/21 | 81.5% at M=64 |
| Qwen3 14B QKV | 85.1% | 11/21 | 90.3% | 19/21 | 73.7% at M=64 |
| Qwen3 30B-A3B QKV | 72.3% | 0/21 | 74.4% | 5/21 | 62.2% at M=64 |
| Qwen3 32B MLP gate/up | 92.7% | 14/21 | 98.7% | 21/21 | 87.0% at M=64 |
| Qwen3.8-27B Attention output | 82.4% | 8/21 | 87.2% | 14/21 | 74.7% at M=64 |
| Qwen3.8-27B Full attention QKV | 88.5% | 13/21 | 94.2% | 20/21 | 79.6% at M=64 |
| Qwen3.8-27B Linear attention BA | 15.2% | 1/21 | 15.4% | 1/21 | 13.9% at M=1 |
| Qwen3.8-27B Linear attention QKVZ | 89.5% | 13/21 | 94.8% | 20/21 | 77.9% at M=64 |
| Qwen3.8-27B MLP down | 90.0% | 13/21 | 92.0% | 20/21 | 80.8% at M=64 |
| Qwen3.8-27B MLP gate/up | 91.3% | 14/21 | 97.3% | 21/21 | 86.7% at M=64 |
| SmolLM2-1.7B MLP down | 72.7% | 0/21 | 79.1% | 5/21 | 69.5% at M=64 |

## FlyDSL 0.5.5 by m

| M | Median ideal | ≥85% ideal | Median fused | ≥85% fused | Lowest fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 80.7% | 180/399 | 90.7% | 296/399 | 13.9% at Qwen3.8-27B Linear attention BA |
| 1 | 91.3% | 15/19 | 92.3% | 15/19 | 13.9% at Qwen3.8-27B Linear attention BA |
| 2 | 90.8% | 14/19 | 91.7% | 15/19 | 14.5% at Qwen3.8-27B Linear attention BA |
| 3 | 89.2% | 15/19 | 90.3% | 15/19 | 14.7% at Qwen3.8-27B Linear attention BA |
| 4 | 89.8% | 15/19 | 90.8% | 15/19 | 15.4% at Qwen3.8-27B Linear attention BA |
| 5 | 89.6% | 15/19 | 90.7% | 15/19 | 15.1% at Qwen3.8-27B Linear attention BA |
| 6 | 89.6% | 15/19 | 90.7% | 15/19 | 14.5% at Qwen3.8-27B Linear attention BA |
| 7 | 89.6% | 15/19 | 90.6% | 15/19 | 14.9% at Qwen3.8-27B Linear attention BA |
| 8 | 89.5% | 15/19 | 90.6% | 15/19 | 15.1% at Qwen3.8-27B Linear attention BA |
| 9 | 88.1% | 12/19 | 89.1% | 13/19 | 14.7% at Qwen3.8-27B Linear attention BA |
| 12 | 88.5% | 12/19 | 89.5% | 13/19 | 14.8% at Qwen3.8-27B Linear attention BA |
| 13 | 88.5% | 12/19 | 89.5% | 13/19 | 15.2% at Qwen3.8-27B Linear attention BA |
| 16 | 88.5% | 12/19 | 89.4% | 12/19 | 16.4% at Qwen3.8-27B Linear attention BA |
| 32 | 86.4% | 10/19 | 87.3% | 11/19 | 22.3% at Qwen3.8-27B Linear attention BA |
| 64 | 78.7% | 2/19 | 79.6% | 2/19 | 29.7% at Qwen3.8-27B Linear attention BA |
| 128 | 47.8% | 0/19 | 86.4% | 11/19 | 40.5% at Qwen3.8-27B Linear attention BA |
| 256 | 33.9% | 0/19 | 90.6% | 15/19 | 53.4% at DeepSeek-V3 standalone KV-A |
| 512 | 35.6% | 0/19 | 95.0% | 17/19 | 62.1% at DeepSeek-V3 standalone KV-A |
| 1024 | 35.8% | 0/19 | 93.9% | 17/19 | 67.9% at DeepSeek-V3 standalone KV-A |
| 2048 | 36.5% | 1/19 | 97.2% | 18/19 | 64.0% at DeepSeek-V3 standalone KV-A |
| 4096 | 36.6% | 0/19 | 97.8% | 17/19 | 67.7% at Qwen3.8-27B Linear attention BA |
| 8192 | 36.8% | 0/19 | 97.8% | 17/19 | 75.7% at DeepSeek-V3 standalone KV-A |
