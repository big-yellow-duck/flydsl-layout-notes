# R9700 · Streaming dot reads for short batches

[Per-shape results](gfx1201-vllm-dot-stream.csv) · [399-case catalog](gfx1201-vllm-dot-stream-catalog.csv) · [Hardware budgets](gfx1201-vllm-dot-stream-budgets.csv) · [Graph samples and ISA counts](gfx1201-vllm-dot-stream.json.gz) · [Previous selector](halves.md)

The dot kernel reads one packed K16 group as two 32-bit words and one E4M3 scale byte. The new path uses a single 64-bit buffer read with a non-temporal hint for the two words. The scale byte uses a separate buffer read. The choice depends on the projection size and the existing column tile, so the compiled kernel cache already distinguishes the variants.

* For N ≥ 2048, stream four-column tiles. For eight-column tiles, also require K ≤ 6144 and N × K ≤ 35 × 2²⁰.
* For projections with 23 × 2²⁰ through 35 × 2²⁰ weight values, distinguish the two tiles. Four-column tiles use `TH_LOAD_NT` for weights and a default scale read. Eight-column tiles use `TH_LOAD_NT_HT` for weights and `TH_LOAD_RT_NT` for scales.
* Outside that range, eligible tiles use `TH_LOAD_NT` for both reads.
* Keep the existing loads on other tiles. The weight layout, activation conversion, K16 scaling, FP8 dot instructions, reduction order and launch count stay the same.

The [screening results](../../../../../../../experiments/nvfp4-rdna4/README.md#streaming-k16-groups-in-the-dot-kernel) explain why we kept the original workgroup count and used larger weight rotations to select the hints. These cutoffs are empirical. The timings do not measure cache hit rates.

## Paired BF16 layer timings

The [grid](dot_shapes.py) covers 126 cases on both R9700s, including 28 unchanged controls. We alternate two input buffers and rotate at least 128 MiB or 1 GiB of distinct weight and scale buffers. The graphs use opposite capture orders on the two GPUs and reverse the order again for the larger rotation. After 12 or six warmup rounds respectively, each of 13 shuffled rounds runs one settling replay and three timed replays per version. We use the median paired ratio on each card, then the median across cards. The table gives geometric means of time changes. Negative values mean faster runs.

| FlyDSL | Cases | Faster at 128 MiB | Both GPUs | Time | Faster at 1 GiB | Both GPUs | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Both reads | 59/62 | 58/62 | -2.33% | 62/62 | 62/62 | -2.71% |
| 0.4.1 | Weights only | 20/20 | 20/20 | -10.50% | 20/20 | 20/20 | -1.87% |
| 0.4.1 | Eight-column hints | 15/16 | 14/16 | -0.48% | 16/16 | 16/16 | -0.58% |
| 0.4.1 | All changed | 94/98 | 92/98 | -3.76% | 98/98 | 98/98 | -2.19% |
| 0.4.1 | Changed catalog | 17/17 | 16/17 | -3.11% | 17/17 | 17/17 | -1.15% |
| 0.4.1 | Controls | 12/28 | 6/28 | +0.03% | 16/28 | 12/28 | +0.00% |
| 0.5.5 | Both reads | 59/62 | 57/62 | -2.10% | 62/62 | 62/62 | -2.52% |
| 0.5.5 | Weights only | 20/20 | 20/20 | -10.48% | 20/20 | 20/20 | -1.89% |
| 0.5.5 | Eight-column hints | 16/16 | 16/16 | -0.47% | 16/16 | 16/16 | -0.60% |
| 0.5.5 | All changed | 95/98 | 93/98 | -3.61% | 98/98 | 98/98 | -2.08% |
| 0.5.5 | Changed catalog | 17/17 | 17/17 | -3.18% | 17/17 | 17/17 | -1.22% |
| 0.5.5 | Controls | 12/28 | 6/28 | +0.02% | 13/28 | 9/28 | +0.01% |

All 17 changed model cases improved on the two-card median at both rotation sizes on each compiler. At 128 MiB the geometric mean time fell by 3.11% on 0.4.1 and 3.18% on 0.5.5. Qwen3.8 attention output at M=2 on GPU 1 took 0.03% longer on 0.4.1. At 1 GiB every changed model case improved on both GPUs, with geometric mean savings of 1.15% and 1.22%.

The four-column tiles that keep the default scale hint account for most of the smaller rotation’s gains. A 128 MiB rotation of packed weights and scale bytes contains roughly 14 MiB of scales before rounding to a whole number of layers. At 1 GiB that grows to roughly 114 MiB. This makes the smaller result a poor estimate of the savings with a large working set.

At 1 GiB all 98 changed shapes ran faster on each card with both compilers. At 128 MiB the two-card median was slower on four boundary cases with 0.4.1 and three with 0.5.5. The largest increases were 0.23% for M=2, N=2064, K=4096 and 0.52% for M=2, N=2048, K=4096 respectively. The [CSV](gfx1201-vllm-dot-stream.csv) includes the unchanged controls and both rotation sizes.

### Confirmation with new inputs

The first eight-column candidate looked faster with 128 MiB, but it regressed on three model projections at 2 GiB. We changed the weight and scale hints on that tile and repeated the comparison. In the [confirmation run](gfx1201-vllm-dot-stream-repeat.csv), all 42 cases improved on both GPUs with both larger rotations and compilers. This includes every affected model case.

| FlyDSL | 17 model cases, 1 GiB | 17 model cases, 2 GiB | All 42 cases, 1 GiB | All 42 cases, 2 GiB |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | -1.11% | -0.88% | -2.54% | -2.59% |
| 0.5.5 | -1.20% | -0.90% | -2.42% | -2.46% |

All 336 confirmation outputs matched the previous implementation bit for bit. The maximum sampled relative L2 error against FP32 was below 0.00224.

## Changed model cases

The paired change uses matched rounds. The displayed times and roofline percentages use separate medians, so their ratios can differ slightly. The hardware reference counts each packed weight and scale byte once per invocation. If some bytes remain cached between graph replays, the resulting effective rate can exceed the published DRAM bandwidth.

| FlyDSL | Projection | M | Rotation | Time (µs) | Paired change | Hardware roof |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | SmolLM2-1.7B MLP down | 1 | 128 MiB | 18.435 → 18.159 | -1.48% | 80.2% → 81.4% |
| 0.4.1 | SmolLM2-1.7B MLP down | 1 | 1 GiB | 17.979 → 17.667 | -1.74% | 82.2% → 83.6% |
| 0.4.1 | Qwen3 30B-A3B QKV | 1 | 128 MiB | 12.515 → 12.355 | -1.12% | 73.8% → 74.8% |
| 0.4.1 | Qwen3 30B-A3B QKV | 1 | 1 GiB | 12.240 → 12.023 | -1.77% | 75.5% → 76.8% |
| 0.4.1 | Qwen3.8-27B Attention output | 1 | 128 MiB | 31.565 → 28.260 | -10.46% | 87.7% → 98.0% |
| 0.4.1 | Qwen3.8-27B Attention output | 1 | 1 GiB | 30.916 → 30.222 | -2.23% | 89.5% → 91.6% |
| 0.4.1 | Llama 3.1 8B QKV | 1 | 128 MiB | 25.868 → 23.213 | -10.26% | 85.6% → 95.4% |
| 0.4.1 | Llama 3.1 8B QKV | 1 | 1 GiB | 25.310 → 24.834 | -1.89% | 87.5% → 89.2% |
| 0.4.1 | Qwen3 14B QKV | 1 | 128 MiB | 36.216 → 32.345 | -10.65% | 89.2% → 99.8% |
| 0.4.1 | Qwen3 14B QKV | 1 | 1 GiB | 35.572 → 35.102 | -1.31% | 90.8% → 92.0% |
| 0.4.1 | Gemma 3 12B text QKV | 1 | 128 MiB | 31.547 → 28.250 | -10.42% | 87.8% → 98.0% |
| 0.4.1 | Gemma 3 12B text QKV | 1 | 1 GiB | 30.924 → 30.231 | -2.17% | 89.5% → 91.6% |
| 0.4.1 | Qwen3.8-27B Full attention QKV | 1 | 128 MiB | 69.238 → 68.726 | -0.73% | 93.3% → 94.0% |
| 0.4.1 | Qwen3.8-27B Full attention QKV | 1 | 1 GiB | 68.147 → 67.624 | -0.76% | 94.8% → 95.5% |
| 0.4.1 | Phi-3.5 Mini merged gate/up | 1 | 128 MiB | 48.402 → 47.983 | -0.89% | 91.5% → 92.3% |
| 0.4.1 | Phi-3.5 Mini merged gate/up | 1 | 1 GiB | 47.630 → 47.175 | -0.95% | 93.0% → 93.9% |
| 0.4.1 | Qwen3.8-27B Linear attention QKVZ | 1 | 128 MiB | 78.465 → 77.960 | -0.67% | 94.0% → 94.7% |
| 0.4.1 | Qwen3.8-27B Linear attention QKVZ | 1 | 1 GiB | 77.433 → 76.906 | -0.63% | 95.3% → 96.0% |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 1 | 128 MiB | 108.118 → 107.395 | -0.68% | 95.6% → 96.2% |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 1 | 1 GiB | 107.129 → 106.382 | -0.69% | 96.4% → 97.1% |
| 0.4.1 | Qwen3.8-27B MLP gate/up | 1 | 128 MiB | 162.959 → 162.032 | -0.56% | 96.2% → 96.8% |
| 0.4.1 | Qwen3.8-27B MLP gate/up | 1 | 1 GiB | 160.923 → 160.092 | -0.52% | 97.4% → 97.9% |
| 0.4.1 | Qwen3 32B MLP gate/up | 1 | 128 MiB | 236.930 → 235.727 | -0.51% | 97.3% → 97.8% |
| 0.4.1 | Qwen3 32B MLP gate/up | 1 | 1 GiB | 235.109 → 233.949 | -0.49% | 98.1% → 98.6% |
| 0.4.1 | Qwen3 30B-A3B QKV | 2 | 128 MiB | 12.795 → 12.620 | -1.17% | 72.4% → 73.4% |
| 0.4.1 | Qwen3 30B-A3B QKV | 2 | 1 GiB | 12.485 → 12.225 | -2.03% | 74.2% → 75.8% |
| 0.4.1 | Qwen3.8-27B Attention output | 2 | 128 MiB | 32.232 → 32.184 | -0.16% | 86.0% → 86.1% |
| 0.4.1 | Qwen3.8-27B Attention output | 2 | 1 GiB | 31.667 → 31.545 | -0.32% | 87.5% → 87.9% |
| 0.4.1 | Llama 3.1 8B QKV | 2 | 128 MiB | 26.335 → 26.286 | -0.16% | 84.2% → 84.4% |
| 0.4.1 | Llama 3.1 8B QKV | 2 | 1 GiB | 25.863 → 25.728 | -0.47% | 85.8% → 86.2% |
| 0.4.1 | Qwen3 14B QKV | 2 | 128 MiB | 37.024 → 36.791 | -0.65% | 87.3% → 87.9% |
| 0.4.1 | Qwen3 14B QKV | 2 | 1 GiB | 36.436 → 36.169 | -0.69% | 88.7% → 89.4% |
| 0.4.1 | Gemma 3 12B text QKV | 2 | 128 MiB | 32.093 → 31.826 | -0.85% | 86.4% → 87.1% |
| 0.4.1 | Gemma 3 12B text QKV | 2 | 1 GiB | 31.530 → 31.243 | -0.89% | 87.9% → 88.7% |
| 0.5.5 | SmolLM2-1.7B MLP down | 1 | 128 MiB | 18.294 → 18.082 | -1.19% | 80.8% → 81.7% |
| 0.5.5 | SmolLM2-1.7B MLP down | 1 | 1 GiB | 17.938 → 17.661 | -1.56% | 82.4% → 83.7% |
| 0.5.5 | Qwen3 30B-A3B QKV | 1 | 128 MiB | 12.421 → 12.293 | -1.00% | 74.4% → 75.2% |
| 0.5.5 | Qwen3 30B-A3B QKV | 1 | 1 GiB | 12.200 → 11.987 | -1.74% | 75.7% → 77.1% |
| 0.5.5 | Qwen3.8-27B Attention output | 1 | 128 MiB | 31.497 → 28.174 | -10.56% | 87.9% → 98.3% |
| 0.5.5 | Qwen3.8-27B Attention output | 1 | 1 GiB | 30.870 → 30.087 | -2.55% | 89.7% → 92.0% |
| 0.5.5 | Llama 3.1 8B QKV | 1 | 128 MiB | 25.769 → 23.094 | -10.34% | 86.0% → 95.9% |
| 0.5.5 | Llama 3.1 8B QKV | 1 | 1 GiB | 25.230 → 24.715 | -2.04% | 87.8% → 89.6% |
| 0.5.5 | Qwen3 14B QKV | 1 | 128 MiB | 36.078 → 32.210 | -10.71% | 89.5% → 100.3% |
| 0.5.5 | Qwen3 14B QKV | 1 | 1 GiB | 35.402 → 35.000 | -1.14% | 91.2% → 92.3% |
| 0.5.5 | Gemma 3 12B text QKV | 1 | 128 MiB | 31.463 → 28.074 | -10.76% | 88.0% → 98.6% |
| 0.5.5 | Gemma 3 12B text QKV | 1 | 1 GiB | 30.796 → 30.011 | -2.56% | 89.9% → 92.3% |
| 0.5.5 | Qwen3.8-27B Full attention QKV | 1 | 128 MiB | 69.073 → 68.634 | -0.65% | 93.5% → 94.1% |
| 0.5.5 | Qwen3.8-27B Full attention QKV | 1 | 1 GiB | 67.963 → 67.514 | -0.65% | 95.0% → 95.6% |
| 0.5.5 | Phi-3.5 Mini merged gate/up | 1 | 128 MiB | 48.369 → 47.886 | -1.00% | 91.6% → 92.5% |
| 0.5.5 | Phi-3.5 Mini merged gate/up | 1 | 1 GiB | 47.567 → 47.098 | -0.99% | 93.1% → 94.1% |
| 0.5.5 | Qwen3.8-27B Linear attention QKVZ | 1 | 128 MiB | 78.311 → 77.801 | -0.63% | 94.2% → 94.9% |
| 0.5.5 | Qwen3.8-27B Linear attention QKVZ | 1 | 1 GiB | 77.227 → 76.739 | -0.63% | 95.6% → 96.2% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 1 | 128 MiB | 107.980 → 107.350 | -0.59% | 95.7% → 96.2% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 1 | 1 GiB | 107.028 → 106.331 | -0.59% | 96.5% → 97.2% |
| 0.5.5 | Qwen3.8-27B MLP gate/up | 1 | 128 MiB | 162.732 → 161.885 | -0.56% | 96.4% → 96.9% |
| 0.5.5 | Qwen3.8-27B MLP gate/up | 1 | 1 GiB | 160.711 → 159.896 | -0.51% | 97.6% → 98.1% |
| 0.5.5 | Qwen3 32B MLP gate/up | 1 | 128 MiB | 236.689 → 235.583 | -0.48% | 97.4% → 97.9% |
| 0.5.5 | Qwen3 32B MLP gate/up | 1 | 1 GiB | 234.861 → 233.823 | -0.46% | 98.2% → 98.6% |
| 0.5.5 | Qwen3 30B-A3B QKV | 2 | 128 MiB | 12.799 → 12.543 | -2.00% | 72.4% → 73.8% |
| 0.5.5 | Qwen3 30B-A3B QKV | 2 | 1 GiB | 12.562 → 12.211 | -2.83% | 73.7% → 75.8% |
| 0.5.5 | Qwen3.8-27B Attention output | 2 | 128 MiB | 32.145 → 31.994 | -0.53% | 86.2% → 86.6% |
| 0.5.5 | Qwen3.8-27B Attention output | 2 | 1 GiB | 31.600 → 31.405 | -0.58% | 87.7% → 88.3% |
| 0.5.5 | Llama 3.1 8B QKV | 2 | 128 MiB | 26.272 → 26.192 | -0.25% | 84.4% → 84.7% |
| 0.5.5 | Llama 3.1 8B QKV | 2 | 1 GiB | 25.788 → 25.677 | -0.40% | 86.0% → 86.4% |
| 0.5.5 | Qwen3 14B QKV | 2 | 128 MiB | 36.894 → 36.817 | -0.20% | 87.6% → 87.8% |
| 0.5.5 | Qwen3 14B QKV | 2 | 1 GiB | 36.375 → 36.221 | -0.42% | 88.9% → 89.3% |
| 0.5.5 | Gemma 3 12B text QKV | 2 | 128 MiB | 32.067 → 31.756 | -0.98% | 86.5% → 87.3% |
| 0.5.5 | Gemma 3 12B text QKV | 2 | 1 GiB | 31.506 → 31.192 | -0.99% | 88.0% → 88.9% |

## Catalog coverage

The catalog replaces the 17 affected timings with the 128 MiB results and carries forward the other 382 measurements. The hardware reference uses 640 GB/s and 383 TFLOP/s. The [fused reference](README.md) uses measured streaming bandwidth and a register loop with weight decoding and group scaling. The final column compares geometric mean layer times with the draft.

| FlyDSL | M | Cases | Median hardware | ≥85% hardware | Median fused | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1 | 19 | 94.2% | 15 | 95.2% | 15 | -25.13% |
| 0.4.1 | 2 | 19 | 90.3% | 14 | 91.3% | 15 | -22.75% |
| 0.4.1 | 3–16 | 190 | 91.8% | 150 | 92.9% | 150 | -23.12% |
| 0.4.1 | 32 | 19 | 89.8% | 11 | 90.8% | 12 | -31.62% |
| 0.4.1 | 64 | 19 | 84.0% | 7 | 85.1% | 10 | -35.14% |
| 0.4.1 | 128 | 19 | 49.6% | 0 | 90.5% | 13 | -33.67% |
| 0.4.1 | 256–8192 | 114 | 36.3% | 1 | 95.5% | 100 | -15.67% |
| 0.4.1 | All | 399 | 84.5% | 198 | 93.1% | 315 | -22.76% |
| 0.5.5 | 1 | 19 | 94.2% | 15 | 95.3% | 15 | -25.34% |
| 0.5.5 | 2 | 19 | 90.2% | 14 | 91.1% | 15 | -23.06% |
| 0.5.5 | 3–16 | 190 | 91.7% | 150 | 92.8% | 150 | -23.05% |
| 0.5.5 | 32 | 19 | 90.1% | 12 | 91.0% | 12 | -31.82% |
| 0.5.5 | 64 | 19 | 83.9% | 6 | 84.9% | 7 | -35.53% |
| 0.5.5 | 128 | 19 | 50.5% | 0 | 90.2% | 14 | -28.44% |
| 0.5.5 | 256–8192 | 114 | 35.9% | 1 | 94.8% | 101 | -13.19% |
| 0.5.5 | All | 399 | 84.4% | 198 | 92.8% | 314 | -21.86% |

The 128 MiB catalog still has 198 of 399 cases above 85% of hardware peak on each compiler. At M=2, Llama 3.1 8B QKV reaches 84.4% and 84.7% with the selected policy. With a 1 GiB rotation it reaches 86.2% and 86.4%. The initial choice crossed 85% at 128 MiB too, but lost time at 2 GiB, so we prioritized the larger working set.

Four projections at M=1 and five at M=2 remain below target in the catalog. At M=1, the [separate streaming probe](gfx1201-vllm-weight-stream.csv) took 11.79 µs to read the Qwen3 30B-A3B QKV weight and scale bytes and 17.48 µs for SmolLM2 down. The respective time budgets for 85% are 10.87 and 17.39 µs. The probe has its own reduction overhead, so it cannot establish a hard lower bound.

The large batches still have a substantial gap to peak FP8 throughput. At M=256–8192 the median is about 36% of the hardware roof and 95% of the fused reference. The latter includes the cost of unpacking and scaling in the inner loop.

## Register use and correctness

Each compiler produced 89 pairs of builds covering all 98 changed cases. Some M=2 and M=3 cases use the same compiled tile. VGPR use stayed at 58–59 per lane for four columns and 93–94 for eight. LDS allocations stayed at 80–320 and 144–432 bytes per block respectively. The new code used 17–18 SGPRs on 0.4.1 and 16–17 on 0.5.5. Neither compiler emitted spills, scratch accesses or private segment allocations.

All 1,008 paired graph checks across the two primary rotations matched the previous kernel bit for bit. Maximum sampled relative L2 error against FP32 was below 0.00224. Both compilers passed the exact alternating-column and output guard checks. The [shifted-diagonal test](check_ba.py) checked every K position with varying K16 scales, including partial waves, for 122 full outputs per compiler.

All 116 selected vLLM tests passed, including graph replay with fresh BF16 inputs at M=2, N=8192, K=3840. The dynamic full-graph check with the eager backend of `torch.compile` passed 94 calls. The Qwen3-4B smoke evaluation covered 252 layers on 16 samples and reproduced the prior negative log likelihood of 1.577625 and 68.16% top-1 accuracy.

The [next comparison](lds-words.md) packs WMMA scale reads in LDS. To reproduce this version from the next selector, apply the [reverse patch](lds-words-control.patch) in a separate copy of the backend’s `rdna4` directory first.

## Reproduce the measurements

Run `python fence_results.py --dot-stream` to check the archived samples and rebuild the three CSVs. For live measurements, use the matching vLLM checkout and a new absolute `run` directory for each FlyDSL version. Set `weights` to the [checkpoint directory](README.md#reproduce). The control patch restores the previous activation kernel in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/dot-stream-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --dot-stream
HIP_VISIBLE_DEVICES=0 python check_ba.py --dot-stream
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_reads.py --dot-stream "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Import the two output directories with `python fence_results.py --dot-stream --backend "$backend" --data "$run041" "$run055"`. This replaces the archived comparison. The measured environment used Python 3.13 and two R9700s.

For the [42-case confirmation](gfx1201-vllm-dot-stream-repeat.json.gz), repeat the two GPU timing commands with `--confirm-dot` in place of `--dot-stream`, using new output directories. The confirmation uses different seeds and the opposite capture order, with at least 1 GiB and 2 GiB of weights and scales. The archive stores both GPUs’ rows by FlyDSL version. Each row contains the 1 GiB samples and a nested `large` record with the 2 GiB samples.

Use `python fence_results.py --confirm-dot` to check those samples and regenerate the [confirmation CSV](gfx1201-vllm-dot-stream-repeat.csv). To import your own confirmation, append `--backend "$backend" --data "$repeat041" "$repeat055"` after importing the primary run.
