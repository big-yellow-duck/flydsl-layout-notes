# R9700 · Packed scale reads in 64-row WMMA tiles

[Per-shape results](gfx1201-vllm-lds-words.csv) · [399-case catalog](gfx1201-vllm-lds-words-isolated-catalog.csv) · [Hardware budgets](gfx1201-vllm-lds-words-isolated-budgets.csv) · [Graph samples and ISA counts](gfx1201-vllm-lds-words.json.gz) · [Previous selector](dot-stream.md)

Each column in the LDS panel already holds successive E4M3 scales in K order. Four bytes cover K64. A wave can read those bytes together and select byte 0, 1, 2 or 3 directly in `v_cvt_f32_fp8` as it walks the four K16 groups. The decoded scale still multiplies each FP32 WMMA contribution before accumulation. The weight pack, output scaling, K partitions and launch count stay the same.

The selector uses the existing BF16 schedules with separate activation conversion and 64-row tiles. The compiler chooses the read path from N, K and the tile configuration. There is no new tuning parameter.

* A 1×4 wave grid uses the word for the current four K16 steps. This applies to two-way global split-K with K ≥ 6144 and to K128 stages with 3072 ≤ K ≤ 8192 and either 5120 < N ≤ 12288 or N ≥ 24576.
* On the 2×2 grid at N=8192, each lane needs two columns. Packed reads follow the [pair scheduling rule](fence.md) for K128 stages. Each lane preloads both columns’ scale words at the start of the stage. The local two-way split-K tile with 6144 < N ≤ 7168 and K ≥ 3072 uses the same approach with K64 stages.
* Most of these tiles cover M=49–64. The wide and local split-K grids start at M=33. The [shape list](word_shapes.py) includes the neighboring schedules. The [screening log](../../../../../../../experiments/nvfp4-rdna4/README.md#reading-four-k16-scales-from-lds) explains the exclusions.

## Paired BF16 layer timings

Each R9700 ran 148 cases, including 44 unchanged controls. The graphs alternate two BF16 inputs and rotate at least 128 MiB or 1 GiB of packed weights and group scales. Capture order differs between cards and reverses for the larger rotation. After 12 or six warmup rounds respectively, 13 shuffled rounds each include a settling replay and three timed replays per version. We report the median of the two cards’ median paired time ratios. The table summarizes time changes by geometric mean. Negative changes mean faster runs.

| FlyDSL | Cases | Faster at 128 MiB | Both GPUs | Time | Faster at 1 GiB | Both GPUs | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Global split-K | 18/18 | 18/18 | -2.26% | 18/18 | 18/18 | -2.12% |
| 0.4.1 | Local split-K | 20/20 | 20/20 | -1.07% | 20/20 | 20/20 | -0.99% |
| 0.4.1 | Four column waves | 24/24 | 24/24 | -2.48% | 24/24 | 24/24 | -2.45% |
| 0.4.1 | Wide grid | 28/32 | 27/32 | -2.20% | 28/32 | 27/32 | -2.52% |
| 0.4.1 | Two by two | 10/10 | 10/10 | -2.86% | 10/10 | 10/10 | -3.06% |
| 0.4.1 | All changed | 100/104 | 99/104 | -2.12% | 100/104 | 99/104 | -2.19% |
| 0.4.1 | Changed catalog | 12/12 | 12/12 | -2.33% | 12/12 | 12/12 | -2.52% |
| 0.4.1 | Controls | 18/44 | 8/44 | +0.06% | 12/44 | 6/44 | +0.08% |
| 0.5.5 | Global split-K | 18/18 | 18/18 | -1.46% | 18/18 | 18/18 | -1.42% |
| 0.5.5 | Local split-K | 20/20 | 19/20 | -2.23% | 20/20 | 20/20 | -2.23% |
| 0.5.5 | Four column waves | 24/24 | 23/24 | -1.68% | 24/24 | 24/24 | -1.71% |
| 0.5.5 | Wide grid | 32/32 | 32/32 | -1.79% | 32/32 | 32/32 | -1.77% |
| 0.5.5 | Two by two | 10/10 | 10/10 | -1.23% | 10/10 | 10/10 | -1.43% |
| 0.5.5 | All changed | 104/104 | 102/104 | -1.74% | 104/104 | 104/104 | -1.75% |
| 0.5.5 | Changed catalog | 12/12 | 12/12 | -1.52% | 12/12 | 12/12 | -1.57% |
| 0.5.5 | Controls | 20/44 | 12/44 | +0.02% | 17/44 | 10/44 | +0.06% |

All 12 changed model cases improved on each GPU at both rotation sizes with both compilers. The five projections added after the initial sweeps covered 14 cases across the batch sizes. Their geometric mean time fell by 1.58% on 0.4.1 and 1.91% on 0.5.5 at 128 MiB.

Four of those 14 cases at N=30720, K=4096 slowed down on 0.4.1 at 128 MiB. The worst increase was 0.95% at M=64. At 1 GiB, M=64 improved slightly, while M=33, 48 and 49 were slower by up to 0.53%. M=33 at N=24576, K=3072 also lost 0.35% at 1 GiB. We kept the general wide-grid rule because the losses did not hold across compilers and rotations.

The [larger repeat](gfx1201-vllm-lds-words-repeat.csv) used 39 projections at M=64. All 39 improved on the two-card median at both 1 GiB and 2 GiB with both compilers. On 0.5.5 all 39 also improved on each GPU, saving 1.64% at both sizes. On 0.4.1 the average savings were 2.47% and 2.40%. One boundary case on GPU 0 at N=30720, K=4096 took 1.15% and 1.00% longer respectively. All 12 changed model projections improved on each card for both compilers at both sizes.

## Why the timing protocol matters

For the 12 changed model projections, we also timed the two selectors separately using the [catalog benchmark](sweep_layer.py). Each graph used the original catalog seeds and at least 128 MiB of weights. Three warmup rounds preceded 13 timed rounds of three graph replays. We reversed the order of the two implementations between cards. The catalog check compares per-implementation medians. The paired trials alternate the two graphs throughout measurement. The repeats use different inputs, a larger weight rotation and the opposite graph capture order.

The hardware percentages below are medians across the 12 changed projections. Each time change is a geometric mean across those projections.

| FlyDSL | Measurement | Faster | Time | Median hardware before | ≥85% before | Median hardware after | ≥85% after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Catalog protocol | 11/12 | -1.21% | 85.3% | 7/12 | 86.5% | 7/12 |
| 0.4.1 | Paired 128 MiB | 12/12 | -2.33% | 79.4% | 0/12 | 81.2% | 2/12 |
| 0.4.1 | Paired 1 GiB | 12/12 | -2.52% | 80.0% | 0/12 | 81.4% | 2/12 |
| 0.4.1 | Repeat 1 GiB | 12/12 | -2.52% | 79.0% | 0/12 | 80.5% | 2/12 |
| 0.4.1 | Repeat 2 GiB | 12/12 | -2.44% | 79.3% | 0/12 | 80.7% | 2/12 |
| 0.5.5 | Catalog protocol | 12/12 | -0.91% | 84.3% | 5/12 | 85.4% | 7/12 |
| 0.5.5 | Paired 128 MiB | 12/12 | -1.52% | 80.1% | 0/12 | 81.2% | 0/12 |
| 0.5.5 | Paired 1 GiB | 12/12 | -1.57% | 80.4% | 0/12 | 81.5% | 1/12 |
| 0.5.5 | Repeat 1 GiB | 12/12 | -1.49% | 79.5% | 1/12 | 80.6% | 2/12 |
| 0.5.5 | Repeat 2 GiB | 12/12 | -1.58% | 79.6% | 0/12 | 80.8% | 1/12 |

Across all 19 M=64 projections, the [short catalog check](gfx1201-vllm-lds-words-isolated.csv) gave 7 of 19 at or above 85% on 0.4.1 with both kernels. The median across all 19 went from 84.18% to 83.98%. On 0.5.5 the count rose from 5 to 7 and the median rose from 83.89% to 84.33%. Qwen3.8 attention output on 0.4.1 took 0.40% longer in this check. The same projection improved in both larger repeats.

The short and sustained runs also differ in absolute time for the unchanged kernel. During sustained replays we observed power near 300 W per GPU. These observations do not establish the cause of the difference. We use within-run comparisons to judge the change. The catalog below preserves the original short timing procedure for M=64.

## Changed model cases

The times are medians of the two per-card medians, so their ratios can differ slightly from the paired changes. Qwen3.8-27B uses checkpoint weights. The other projections use seeded NVFP4 weights at the model dimensions.

| FlyDSL | Projection | M | Rotation | Time (µs) | Paired change | Hardware roof |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Llama 3.1 8B MLP down | 64 | 128 MiB | 69.720 → 68.263 | -2.21% | 79.3% → 81.0% |
| 0.4.1 | Llama 3.1 8B MLP down | 64 | 1 GiB | 69.446 → 68.112 | -2.09% | 79.6% → 81.2% |
| 0.4.1 | Qwen3.8-27B Attention output | 64 | 128 MiB | 39.576 → 39.110 | -1.32% | 75.6% → 76.5% |
| 0.4.1 | Qwen3.8-27B Attention output | 64 | 1 GiB | 39.343 → 38.802 | -1.44% | 76.0% → 77.1% |
| 0.4.1 | Mistral NeMo MLP down | 64 | 128 MiB | 86.005 → 84.026 | -1.91% | 79.5% → 81.4% |
| 0.4.1 | Mistral NeMo MLP down | 64 | 1 GiB | 85.025 → 83.768 | -1.58% | 80.5% → 81.7% |
| 0.4.1 | Qwen3.8-27B MLP down | 64 | 128 MiB | 102.101 → 100.261 | -1.81% | 81.1% → 82.6% |
| 0.4.1 | Qwen3.8-27B MLP down | 64 | 1 GiB | 101.730 → 99.696 | -2.15% | 81.4% → 83.1% |
| 0.4.1 | Mistral Small 3.2 24B text MLP down | 64 | 128 MiB | 188.309 → 183.376 | -2.58% | 82.3% → 84.5% |
| 0.4.1 | Mistral Small 3.2 24B text MLP down | 64 | 1 GiB | 187.716 → 183.567 | -2.02% | 82.6% → 84.5% |
| 0.4.1 | Llama 3.1 8B QKV | 64 | 128 MiB | 32.908 → 32.563 | -1.27% | 73.4% → 74.2% |
| 0.4.1 | Llama 3.1 8B QKV | 64 | 1 GiB | 32.799 → 32.452 | -1.14% | 73.7% → 74.5% |
| 0.4.1 | Qwen3 14B QKV | 64 | 128 MiB | 47.113 → 46.431 | -0.59% | 73.7% → 74.8% |
| 0.4.1 | Qwen3 14B QKV | 64 | 1 GiB | 46.563 → 46.008 | -1.20% | 74.6% → 75.5% |
| 0.4.1 | Gemma 3 12B text QKV | 64 | 128 MiB | 41.119 → 39.844 | -3.06% | 73.1% → 75.4% |
| 0.4.1 | Gemma 3 12B text QKV | 64 | 1 GiB | 41.086 → 39.559 | -3.59% | 73.2% → 76.0% |
| 0.4.1 | Llama 3.3 70B MLP down | 64 | 128 MiB | 272.797 → 264.967 | -2.69% | 78.4% → 80.7% |
| 0.4.1 | Llama 3.3 70B MLP down | 64 | 1 GiB | 272.631 → 263.545 | -3.22% | 78.4% → 81.1% |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 64 | 128 MiB | 133.834 → 130.702 | -2.19% | 82.0% → 84.0% |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 64 | 1 GiB | 134.189 → 130.844 | -2.60% | 81.8% → 83.9% |
| 0.4.1 | Qwen3.8-27B MLP gate/up | 64 | 128 MiB | 201.156 → 193.320 | -3.67% | 81.9% → 85.2% |
| 0.4.1 | Qwen3.8-27B MLP gate/up | 64 | 1 GiB | 201.876 → 192.655 | -4.61% | 81.6% → 85.5% |
| 0.4.1 | Qwen3 32B MLP gate/up | 64 | 128 MiB | 293.178 → 279.324 | -4.62% | 82.5% → 86.5% |
| 0.4.1 | Qwen3 32B MLP gate/up | 64 | 1 GiB | 293.213 → 279.671 | -4.55% | 82.5% → 86.4% |
| 0.5.5 | Llama 3.1 8B MLP down | 64 | 128 MiB | 70.318 → 69.004 | -1.45% | 78.6% → 80.1% |
| 0.5.5 | Llama 3.1 8B MLP down | 64 | 1 GiB | 69.585 → 68.672 | -1.37% | 79.5% → 80.5% |
| 0.5.5 | Qwen3.8-27B Attention output | 64 | 128 MiB | 39.475 → 39.121 | -1.01% | 75.8% → 76.4% |
| 0.5.5 | Qwen3.8-27B Attention output | 64 | 1 GiB | 39.382 → 39.023 | -0.90% | 75.9% → 76.6% |
| 0.5.5 | Mistral NeMo MLP down | 64 | 128 MiB | 85.826 → 84.531 | -1.18% | 79.7% → 80.9% |
| 0.5.5 | Mistral NeMo MLP down | 64 | 1 GiB | 85.386 → 84.301 | -1.33% | 80.1% → 81.2% |
| 0.5.5 | Qwen3.8-27B MLP down | 64 | 128 MiB | 102.846 → 101.421 | -1.75% | 80.6% → 81.7% |
| 0.5.5 | Qwen3.8-27B MLP down | 64 | 1 GiB | 102.223 → 100.884 | -1.30% | 81.0% → 82.1% |
| 0.5.5 | Mistral Small 3.2 24B text MLP down | 64 | 128 MiB | 189.609 → 186.312 | -1.88% | 81.8% → 83.2% |
| 0.5.5 | Mistral Small 3.2 24B text MLP down | 64 | 1 GiB | 188.685 → 186.154 | -1.38% | 82.2% → 83.3% |
| 0.5.5 | Llama 3.1 8B QKV | 64 | 128 MiB | 32.740 → 32.460 | -0.86% | 73.8% → 74.5% |
| 0.5.5 | Llama 3.1 8B QKV | 64 | 1 GiB | 32.567 → 32.381 | -0.46% | 74.2% → 74.6% |
| 0.5.5 | Qwen3 14B QKV | 64 | 128 MiB | 46.204 → 45.488 | -1.86% | 75.1% → 76.3% |
| 0.5.5 | Qwen3 14B QKV | 64 | 1 GiB | 46.241 → 45.265 | -2.12% | 75.1% → 76.7% |
| 0.5.5 | Gemma 3 12B text QKV | 64 | 128 MiB | 40.085 → 39.439 | -1.30% | 75.0% → 76.2% |
| 0.5.5 | Gemma 3 12B text QKV | 64 | 1 GiB | 39.730 → 39.191 | -1.24% | 75.7% → 76.7% |
| 0.5.5 | Llama 3.3 70B MLP down | 64 | 128 MiB | 265.830 → 262.410 | -1.23% | 80.4% → 81.5% |
| 0.5.5 | Llama 3.3 70B MLP down | 64 | 1 GiB | 265.276 → 261.228 | -1.64% | 80.6% → 81.9% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 64 | 128 MiB | 133.622 → 131.997 | -1.40% | 82.2% → 83.2% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 64 | 1 GiB | 134.496 → 131.611 | -2.15% | 81.6% → 83.4% |
| 0.5.5 | Qwen3.8-27B MLP gate/up | 64 | 128 MiB | 200.366 → 195.916 | -1.86% | 82.2% → 84.1% |
| 0.5.5 | Qwen3.8-27B MLP gate/up | 64 | 1 GiB | 200.991 → 195.995 | -2.36% | 81.9% → 84.0% |
| 0.5.5 | Qwen3 32B MLP gate/up | 64 | 128 MiB | 291.894 → 284.621 | -2.43% | 82.8% → 84.9% |
| 0.5.5 | Qwen3 32B MLP gate/up | 64 | 1 GiB | 292.135 → 284.234 | -2.53% | 82.8% → 85.1% |

## Catalog coverage

We refreshed all 19 M=64 projections with the short catalog protocol and kept the other 380 measurements from the [previous catalog](dot-stream.md). The hardware roof uses 640 GB/s and 383 TFLOP/s. The [fused reference](README.md) uses measured streaming bandwidth and a register loop that includes decoding and group scaling. The last column compares geometric mean times with the draft.

| FlyDSL | M | Cases | Median hardware | ≥85% hardware | Median fused | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1 | 19 | 94.2% | 15 | 95.2% | 15 | -25.13% |
| 0.4.1 | 2 | 19 | 90.3% | 14 | 91.3% | 15 | -22.75% |
| 0.4.1 | 3–16 | 190 | 91.8% | 150 | 92.9% | 150 | -23.12% |
| 0.4.1 | 32 | 19 | 89.8% | 11 | 90.8% | 12 | -31.62% |
| 0.4.1 | 64 | 19 | 84.0% | 7 | 84.9% | 9 | -35.59% |
| 0.4.1 | 128 | 19 | 49.6% | 0 | 90.5% | 13 | -33.67% |
| 0.4.1 | 256–8192 | 114 | 36.3% | 1 | 95.5% | 100 | -15.67% |
| 0.4.1 | All | 399 | 84.5% | 198 | 93.1% | 314 | -22.79% |
| 0.5.5 | 1 | 19 | 94.2% | 15 | 95.3% | 15 | -25.34% |
| 0.5.5 | 2 | 19 | 90.2% | 14 | 91.1% | 15 | -23.06% |
| 0.5.5 | 3–16 | 190 | 91.7% | 150 | 92.8% | 150 | -23.05% |
| 0.5.5 | 32 | 19 | 90.1% | 12 | 91.0% | 12 | -31.82% |
| 0.5.5 | 64 | 19 | 84.3% | 7 | 85.3% | 10 | -35.89% |
| 0.5.5 | 128 | 19 | 50.5% | 0 | 90.2% | 14 | -28.44% |
| 0.5.5 | 256–8192 | 114 | 35.9% | 1 | 94.8% | 101 | -13.19% |
| 0.5.5 | All | 399 | 84.7% | 199 | 92.8% | 317 | -21.88% |

The previous catalog cleared 85% of the hardware roof on 198 of 399 cases on both compilers. This update reaches 198 on 0.4.1 and 199 on 0.5.5. The 85–95% target remains out of reach for many projections, especially narrow grids and large M. At M=128, median hardware utilization remains under 51% while median utilization of the fused reference exceeds 90%.

A separate [paired catalog](gfx1201-vllm-lds-words-catalog.csv) and [time budgets](gfx1201-vllm-lds-words-budgets.csv) substitute sustained 128 MiB times for the 12 changed projections. That yields 193 and 192 cases at 85% of the hardware roof. The previous kernel itself took 6.94% and 6.46% longer than its archived times on those projections under the sustained protocol. Under the short protocol it differed by only 0.14% and 0.03%. The two catalogs use different timing procedures at M=64 and should be compared with their respective controls.

## Register use and correctness

Both compilers produced 39 pairs of builds for the 104 changed cases. Each updated kernel uses byte selection on three of every four scalar scale conversions. The total conversion count stayed constant and there were no remaining byte loads from LDS. The baseline already combined some reads, so this does not imply a fourfold reduction in instructions.

Every workgroup used 16,896 bytes of LDS before and after. VGPR counts ranged from 124 to 154 on 0.4.1 and 138 to 226 on 0.5.5. The four-wave tiles without a scheduling fence went from 223 to 226 VGPRs on 0.5.5. Neither compiler emitted register spills, scratch operations or private segment allocations.

The [ISA audit](audit_cache.py) also checks alternating positive and negative columns, output guards and split-K counters. The [shifted diagonal](check_ba.py) assigns eight different scale values within each K128 panel to detect swaps between words or bytes. All 174 full outputs per compiler matched the reference exactly, covering every K position. A separate CPU check matched the selector to the intended BF16 routes over 35,136 shape combinations and kept the direct FP8 inputs on their original paths.

All 1,496 paired output checks across the main and confirmation runs matched the preceding implementation bit for bit. The largest sampled relative L2 error against FP32 was below 0.00178. All 117 selected vLLM tests passed, including the new M=33, N=28672, K=4096 case. Dynamic full-graph capture with the eager backend of `torch.compile` passed 23 calls. The 16-sample Qwen3-4B smoke test across 252 layers reproduced the prior negative log likelihood of 1.577625 and 68.16% top-1 accuracy.

The [next comparison](tall-words.md) extends packed scale reads to M=128. To repeat this earlier live run from that revision, apply [its control patch](tall-words-control.patch) in the rdna4 directory of a separate vLLM checkout first. Archived CSV regeneration needs no checkout changes.

## Reproduce the measurements

Run `python fence_results.py --lds-words` to check the archived samples and rebuild the three CSVs. For live measurements, use the matching vLLM checkout and a new absolute `run` directory for each FlyDSL version. Set `weights` to the [checkpoint directory](README.md#reproduce). The control patch restores the previous WMMA kernel in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/lds-words-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
python word_shapes.py
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --lds-words
HIP_VISIBLE_DEVICES=0 python check_ba.py --lds-words
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_reads.py --lds-words "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Import the two output directories with `python fence_results.py --lds-words --backend "$backend" --data "$run041" "$run055"`. This replaces the archived comparison. The measured environment used Python 3.13 and two R9700s.

For the [39-case confirmation](gfx1201-vllm-lds-words-repeat.json.gz), repeat the two GPU timing commands with `--confirm-words` in place of `--lds-words`, using new output directories. The confirmation uses different seeds and the opposite capture order, with at least 1 GiB and 2 GiB of weights and scales. The archive stores both GPUs’ rows by FlyDSL version. Each row contains the 1 GiB samples and a nested `large` record with the 2 GiB samples.

Use `python fence_results.py --confirm-words` to check those samples and regenerate the [confirmation CSV](gfx1201-vllm-lds-words-repeat.csv). To import your own confirmation, append `--backend "$backend" --data "$repeat041" "$repeat055"` after importing the primary run.

For the [separate catalog timing check](gfx1201-vllm-lds-words-isolated.csv), run `HIP_VISIBLE_DEVICES=$i python sweep_words.py --weights "$weights" --output "$run" --index "$i"` on each GPU after the paired trials. Import both directories with `python sweep_words.py --data "$run041" "$run055"`. Without arguments it checks the [raw timings](gfx1201-vllm-lds-words-isolated.json.gz) and rebuilds the per-card CSV, catalog and budgets.
