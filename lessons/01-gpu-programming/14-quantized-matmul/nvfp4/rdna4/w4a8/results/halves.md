# R9700 · Short BA and two-row KV-A

[Paired timings](gfx1201-vllm-halves.csv) · [399-case catalog](gfx1201-vllm-halves-catalog.csv) · [Hardware budgets](gfx1201-vllm-halves-budgets.csv) · [Samples and compiler metadata](gfx1201-vllm-halves.json.gz) · [Previous full run](fragment-scale.md)

## Giving each half-wave different rows

Qwen3.8-27B’s linear attention BA projection has N=96 and K=5120. From M=11 through 40, six workgroups per eight input rows each project 16 columns. Within a workgroup, 20 waves split K. Each wave produces a partial sum, which the kernel writes to LDS before the final reduction.

An FP8 WMMA produces 16 rows. The earlier eight-row path placed the useful results in rows 0–7. Both half-waves accumulated eight slots per lane, even though rows 8–15 were discarded. The new kernel maps the first four inputs to WMMA rows 0–3 and the next four to rows 8–11. Each half-wave now accumulates four useful slots per lane. The two half-waves write adjacent groups of four rows to LDS.

This cuts the FP32 partials from 20 × 16 × 16 to 20 × 8 × 16. Storing each wave’s maximum as BF16 saves another 320 bytes, bringing LDS from 21,184 to 10,624 bytes per workgroup. The wave finds the maximum in FP32 and this value is always a BF16 input magnitude. We also use ordinary 128-bit BF16 loads and stream the packed weights with hint 1. Scales retain hint 6.

## Two-row KV-A

For K=7168, M=2 and N=528–2048 divisible by 16, the selector uses two rows and 16 columns per workgroup. Each lane receives 56 BF16 values. After clearing the sign bits, we compare both magnitudes in each 32-bit word with packed unsigned maxima and expand the winning value to FP32. This reuses the [packed reduction](packed-max.md) without changing which lanes handle each K16 group.

Both paths keep the existing weight layout, token scaling floor and WMMA accumulation order. They add no configuration fields or kernel launches.

## Paired layer timings

The [screening trials](../../../../../../../experiments/nvfp4-rdna4/README.md#using-both-half-waves-in-the-eight-row-ba-kernel) cover the half-wave mapping, activation reads, peak reduction, weight hints and dot crossover. The final comparison runs the complete BF16 layer on both R9700s. It covers every BA row count from 11 through 40, 26 widths of the two-row tile, and 50 unchanged controls. The [test grid](halves_shapes.py) lists each case.

Each graph alternates two input buffers. We measure rotations of at least 128 MiB and 1 GiB with opposite capture orders. After 12 warmup rounds for the smaller rotation and six for the larger, each of 13 shuffled rounds includes one settling replay and three timed replays for each version. We take the median paired ratio on each card, then the median across cards. Time changes below use geometric means across shapes. Negative changes mean lower latency.

| FlyDSL | Cases | Faster at 128 MiB | Both GPUs | Time | Faster at 1 GiB | Both GPUs | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | BA | 30/30 | 30/30 | -8.96% | 30/30 | 30/30 | -5.03% |
| 0.4.1 | Two-row | 25/26 | 25/26 | -0.86% | 25/26 | 23/26 | -0.85% |
| 0.4.1 | All changed | 55/56 | 55/56 | -5.28% | 55/56 | 53/56 | -3.11% |
| 0.4.1 | Changed catalog | 5/5 | 5/5 | -8.05% | 5/5 | 5/5 | -4.51% |
| 0.4.1 | Controls | 26/50 | 14/50 | -0.05% | 28/50 | 17/50 | -0.05% |
| 0.5.5 | BA | 30/30 | 30/30 | -10.09% | 30/30 | 30/30 | -6.08% |
| 0.5.5 | Two-row | 26/26 | 26/26 | -2.12% | 26/26 | 26/26 | -2.16% |
| 0.5.5 | All changed | 56/56 | 56/56 | -6.47% | 56/56 | 56/56 | -4.28% |
| 0.5.5 | Changed catalog | 5/5 | 5/5 | -8.30% | 5/5 | 5/5 | -4.78% |
| 0.5.5 | Controls | 31/50 | 19/50 | -0.07% | 33/50 | 23/50 | -0.07% |

All 30 BA sizes ran faster on both cards with both rotations on both compilers. At 128 MiB, time dropped by 8.96% on 0.4.1 and 10.09% on 0.5.5. At 1 GiB the savings were 5.03% and 6.08%. The smaller rotation gives an optimistic estimate of the gain with a larger working set.

We kept dot through M=10. Moving M=8 to WMMA gave opposite results on the two GPUs at 128 MiB. With 1 GiB of weights, both cards favored dot at M=8, 9 and 10 on both compilers. The last WMMA size with this mapping stays at M=40. At M=41, six column groups times six row groups would require 36 workgroups, while the existing 16-row tile needs 18.

The two-row change improved all 26 timed widths on 0.5.5 and 25 on 0.4.1. The exception was N=704 on 0.4.1. GPU 0 saved 0.21% and 0.16%, while GPU 1 took 0.44% and 0.53% longer for the small and large rotations respectively. The combined increases of 0.11% and 0.19% were below the 90th percentile of absolute changes on unchanged controls, 0.57% and 0.58% respectively. On 0.5.5 the same width ran at least 1.74% faster on each card.

Across just the five affected model cases, mean time fell 8.05% on 0.4.1 and 8.30% on 0.5.5 at 128 MiB. At 1 GiB the savings were 4.51% and 4.78%.

## Model shapes

Each timing is the median of the two per-card medians. The percentage change uses the paired rounds, so it may differ slightly from the ratio of the displayed times. Qwen3.8-27B uses checkpoint weights. The standalone DeepSeek projection uses seeded weights at the model dimensions.

| FlyDSL | Projection | M | Rotation | Time (µs) | Paired change | Hardware roof |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 2 | 128 MiB | 6.669 → 6.603 | -0.96% | 55.1% → 55.7% |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 2 | 1 GiB | 6.606 → 6.539 | -1.02% | 55.7% → 56.2% |
| 0.4.1 | Qwen3.8-27B Linear attention BA | 12 | 128 MiB | 4.141 → 3.741 | -9.66% | 15.2% → 16.8% |
| 0.4.1 | Qwen3.8-27B Linear attention BA | 12 | 1 GiB | 4.118 → 3.898 | -5.33% | 15.2% → 16.1% |
| 0.4.1 | Qwen3.8-27B Linear attention BA | 13 | 128 MiB | 4.176 → 3.751 | -10.17% | 15.4% → 17.2% |
| 0.4.1 | Qwen3.8-27B Linear attention BA | 13 | 1 GiB | 4.137 → 3.898 | -5.78% | 15.6% → 16.5% |
| 0.4.1 | Qwen3.8-27B Linear attention BA | 16 | 128 MiB | 4.172 → 3.755 | -9.94% | 16.6% → 18.4% |
| 0.4.1 | Qwen3.8-27B Linear attention BA | 16 | 1 GiB | 4.144 → 3.919 | -5.43% | 16.7% → 17.7% |
| 0.4.1 | Qwen3.8-27B Linear attention BA | 32 | 128 MiB | 4.316 → 3.918 | -9.21% | 22.1% → 24.3% |
| 0.4.1 | Qwen3.8-27B Linear attention BA | 32 | 1 GiB | 4.293 → 4.081 | -4.93% | 22.2% → 23.4% |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 2 | 128 MiB | 6.600 → 6.542 | -0.88% | 55.7% → 56.2% |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 2 | 1 GiB | 6.516 → 6.463 | -0.81% | 56.4% → 56.9% |
| 0.5.5 | Qwen3.8-27B Linear attention BA | 12 | 128 MiB | 4.116 → 3.707 | -9.95% | 15.2% → 16.9% |
| 0.5.5 | Qwen3.8-27B Linear attention BA | 12 | 1 GiB | 4.091 → 3.853 | -5.81% | 15.3% → 16.3% |
| 0.5.5 | Qwen3.8-27B Linear attention BA | 13 | 128 MiB | 4.145 → 3.717 | -10.26% | 15.5% → 17.3% |
| 0.5.5 | Qwen3.8-27B Linear attention BA | 13 | 1 GiB | 4.116 → 3.861 | -6.19% | 15.6% → 16.7% |
| 0.5.5 | Qwen3.8-27B Linear attention BA | 16 | 128 MiB | 4.153 → 3.739 | -9.96% | 16.7% → 18.5% |
| 0.5.5 | Qwen3.8-27B Linear attention BA | 16 | 1 GiB | 4.123 → 3.912 | -5.12% | 16.8% → 17.7% |
| 0.5.5 | Qwen3.8-27B Linear attention BA | 32 | 128 MiB | 4.308 → 3.873 | -10.07% | 22.1% → 24.6% |
| 0.5.5 | Qwen3.8-27B Linear attention BA | 32 | 1 GiB | 4.280 → 4.029 | -5.86% | 22.3% → 23.7% |

## Impact across the catalog

The [updated catalog](gfx1201-vllm-halves-catalog.csv) uses the paired 128 MiB times for the five changed cases per compiler and keeps the other 394 measurements from the [last full sweep](gfx1201-vllm-fragment-scale-full.csv). The hardware reference uses 640 GB/s and 383 TFLOP/s. The fused reference uses the measured bandwidth and the register-only loop with lookup and group scaling. The time column compares the complete selector with the archived draft across all tuning passes.

| FlyDSL | M | Cases | Median hardware | ≥85% hardware | Median fused | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1–16 | 228 | 91.7% | 179 | 92.8% | 180 | -23.07% |
| 0.4.1 | 32 | 19 | 89.8% | 11 | 90.8% | 12 | -31.62% |
| 0.4.1 | 64 | 19 | 84.0% | 7 | 85.1% | 10 | -35.14% |
| 0.4.1 | 128 | 19 | 49.6% | 0 | 90.5% | 13 | -33.67% |
| 0.4.1 | 256–8192 | 114 | 36.3% | 1 | 95.5% | 100 | -15.67% |
| 0.4.1 | All | 399 | 84.5% | 198 | 93.0% | 315 | -22.65% |
| 0.5.5 | 1–16 | 228 | 91.6% | 179 | 92.7% | 180 | -23.03% |
| 0.5.5 | 32 | 19 | 90.1% | 12 | 91.0% | 12 | -31.82% |
| 0.5.5 | 64 | 19 | 83.9% | 6 | 84.9% | 7 | -35.53% |
| 0.5.5 | 128 | 19 | 50.5% | 0 | 90.2% | 14 | -28.44% |
| 0.5.5 | 256–8192 | 114 | 35.9% | 1 | 94.8% | 101 | -13.19% |
| 0.5.5 | All | 399 | 84.4% | 198 | 92.7% | 314 | -21.73% |

The five affected cases remain below 85% of hardware peak, so the coverage count is unchanged. The BA timings at M=12–32 would have to fall to 0.738–1.122 µs to reach 85%. Even the [graph dispatch probe](launch.json) took 2.181 µs per node. For KV-A at M=2, the 85% target is 4.326 µs. The [contiguous read probe](gfx1201-vllm-weight-stream.csv) took 6.077 µs for the same weight and scale byte count. These measurements help explain why reducing the time of a single kernel yields limited progress toward peak throughput on the smallest projections. The probes have their own overhead and do not establish hard limits.

## Register use and correctness

The assembly check covers all 96 widths of the two-row path and the BA tile at every M from 11 through 40. For each compiler it compares 97 pairs of builds. There were no VGPR or SGPR spills, scratch loads or stores, or private segment allocations.

| Tile | VGPRs per lane on 0.4.1 | VGPRs per lane on 0.5.5 | LDS bytes per block |
| --- | ---: | ---: | ---: |
| Eight rows, BA | 102 → 104 | 102 → 105 | 21,184 → 10,624 |
| Two rows, N=528–640 | 99 → 102 | 101 → 100 | 8,320 → 8,320 |
| Two rows, N=656–2048 | 97 → 88 | 97 → 76 | 8,320 → 8,320 |

All 848 paired graph comparisons matched the previous kernel bit for bit. Maximum sampled relative L2 error against FP32 accumulation was below 0.00213. Alternating signed columns produced the exact expected output and guards remained intact. Moving the largest magnitude to the first or last element of each wave’s K partition produced 1,576 additional exact comparisons per compiler. The [shifted diagonal test](check_ba.py) swept every K position for each of the 56 changed timing cases and checked 1,845 complete outputs per compiler against independently quantized inputs.

The vLLM checks passed 115 selected tests, including graph replay with a fresh two-row BF16 input at N=1040. All 79 dynamic full-graph calls using the eager backend of `torch.compile` passed. The 16-sample Qwen3-4B evaluation reproduced the previous negative log likelihood of 1.577625 and top-1 accuracy of 68.16%.

The [next comparison](dot-stream.md) changes reads in the dot kernel. To reproduce this version from the next selector, apply the [reverse patch](dot-stream-control.patch) in a separate copy of the backend’s `rdna4` directory first.

## Reproduce the measurements

Run `python fence_results.py --halves` to check the archived samples and rebuild the three CSVs. For live measurements, use the matching vLLM checkout and a new absolute `run` directory for each FlyDSL version. Set `weights` to the [checkpoint directory](README.md#reproduce). The control patch restores the previous activation kernel in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/halves-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --halves
HIP_VISIBLE_DEVICES=0 python check_ba.py --halves
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_reads.py --halves "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Import the two output directories with `python fence_results.py --halves --backend "$backend" --data "$run041" "$run055"`. This replaces the archived comparison. The measured environment used Python 3.13 and two R9700s.
