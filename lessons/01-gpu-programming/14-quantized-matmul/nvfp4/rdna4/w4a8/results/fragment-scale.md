# R9700 · Scale reads and register order in WMMA

[Graph timings](gfx1201-vllm-fragment-scale.csv) · [Full rerun](gfx1201-vllm-fragment-scale-full.csv) · [Incremental catalog](gfx1201-vllm-fragment-scale-catalog.csv) · [Time budgets](gfx1201-vllm-fragment-scale-full-budgets.csv) · [Samples and compiler metadata](gfx1201-vllm-fragment-scale.json.gz) · [Previous selector](short-reads.md)

A K64 stage contains four K16 groups. This pass changes how the standalone WMMA kernel reads their scales on one tile and how it schedules scaled accumulation on another. Each path preserves the packed layout, BF16 conversion, K traversal, split count and output type. The dispatch uses the existing tile parameters at compile time.

## Four group scales in one read

The 32×16 register tile assigns a column to a pair of lanes. Each lane already reads its own 32-bit half of every K16 weight group. The corresponding FP8 scales are adjacent in the repacked panel. We fetch the four bytes with one 32-bit buffer instruction and use one per K16 step. The weight reads and the cache hint stay the same.

This applies at M=17–32 and K=2048 with N=4608–12288 in steps of 64. On this path two waves split K locally. We tested 52 cases in that range, including every M for Qwen3 30B-A3B QKV.

## Reversing updates within a fragment

On the 64×64 tile with four column waves and two unrolled K64 stages, each WMMA fragment contributes eight independent FP32 values per lane. The compiler now sees the scale updates in the order 7 through 0 within each fragment. Each result still goes to its original slot and each slot accumulates the K16 products in the same order.

The selector uses this tile at M=49–64, N=14848–16896 in steps of 64 and K=3072–8192 when the standalone BF16 converter supplies the FP8 rows. The [grid](fragment_shapes.py) gives the precise K alignment for each conversion width. We tested 139 cases in this range, including all 16 row counts for Phi-3.5 Mini gate/up and Qwen3.8-27B linear attention QKVZ.

## Paired graph times

We repeated the [two working sets](short-reads.md#two-working-sets) on both R9700s with reversed graph capture order. Each graph covers the full BF16 layer and alternates two inputs. Each of 13 shuffled rounds uses a settling replay and three timed replays per version after 12 warmups for 128 MiB and six for 1 GiB. We take the median of paired time ratios within each GPU, then the median across GPUs. Time changes are geometric means across cases. Negative changes mean shorter layer time.

The 56 controls include adjacent widths, M just outside the selected ranges and K depths that use a different converter. The [experiment notes](../../../../../../../experiments/nvfp4-rdna4/README.md#scale-reads-and-wmma-register-order) cover other cache hints, earlier prefetch and the register orders we tried.

| FlyDSL | Cases | Faster at 128 MiB | Both GPUs | Time | Faster at 1 GiB | Both GPUs | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Scale reads | 52/52 | 52/52 | -2.09% | 52/52 | 52/52 | -2.15% |
| 0.4.1 | Fragment order | 133/139 | 104/139 | -0.48% | 136/139 | 125/139 | -0.48% |
| 0.4.1 | All changed | 185/191 | 156/191 | -0.92% | 188/191 | 177/191 | -0.94% |
| 0.4.1 | Changed catalog | 3/3 | 3/3 | -0.93% | 3/3 | 3/3 | -1.10% |
| 0.4.1 | Controls | 19/56 | 9/56 | +0.05% | 23/56 | 7/56 | +0.06% |
| 0.5.5 | Scale reads | 52/52 | 52/52 | -1.97% | 52/52 | 52/52 | -2.03% |
| 0.5.5 | Fragment order | 138/139 | 123/139 | -0.71% | 139/139 | 136/139 | -0.72% |
| 0.5.5 | All changed | 190/191 | 175/191 | -1.05% | 191/191 | 188/191 | -1.08% |
| 0.5.5 | Changed catalog | 3/3 | 3/3 | -1.40% | 3/3 | 3/3 | -1.18% |
| 0.5.5 | Controls | 36/56 | 21/56 | -0.06% | 36/56 | 21/56 | -0.05% |

All 52 cases with wider scale reads improved on both cards under both rotations and both compilers. For the fragment order change, 133–139 of 139 cases improved per comparison. The largest increase in paired time was 0.29% at M=49, N=15360 and K=7168 on 0.5.5 with the smaller rotation. Across the four comparisons the 90th percentile of absolute changes on the unchanged controls ranged from 0.28% to 0.42%.

All three affected catalog cases improved on both GPUs in every comparison. Their geometric mean time fell by 0.93–1.40%. The [incremental catalog](gfx1201-vllm-fragment-scale-catalog.csv) updates just those three entries per compiler in the [preceding catalog](gfx1201-vllm-short-reads-catalog.csv) with the 128 MiB paired measurements.

## Catalog projections

Each time is the median of the two per-card medians. The paired change can differ slightly from the ratio of those times. The hardware reference uses 640 GB/s and 383 TFLOP/s. Qwen3.8-27B uses checkpoint weights. The other projections use seeded NVFP4 weights at the model dimensions.

| FlyDSL | Projection | M | Rotation | Time (µs) | Paired change | Hardware roof |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Qwen3 30B-A3B QKV | 32 | 128 MiB | 15.10 → 14.80 | -1.95% | 65.8% → 67.1% |
| 0.4.1 | Qwen3 30B-A3B QKV | 32 | 1 GiB | 15.00 → 14.68 | -2.06% | 66.2% → 67.6% |
| 0.4.1 | Phi-3.5 Mini merged gate/up | 64 | 128 MiB | 61.83 → 61.31 | -0.70% | 77.8% → 78.5% |
| 0.4.1 | Phi-3.5 Mini merged gate/up | 64 | 1 GiB | 62.38 → 61.77 | -0.72% | 77.2% → 77.9% |
| 0.4.1 | Qwen3.8-27B Linear attention QKVZ | 64 | 128 MiB | 99.58 → 98.65 | -0.13% | 78.4% → 79.1% |
| 0.4.1 | Qwen3.8-27B Linear attention QKVZ | 64 | 1 GiB | 99.05 → 98.52 | -0.52% | 78.8% → 79.2% |
| 0.5.5 | Qwen3 30B-A3B QKV | 32 | 128 MiB | 14.83 → 14.54 | -1.94% | 67.0% → 68.3% |
| 0.5.5 | Qwen3 30B-A3B QKV | 32 | 1 GiB | 14.83 → 14.54 | -1.96% | 67.0% → 68.3% |
| 0.5.5 | Phi-3.5 Mini merged gate/up | 64 | 128 MiB | 62.55 → 62.43 | -0.85% | 76.9% → 77.1% |
| 0.5.5 | Phi-3.5 Mini merged gate/up | 64 | 1 GiB | 62.91 → 62.19 | -0.88% | 76.5% → 77.4% |
| 0.5.5 | Qwen3.8-27B Linear attention QKVZ | 64 | 128 MiB | 101.02 → 100.23 | -1.41% | 77.2% → 77.8% |
| 0.5.5 | Qwen3.8-27B Linear attention QKVZ | 64 | 1 GiB | 100.48 → 99.75 | -0.71% | 77.7% → 78.2% |

The following table compares the new kernel's absolute times across two measurement protocols. The paired test uses two cards, more warmup rounds and a settling replay before each sample. The full run visits each projection on one card with three warmup rounds. Use the paired ratios above for isolating the kernel change.


| FlyDSL | Projection | M | Paired test (µs) | Full run (µs) | 85% budget (µs) | Full run hardware |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Qwen3 30B-A3B QKV | 32 | 14.80 | 15.16 | 11.69 | 65.5% |
| 0.4.1 | Phi-3.5 Mini merged gate/up | 64 | 61.31 | 58.17 | 56.62 | 82.7% |
| 0.4.1 | Qwen3.8-27B Linear attention QKVZ | 64 | 98.65 | 92.43 | 91.80 | 84.4% |
| 0.5.5 | Qwen3 30B-A3B QKV | 32 | 14.54 | 15.09 | 11.69 | 65.8% |
| 0.5.5 | Phi-3.5 Mini merged gate/up | 64 | 62.43 | 58.01 | 56.62 | 83.0% |
| 0.5.5 | Qwen3.8-27B Linear attention QKVZ | 64 | 100.23 | 92.96 | 91.80 | 83.9% |

## Fresh run across 399 cases

This table uses the [full catalog rerun](gfx1201-vllm-fragment-scale-full.csv) on a single selector revision. It covers all 19 projections and 21 row counts per compiler with the [original protocol](peaks.md#fresh-run-across-all-19-projections). We split projections across GPUs and replayed the complete BF16 layer with a minimum weight rotation of 128 MiB. Three warmup rounds precede 13 measurements, with three replays through M=128 and one above it.

The fused reference uses measured bandwidth and a register-only loop that includes lookup and group scaling. See the [roofline definitions](README.md#roofline-definitions) and [hardware time budgets](peaks.md#distance-to-85). The comparison to the draft includes all previous optimizations and run-to-run differences.

| FlyDSL | M | Cases | Median hardware | ≥85% hardware | Median fused | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1–16 | 228 | 91.7% | 179 | 92.8% | 180 | -22.92% |
| 0.4.1 | 32 | 19 | 89.8% | 11 | 90.8% | 12 | -31.27% |
| 0.4.1 | 64 | 19 | 84.0% | 7 | 85.1% | 10 | -35.14% |
| 0.4.1 | 128 | 19 | 49.6% | 0 | 90.5% | 13 | -33.67% |
| 0.4.1 | 256–8192 | 114 | 36.3% | 1 | 95.5% | 100 | -15.67% |
| 0.4.1 | All | 399 | 84.5% | 198 | 93.0% | 315 | -22.54% |
| 0.5.5 | 1–16 | 228 | 91.6% | 179 | 92.7% | 180 | -22.87% |
| 0.5.5 | 32 | 19 | 90.1% | 12 | 91.0% | 12 | -31.39% |
| 0.5.5 | 64 | 19 | 83.9% | 6 | 84.9% | 7 | -35.53% |
| 0.5.5 | 128 | 19 | 50.5% | 0 | 90.2% | 14 | -28.44% |
| 0.5.5 | 256–8192 | 114 | 35.9% | 1 | 94.8% | 101 | -13.19% |
| 0.5.5 | All | 399 | 84.4% | 198 | 92.7% | 314 | -21.62% |

Both versions reached 85% of hardware peak on 198 cases. The [previous full run](peaks.md#fresh-run-across-all-19-projections) reached 193 and 191. The three projections affected by this pass remain below 85% on both compilers. The increased coverage reflects other cases. Compared with the [archived draft](gfx1201-vllm-mixed.csv), 399 cases were faster on 0.4.1 and 395 on 0.5.5.

### Where time is still going

* Through M=64, 197 of 266 cases clear 85% on each compiler. Qwen BA, DeepSeek KV-A, Qwen3 30B-A3B QKV and SmolLM2 down account for 56 of the 69 misses. At M=64, KV-A takes 13.43 µs on 0.4.1 and 13.28 µs on 0.5.5 against a 6.09 µs budget.
* At M=32 the Qwen3 30B-A3B QKV budget is 11.69 µs. The [contiguous read probe](gfx1201-vllm-weight-stream.csv) took 11.79 µs to fetch an equivalent volume of packed weights and scales. This probe has a different access pattern and includes a checksum, so its timing is only a comparison.
* Across the full catalog, 125 hardware targets are shorter than the time implied by our fastest register-only lookup and scaling loop at 146.73 TFLOP/s. Another 14 are below our measured graph dispatch time of 2.18 µs. That leaves 62 additional misses per compiler. These probes depend on the hardware and instruction mix.
* At M=8192, median throughput reaches 36.5% of hardware peak on both compilers and 97.4% and 98.2% of the fused reference, respectively. KV-A still reaches only 76.2% and 76.8%. This projection has the largest absolute gap to 85% of the fused reference on 0.5.5.

We repeated the first projection per GPU through M=16 with 32 warmup rounds. At M=9, DeepSeek KV-A went from 7.72 to 6.95 µs on 0.4.1 and 7.64 to 6.92 µs on 0.5.5. At M=2, SmolLM2 down went from 18.08 to 17.85 µs and 18.00 to 17.82 µs. The 24 additional measurements per compiler appear under `warm` in the full archive. All summary statistics retain the original three-warmup measurements.

## Paired recheck against the draft

For every M≥256 case slower than the archived draft time on either compiler, we captured both kernels in the same session on each GPU. Each comparison used identical inputs and packed weights, with the same seeds and rotation size as the full run. We tested both capture orders and shuffled replay order. After six warmup rounds we took 13 paired samples, with one settling replay before each timed replay. Each GPU column gives the median across the two capture orders of their median time changes. [Raw samples](gfx1201-vllm-fragment-scale-draft.json.gz) include the sampled relative errors for both versions.

The current selector uses the 128×64 tile with K128 stages for all four cases. Neither of the two WMMA changes in this pass applies to that tile.

| FlyDSL | Projection | M | Full run vs archived draft | GPU 0 paired | GPU 1 paired |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 512 | -5.12% | -8.26% | -8.18% |
| 0.4.1 | Qwen3.8-27B MLP down | 1024 | -2.40% | -4.00% | -3.92% |
| 0.4.1 | Qwen3.8-27B MLP down | 2048 | -6.23% | -3.65% | -3.65% |
| 0.4.1 | Gemma 3 12B text QKV | 2048 | -3.46% | -7.83% | -8.20% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 512 | +1.28% | -7.11% | -6.77% |
| 0.5.5 | Qwen3.8-27B MLP down | 1024 | +2.28% | -1.83% | -1.78% |
| 0.5.5 | Qwen3.8-27B MLP down | 2048 | +1.67% | -1.30% | -1.47% |
| 0.5.5 | Gemma 3 12B text QKV | 2048 | +1.26% | -6.52% | -6.78% |

All four apparent regressions on FlyDSL 0.5.5 disappeared when measured side by side. The current selector reduced time by 1.30–7.11% across the two GPUs on 0.5.5 and 3.65–8.26% on 0.4.1. Both capture orders favored the current selector on every GPU. All 32 output comparisons matched the draft bit for bit. The full sweep retains its original timings.

## Register usage and correctness

The assembly audit compared 49 pairs of kernels per compiler. On the register tile, 16 byte loads became four 32-bit loads in each compiled kernel. The 32 existing word loads were unchanged. VGPR use per lane fell from 96 to 92 on 0.4.1 and from 107 to 101 on 0.5.5. The four-column-wave tile kept the same register count, 128 on 0.4.1 and 129–130 on 0.5.5. Both changes left LDS sizes unchanged.

The fraction of FP32 multiply-accumulates issued in pairs on the four-column-wave tile rose from 94.9% to 96.6% on 0.5.5 and fell from 96.2% to 95.2% on 0.4.1. These static counts cover all copies of the loop in the assembly. They do not explain the performance change on their own.

All 155 dynamic full-graph calls through `torch.compile` with the eager backend produced the expected results. The Qwen3-4B smoke test reproduced the preceding run's negative log likelihood of 1.577625 and top-1 accuracy of 68.16% across 16 samples.

All 1,976 paired checks matched the previous output bit for bit. The maximum sampled relative L2 error against FP32 accumulation was below 0.00180 in the paired runs and below 0.00205 in the full catalog.

The signed-input check exercised all 399 cases per compiler and compared every output with the exact expected value. Each compiler emitted 218 kernels across these calls, including 104 standalone WMMA, 34 short WMMA, 78 activation or dot and two overlapped prefill kernels. Neither the catalog audit nor the 49 paired builds per compiler showed any VGPR or SGPR spills, scratch instructions or private segment allocation. Peak VGPR usage was 249 on 0.4.1 and 250 on 0.5.5. All 114 selected vLLM tests passed.

The [next comparison](halves.md) changes two short WMMA paths. To reproduce this version from the next selector, apply the [reverse patch](halves-control.patch) in a separate copy of the backend’s `rdna4` directory first.

## Reproduce the measurements

Run `python fence_results.py --fragment` to check the archived samples and rebuild the three CSVs. For live measurements, use the matching vLLM checkout and a new absolute `run` directory for each FlyDSL version. Set `weights` to the [checkpoint directory](README.md#reproduce). The control patch restores the previous WMMA kernel in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/fragment-scale-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --fragment
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_reads.py --fragment "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Import the two output directories with `python fence_results.py --fragment --backend "$backend" --data "$run041" "$run055"`. This replaces the archived comparison. The measured environment used Python 3.13 and two R9700s.

For the [full run archive](gfx1201-vllm-fragment-scale-full.json.gz), repeat the [catalog timing and ISA commands](peaks.md#verification-and-reproduction) with the latest checkout. Run `sweep_layer.py` in a fresh directory before `sweep_layer.py --warm-small` and `sweep_isa.py` for each compiler. Import those two directories with `python sweep_report.py --fragment --backend "$backend" --data "$fresh041" "$fresh055"`. Run `python sweep_report.py --fragment` to rebuild the full catalog and time budgets from the archive.

To reproduce the [prefill recheck](replay_draft.py), use a separate `run` directory per compiler with the same `PYTHONPATH` setup. This comparison uses the draft's dynamic FP8 conversion and WMMA schedule. The script selects the union of prefill cases slower than the archived draft on either compiler from the full CSV.

```bash
mkdir -p "$run/draft"
for name in __init__ config wmma; do
    git -C "$vllm" show "10a409cac6:vllm/model_executor/kernels/linear/nvfp4/rdna4/$name.py" > "$run/draft/$name.py"
done
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python replay_draft.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```
