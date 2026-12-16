# R9700 · BF16 maxima in LDS

[Paired layer times](gfx1201-vllm-peaks.csv) · [399-case rerun](gfx1201-vllm-peaks-full.csv) · [Time budgets](gfx1201-vllm-peaks-full-budgets.csv) · [Samples and ISA metadata](gfx1201-vllm-peaks.json.gz) · [Previous selector](fused-fence.md)

The fused BF16 kernel needs one FP8 scale per token. Each wave computes the largest magnitude in its K slice, then shares that maximum with all other waves in the workgroup. Since the largest magnitude of finite BF16 inputs is exactly representable as BF16, the kernel can store it in two bytes. The conversion back to FP32 happens before applying the scaling floor and dividing by 448.

## Pairing neighboring waves

In the original layout, one FP32 word holds one wave's maximum for one row. The new layout puts the maxima for a row together at indices `row * waves + wave`. Waves 2i and 2i+1 share one word. Each wave writes its own 16-bit slot. After the existing barrier, a lane reads one 32-bit word per pair and uses the packed unsigned maximum reduction. Positive BF16 bit patterns have the same order as their numerical values.

The selector already uses these tiles at K=7168. Both have an even number of waves. They keep their original input reads, FP8 conversion, weight lookup, dot products, scale accumulation and launch counts.

| M | N in steps of 32 | Tile rows | Waves | Words read per row per lane | Total LDS per workgroup |
| --- | --- | ---: | ---: | ---: | ---: |
| 5–8 | 544–640 | 8 | 16 | 16 → 8 | 33,344 → 33,088 bytes |
| 9–16 | 320–1024 | 16 | 28 | 28 → 14 | 59,200 → 58,304 bytes |

The [screens](../../../../../../../experiments/nvfp4-rdna4/README.md#bf16-maxima-in-lds-for-fused-wmma) also tested interleaving wave pairs across rows, writes from both half-waves, early tensor-scale reads and alternative input conversions. In the wider K=7168 tile at N=1536–2048 the selector uses 14 waves. It keeps the existing layout.

## Paired graph measurements

We captured the complete BF16 layer with the [same protocol](fence.md#paired-graph-measurements) on both R9700s. The graph alternates two BF16 inputs and rotates through at least 128 MiB of weights and scales. For each shape, use the median of the paired time ratios from 13 rounds per GPU, then the median across GPUs. Group changes are geometric means. Negative changes indicate shorter times. The hardware roof uses 640 GB/s and 383 TFLOP/s. The fused roof uses each GPU's measured bandwidth and register-only throughput including lookup and scaling.

| FlyDSL | Grid | Faster | Faster on both cards | Layer time | Median hardware | Median fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Eight rows | 16/16 | 16/16 | -0.64% | 57.1% → 57.5% | 57.7% → 58.2% |
| 0.4.1 | 16 rows | 128/128 | 128/128 | -1.52% | 57.6% → 58.4% | 58.3% → 59.1% |
| 0.4.1 | All changed | 144/144 | 144/144 | -1.42% | 57.5% → 58.2% | 58.1% → 58.8% |
| 0.4.1 | Changed catalog cases | 8/8 | 8/8 | -1.05% | 54.9% → 55.9% | 55.5% → 56.6% |
| 0.4.1 | Controls | 66/113 | 37/113 | -0.04% | 56.9% → 57.1% | 57.6% → 57.7% |
| 0.5.5 | Eight rows | 16/16 | 12/16 | -0.50% | 57.7% → 58.0% | 58.4% → 58.6% |
| 0.5.5 | 16 rows | 128/128 | 127/128 | -1.18% | 57.9% → 59.0% | 58.6% → 59.6% |
| 0.5.5 | All changed | 144/144 | 139/144 | -1.10% | 57.9% → 58.7% | 58.6% → 59.4% |
| 0.5.5 | Changed catalog cases | 8/8 | 5/8 | -0.83% | 55.7% → 56.8% | 56.3% → 57.4% |
| 0.5.5 | Controls | 44/113 | 18/113 | +0.10% | 58.3% → 57.9% | 58.9% → 58.5% |

All 144 changed shapes ran faster when combining both GPUs. On 0.5.5, five showed a slight slowdown on one GPU, at most 0.29%. The 113 controls moved by −0.04% and +0.10% on 0.4.1 and 0.5.5 respectively. Small individual differences, especially for eight rows, are close to that variation.

[Interleaving wave pairs across rows](gfx1201-vllm-peaks-interleaved.json.gz) saved more time on 0.4.1, averaging 1.90% across 144 shapes. On 0.5.5 it saved 1.08% overall but lost 14 comparisons, with a worst slowdown of 0.63%. Keeping each row contiguous gave more consistent results and reused the existing packed maximum reduction directly.

## DeepSeek-V3 standalone KV-A

This projection has N=576, K=7168. Each time is the median of the two GPU medians. The change uses paired rounds and can differ slightly from the ratio of the displayed times.

| M | N | K | 0.4.1 time (µs) | Change | 0.5.5 time (µs) | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 576 | 7168 | 6.88 → 6.69 | -0.52% | 6.80 → 6.57 | -0.27% |
| 6 | 576 | 7168 | 6.62 → 6.58 | -0.56% | 6.62 → 6.60 | -0.33% |
| 7 | 576 | 7168 | 6.65 → 6.61 | -0.66% | 6.66 → 6.65 | -0.21% |
| 8 | 576 | 7168 | 6.70 → 6.65 | -0.73% | 6.70 → 6.68 | -0.29% |
| 9 | 576 | 7168 | 7.09 → 7.01 | -1.35% | 7.09 → 6.99 | -1.40% |
| 12 | 576 | 7168 | 7.15 → 7.04 | -1.57% | 7.07 → 6.95 | -1.63% |
| 13 | 576 | 7168 | 7.19 → 7.07 | -1.64% | 7.09 → 6.98 | -1.58% |
| 16 | 576 | 7168 | 7.32 → 7.22 | -1.40% | 7.19 → 7.13 | -0.91% |

## Fresh run across all 19 projections

[All 798 layer measurements](gfx1201-vllm-peaks-full.csv) · [Time budgets](gfx1201-vllm-peaks-full-budgets.csv) · [Graph samples, schedules and source hashes](gfx1201-vllm-peaks-full.json.gz)

Both compiler versions ran all 399 cases using the same selector. We split projections between GPUs and timed each case on one GPU using the [original protocol](README.md). Graphs ran three warmup rounds followed by 13 timed rounds. The last output of each graph was checked for finite values and sampled against FP32 accumulation. The [draft run](gfx1201-vllm-mixed.csv) used the same shape catalog, compilers and input seeds. Time vs draft combines all tuning changes and run-to-run variation. Each shape has equal weight in the geometric mean.

The [incremental catalog](gfx1201-vllm-peaks-catalog.csv) keeps 391 earlier measurements and replaces only the eight KV-A cases from the paired comparison. That comparison isolates this change. The full run below measures current coverage.

| FlyDSL | M | Cases | Time vs draft | Median hardware | Median fused | ≥85% hardware | ≥85% fused | ≥95% fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1–8 | 152 | -22.38% | 90.4% | 91.5% | 118 | 120 | 43 |
| 0.4.1 | 9–16 | 76 | -20.78% | 89.9% | 91.0% | 56 | 60 | 11 |
| 0.4.1 | 32 | 19 | -31.24% | 89.7% | 90.7% | 11 | 13 | 2 |
| 0.4.1 | 64 | 19 | -35.32% | 84.5% | 85.5% | 7 | 10 | 0 |
| 0.4.1 | 128 | 19 | -34.07% | 49.7% | 90.3% | 0 | 13 | 5 |
| 0.4.1 | 256–8192 | 114 | -16.13% | 36.4% | 95.8% | 1 | 101 | 69 |
| 0.4.1 | All | 399 | -22.08% | 84.6% | 92.4% | 193 | 317 | 130 |
| 0.5.5 | 1–8 | 152 | -22.62% | 90.5% | 91.6% | 117 | 120 | 43 |
| 0.5.5 | 9–16 | 76 | -20.92% | 90.2% | 91.2% | 55 | 59 | 11 |
| 0.5.5 | 32 | 19 | -31.36% | 90.0% | 91.0% | 12 | 13 | 1 |
| 0.5.5 | 64 | 19 | -35.83% | 84.4% | 85.4% | 6 | 10 | 0 |
| 0.5.5 | 128 | 19 | -29.80% | 51.3% | 93.6% | 0 | 14 | 8 |
| 0.5.5 | 256–8192 | 114 | -14.97% | 36.6% | 96.8% | 1 | 102 | 75 |
| 0.5.5 | All | 399 | -21.70% | 84.4% | 92.7% | 191 | 318 | 138 |

All 399 layer medians on each compiler were faster than the archived draft. The smallest reductions were 1.40% on 0.4.1 and 1.48% on 0.5.5. At M=8192, the hardware medians were 36.6% and 37.1% and the fused medians were 97.9% and 99.1%, respectively.

### Sensitivity to warmup

SmolLM2 down at M=2 showed two distinct timings within a single graph capture. On 0.4.1 the first 11 samples took about 26 µs while the last took 18.14 µs. On 0.5.5 the transition happened earlier. We repeated the first projection on each GPU through M=16 with 32 warmup rounds and the same weights, seeds and schedules.

| Projection | M | 0.4.1 with 3 → 32 warmups | 0.5.5 with 3 → 32 warmups |
| --- | ---: | ---: | ---: |
| SmolLM2 down | 2 | 26.31 → 17.81 µs | 18.03 → 17.84 µs |
| DeepSeek KV-A | 9 | 7.67 → 6.95 µs | 7.61 → 6.92 µs |

All 13 measurements for SmolLM2 down at M=2 fell between 17.78 and 18.01 µs on each compiler in the repeat. The original sweep is preserved in the table and CSV. The 24 repeat cases per compiler appear separately under `warm` in the full archive.

## Distance to 85%

At M=16 on FlyDSL 0.5.5, DeepSeek KV-A takes 7.14 µs in the fresh run and 7.13 µs in the paired comparison. Its budget for 85% of peak is 4.72 µs. At M=64, the fresh medians across projections reach 84.5% on 0.4.1 and 84.4% on 0.5.5, up from 79.6% and 79.7% in the incremental catalog. The LDS change only affects M=5–16. Differences at M=64 reflect differences between runs.

Of the 399 [hardware budgets](gfx1201-vllm-peaks-full-budgets.csv), 125 are shorter than the [register-only loop with lookup and scaling](fence.md#distance-to-85) and 14 fall below the measured graph dispatch time. These measurements depend on the instruction mix and machine. Another 67 cases on 0.4.1 and 69 on 0.5.5 missed 85%.

## What fits in the time budget?

We also timed a kernel that reads one contiguous buffer with the same logical byte count as the packed weights and scales. The kernel returns one checksum per block. It omits activations, quantization, lookup and projection. This provides a measured comparison for small transfers. The checksum work and the different access pattern mean it cannot establish a lower bound.

[All 19 projections and time budgets](gfx1201-vllm-weight-stream.csv) · [Per-card samples](gfx1201-vllm-weight-stream.json.gz)

| Projection at M=16 | Read GB/s | Read µs | 85% budget µs | BF16 layer µs on 0.5.5 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B BA | 101 | 2.73 | 0.82 | 4.29 |
| DeepSeek-V3 KV-A | 382 | 6.08 | 4.72 | 7.14 |
| Qwen3 30B-A3B QKV | 500 | 11.79 | 11.26 | 13.08 |
| SmolLM2-1.7B MLP down | 540 | 17.48 | 17.95 | 20.34 |
| Llama 3.1 8B QKV | 566 | 25.02 | 26.62 | 26.88 |

At M≤16, 56 cases miss 85% on FlyDSL 0.5.5. Of those, 12 have less time than a measured graph dispatch and 27 more have less time than the median read test. Of the 17 remaining, nine are SmolLM2 down, seven are Llama 3.1 8B QKV and one is Qwen3.8-27B attention output. Across all 399 cases, 29 of the 69 misses outside the compute and dispatch groups have budgets shorter than the read test. Both GPUs individually agree on 28 of those 29 cases.

The graph uses one kernel per projection, with at least 128 MiB of distinct inputs per rotation. Each GPU tries 512 through 8192 32-bit words per block in powers of two, with two or four waves. The block checksums must sum to the 64-bit reference for each projection. After three warmup rounds we select the fastest configuration by its median over seven rounds. We report the median over the following 13 rounds and combine the two GPU medians. Each round uses a shuffled order, one settling replay and three timed replays. The cards visit the projections in opposite size order.

## Validation

We checked 27 pairs of fused kernels per compiler. All had zero register spills, scratch operations and private segment bytes. On the eight-row tile VGPR counts stayed at 90 on FlyDSL 0.5.5 and rose from 138 to 141 on 0.4.1. On the 16-row tile some builds stayed at 168. Others rose from 158 to 165 on 0.5.5 or to 164 on 0.4.1.

For the model projection, the test moved a maximum to the first and last K value assigned to each wave. It alternated signs and magnitudes, including zeros and values around the FP8 scale floor. All 88 checks per compiler matched the previous kernel bit for bit. Signed inputs produced the expected outputs and left the guard rows intact.

All 1,028 final graph comparisons matched the control bit for bit. The maximum sampled relative L2 error against FP32 accumulation was below 0.00195. All 114 selected vLLM tests passed. The integration check passed 142 dynamic full-graph calls with the eager backend. The Qwen3-4B smoke test reproduced the previous negative log-likelihood of 1.577625 and top-1 accuracy of 68.16%.

The separate catalog check sent signed BF16 rows and alternating positive and negative weight columns through the vLLM operation. All 399 outputs per compiler matched the exact expected values. Each compiler emitted 218 kernels across those calls. They comprised 78 activation or dot kernels, 34 fused short WMMA kernels, 104 WMMA kernels and two overlapped prefill kernels. Every build had zero VGPR and SGPR spills, zero scratch loads or stores and zero private segment bytes. The largest VGPR counts were 249 on 0.4.1 and 250 on 0.5.5. The maximum sampled relative L2 error in the separate timing sweep was below 0.00205.

The [next comparison](short-reads.md) streams weights separately on some of these tiles. To reproduce this version from the next selector, apply the [reverse patch](short-reads-control.patch) in a separate copy of the backend’s `rdna4` directory first.

## Verification and reproduction

Run `python fence_results.py --peaks` in this directory to check the archived trials and regenerate the comparison, catalog and time budget CSVs. For live measurements use a separate absolute `run` directory per FlyDSL version. Set `vllm` to this version of the checkout and `weights` to the [checkpoint directory](README.md#reproduce). The [control patch](peaks-control.patch) restores the previous code in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/peaks-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --peaks
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_panel.py --peaks "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Use `python fence_results.py --peaks --backend "$backend" --data "$run041" "$run055"` to import new samples and replace the archive. The graph runs use two R9700s and Python 3.13.

To repeat all 399 cases, choose an empty absolute `fresh` directory for each compiler. The runner skips rows already present in that directory.

```bash
set -e
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python sweep_layer.py "$weights" "$fresh" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python sweep_layer.py --warm-small "$weights" "$fresh" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
HIP_VISIBLE_DEVICES=0 python sweep_isa.py "$fresh"
```

The assembly check may also run in parallel after timing. Use a common `--total` and one `--index` per process starting at zero. Each process starts with an empty compilation cache, so the number of builds can change when the same subkernel appears on different shards.

Import both directories with `python sweep_report.py --peaks --backend "$backend" --data "$fresh041" "$fresh055"`. Use `python sweep_report.py --peaks` to verify the bundled samples, regenerate the full CSV and recompute the time budgets. Run this before `python stream_results.py` when changing the source data.

Run `python stream_results.py` to regenerate the read test table. To repeat the measurements, use the same Python environment with Triton and a working C compiler. Set `CC` to the compiler path if needed.

```bash
set -e
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python weight_stream.py --index "$i" "$run/stream$i.json" &
    readers[$i]=$!
done
wait "${readers[0]}"
wait "${readers[1]}"
python stream_results.py --data "$run/stream0.json" "$run/stream1.json"
```
