# R9700 · Fused WMMA at small M

[Paired layer times](gfx1201-vllm-fused-fence.csv) · [399-case catalog](gfx1201-vllm-fused-fence-catalog.csv) · [Time budgets](gfx1201-vllm-fused-fence-budgets.csv) · [Samples and ISA metadata](gfx1201-vllm-fused-fence.json.gz) · [Previous schedule](fence.md)

The small-batch WMMA kernel converts a BF16 input row and projects it within the same workgroup. Each packed scale word holds four independent K16 scales. When threads convert 128 input values on the 16-row path, the new schedule places a compiler fence after accumulating the outputs from each group of four K16 steps. A wave still applies each scale separately. The change leaves the arithmetic, registers per WMMA fragment, packed layout and launch count intact.

## Where it applies

The [screening results](../../../../../../../experiments/nvfp4-rdna4/README.md#fused-wmma-scheduling-at-m916) showed consistent gains on a subset of widths. The compiler fence is selected from the existing tile at compile time, with no new knob.

| K | Columns per block | Eligible projections |
| ---: | ---: | --- |
| 2048 | 64 | N=2048–6144 in steps of 64, where the selector already uses the 16-row fused tile. At M=3 the lower bound is 2560. The eight-row kernel at M=5–8 is unchanged. |
| 4096 | 32 | M=9–16 and N=3840–8192 in steps of 32. |
| 6144 | 32 | M=9–16 and N=4096–5120 on the existing fused path. Its last group of 32 workgroups can leave at most 128 columns unused. |

We used the [same two-card BF16 layer protocol](fence.md#paired-graph-measurements) with separate graph captures and reversed capture order. Times include conversion. Percent changes are the geometric means of the per-shape paired changes. Negative values mean less time. The hardware reference uses 640 GB/s and 383 TFLOP/s. The fused reference uses measured bandwidth and the throughput of the register-only loop with NVFP4 lookup and group scaling.

| FlyDSL | Grid | Faster | Faster on both cards | Layer time | Median hardware | Median fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | K=2048 | 104/104 | 102/104 | -0.77% | 69.2% → 69.6% | 70.0% → 70.4% |
| 0.4.1 | K=4096 or 6144 | 123/124 | 123/124 | -1.38% | 82.6% → 83.5% | 83.5% → 84.4% |
| 0.4.1 | All changed | 227/228 | 225/228 | -1.10% | 75.6% → 76.5% | 76.4% → 77.4% |
| 0.4.1 | Changed catalog cases | 14/14 | 14/14 | -0.64% | 83.1% → 83.7% | 84.1% → 84.7% |
| 0.4.1 | Controls | 63/98 | 41/98 | -0.11% | 74.3% → 74.3% | 75.2% → 75.2% |
| 0.5.5 | K=2048 | 104/104 | 104/104 | -0.89% | 69.4% → 69.9% | 70.2% → 70.7% |
| 0.5.5 | K=4096 or 6144 | 124/124 | 123/124 | -1.59% | 82.5% → 83.7% | 83.4% → 84.7% |
| 0.5.5 | All changed | 228/228 | 227/228 | -1.27% | 75.7% → 76.7% | 76.6% → 77.6% |
| 0.5.5 | Changed catalog cases | 14/14 | 14/14 | -0.80% | 83.2% → 84.0% | 84.2% → 85.0% |
| 0.5.5 | Controls | 44/98 | 18/98 | +0.01% | 74.4% → 74.4% | 75.2% → 75.2% |

All 14 catalog cases ran faster on both cards with both compilers. Across the wider grid, the only slower paired result was M=13, N=4096, K=4096 on 0.4.1. Layer time fell 0.30% on one card and rose 0.33% on the other, with a net 0.02% increase in paired time. The controls moved by −0.11% on that compiler.

## Model cases

The times below use the median across GPU medians. Paired ratios use individual rounds, so they can differ from the ratio of the displayed times.

| M | N | K | 0.4.1 time (µs) | Change | 0.5.5 time (µs) | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 5120 | 2048 | 12.72 → 12.64 | -0.59% | 12.75 → 12.64 | -0.80% |
| 4 | 5120 | 2048 | 12.48 → 12.42 | -0.52% | 12.50 → 12.43 | -0.55% |
| 9 | 5120 | 2048 | 12.79 → 12.73 | -0.41% | 12.79 → 12.75 | -0.38% |
| 9 | 5120 | 6144 | 32.76 → 32.47 | -0.88% | 32.71 → 32.39 | -1.05% |
| 9 | 6144 | 4096 | 26.43 → 26.37 | -0.26% | 26.57 → 26.31 | -0.98% |
| 12 | 5120 | 2048 | 12.87 → 12.83 | -0.28% | 12.85 → 12.82 | -0.28% |
| 12 | 5120 | 6144 | 33.04 → 32.63 | -1.25% | 32.94 → 32.51 | -1.20% |
| 12 | 6144 | 4096 | 26.54 → 26.39 | -0.60% | 26.68 → 26.38 | -1.10% |
| 13 | 5120 | 2048 | 12.96 → 12.92 | -0.38% | 12.95 → 12.90 | -0.37% |
| 13 | 5120 | 6144 | 33.13 → 32.74 | -1.13% | 32.98 → 32.60 | -1.17% |
| 13 | 6144 | 4096 | 26.76 → 26.55 | -0.72% | 26.75 → 26.45 | -1.03% |
| 16 | 5120 | 2048 | 13.11 → 13.04 | -0.52% | 13.11 → 13.04 | -0.53% |
| 16 | 5120 | 6144 | 33.85 → 33.67 | -0.45% | 33.59 → 33.51 | -0.16% |
| 16 | 6144 | 4096 | 27.30 → 27.05 | -0.92% | 27.44 → 26.98 | -1.61% |

## Full catalog

This pass replaces 14 measurements per compiler and carries forward the other 385 from the [previous catalog](gfx1201-vllm-fence-catalog.csv). The source column identifies which run supplied each timing. Comparisons against the initial draft include changes in measurement conditions.

| FlyDSL | Group | Median hardware | Median fused | ≥85% hardware | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | M=1–16 | 90.1% | 91.2% | 173/228 | 178/228 | -21.95% |
| 0.4.1 | M=32 | 89.0% | 90.1% | 12/19 | 13/19 | -31.31% |
| 0.4.1 | M=64 | 79.6% | 80.5% | 2/19 | 3/19 | -33.29% |
| 0.4.1 | M=128 | 49.0% | 88.5% | 0/19 | 12/19 | -32.92% |
| 0.4.1 | M=256–8192 | 35.9% | 95.8% | 0/114 | 98/114 | -14.54% |
| 0.4.1 | All cases | 82.8% | 91.3% | 187/399 | 304/399 | -21.55% |
| 0.5.5 | M=1–16 | 90.3% | 91.3% | 176/228 | 179/228 | -22.07% |
| 0.5.5 | M=32 | 89.2% | 90.2% | 12/19 | 13/19 | -31.57% |
| 0.5.5 | M=64 | 79.7% | 80.6% | 2/19 | 2/19 | -33.78% |
| 0.5.5 | M=128 | 49.4% | 89.7% | 0/19 | 11/19 | -27.06% |
| 0.5.5 | M=256–8192 | 35.8% | 95.1% | 0/114 | 101/114 | -12.56% |
| 0.5.5 | All cases | 82.9% | 91.4% | 190/399 | 306/399 | -20.83% |

Together with the previous WMMA pass, the two changes cover 22 of the 399 catalog cases. All 22 were faster on both GPUs with both compilers. Across those cases, the geometric mean reduction in paired layer time was 1.25% on 0.4.1 and 1.41% on 0.5.5. Compared with the [catalog before either pass](gfx1201-vllm-band-catalog.csv), four and six more cases respectively now reach 85% of the hardware roofline. Run-to-run variation affects marginal crossings.

The 85% hardware target remains unmet across the catalog. The [time budgets](gfx1201-vllm-fused-fence-budgets.csv) put 125 cases below the time required by the measured decode and scale loop, and another 14 below the measured single-node graph dispatch time. Of the remaining 260, 73 on 0.4.1 and 70 on 0.5.5 still miss the target. See [distance to 85%](fence.md#distance-to-85) for how the hardware and fused references differ.

## Validation

Each compiler built 44 pairs of fused kernels. The new builds used 119–197 VGPRs on FlyDSL 0.4.1 and 113–197 on 0.5.5. All builds had zero register spills, zero scratch instructions and zero private segment bytes. The signed inputs produced exact expected results with intact output guards. The full-graph dynamic test using the eager backend passed 93 calls. The Qwen3-4B smoke test returned a negative log-likelihood of 1.577625 and 68.16% top-1 accuracy.

All 1,304 pairs of graph outputs matched the previous kernel bit for bit. The maximum sampled relative L2 error against the FP32 accumulation reference was below 0.00195.

The final vLLM checkout passed all 114 targeted RDNA 4 FlyDSL and dense NVFP4 emulation tests. We split the selected tests evenly across four workers on the two R9700s.

The [next comparison](peaks.md) changes the LDS format for per-wave activation maxima. To reproduce this earlier version in a new checkout, apply [the reverse patch](peaks-control.patch) to a separate copy of the backend’s `rdna4` directory first.

## Verification and reproduction

Run `python fence_results.py --fused` in this directory to check the archived trials and regenerate the comparison, catalog and time budget CSVs. For live measurements use a separate absolute `run` directory per FlyDSL version. Set `vllm` to this version of the checkout and `weights` to the [checkpoint directory](README.md#reproduce). The [control patch](fused-fence-control.patch) restores the previous code in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/fused-fence-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --fused
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_panel.py --fused "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Use `python fence_results.py --fused --backend "$backend" --data "$run041" "$run055"` to import new samples and replace the archive. The graph runs use two R9700s and Python 3.13.
