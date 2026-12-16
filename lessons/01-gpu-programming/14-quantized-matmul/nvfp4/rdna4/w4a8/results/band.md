# R9700 · Four column waves for wider QKV projections

[Paired layer times](gfx1201-vllm-band.csv) · [399-case catalog](gfx1201-vllm-band-catalog.csv) · [Time budgets](gfx1201-vllm-band-budgets.csv) · [Samples and ISA metadata](gfx1201-vllm-band.json.gz) · [Previous selector](panel.md)

The 64 × 64 workgroup has four waves. A 2 × 2 grid gives each wave 32 rows and 32 columns. A 1 × 4 grid gives each wave all 64 rows and 16 columns. This lets each wave reuse its weight fragments over twice as many rows. Neither variant adds workgroups or launches.

The BF16 conversion path uses four column waves with K128 stages when M=49–64, N=12352–14336 in steps of 64, and K=3072–5120 in steps of 512 or K=6144–8192 in steps of 1024. The separate converter has to support K. We omit the barrier after the last LDS read. No subsequent stage writes that buffer. The selector keeps the existing wave grid where inputs arrive as FP8. Weight packing, group scaling, arithmetic order and the conversion kernel all stay the same.

The [screening runs](../../../../../../../experiments/nvfp4-rdna4/README.md#five-wmma-row-fragments-in-vllm) explain the limits. Keeping the final barrier raised average latency by 5.84% on FlyDSL 0.5.5 in the selected range. Removing it saved 3.16% on that compiler and 4.14% on 0.4.1. The same choice was slower at N=14336 and K=14336 on 0.5.5. At K=3840 the compilers disagreed, and at N=14784 the gains tapered off or reversed.

**Why change the K alignment above 5120?** In the [broader trial](gfx1201-vllm-band-rejected.json.gz) we also tried K=5632 and 6656. On 0.5.5 the new grid lost all 36 comparisons, adding 7.49% and 8.90% respectively. The worst slowdown was 20.01% at M=64, N=14272 and K=5632. On 0.4.1 the same 36 comparisons improved by 1.82% overall. We kept the previous tile for those depths on both compilers to avoid the larger losses on 0.5.5. K=7680 already uses the conversion fallback.

## Paired graph measurements

We used the [same complete BF16 layer method](panel.md#complete-layer-measurements) on both R9700s. Each graph rotates at least 128 MiB of packed weights and scales and alternates two input buffers. We reversed capture order across cards and randomized replay order in each of 13 timed rounds. The layer time column reports the geometric mean of per-case time ratios, using paired medians within cards and then the median across cards. A negative change means a shorter time. Hardware percentages use 640 GB/s and 383 TFLOP/s. The fused reference uses measured streaming bandwidth and FP8 WMMA throughput with decode and scaling.

We retained the timings for 167 sizes per compiler after checking the revised selector against every captured schedule, including conversion, and verifying that the WMMA source was byte-identical. Both cards reran the remaining 36 sizes as unchanged controls, using the same inputs, layer counts and capture orders. The final comparison has 147 changed sizes and 56 controls per compiler. The archive preserves the rejected timings separately.

| FlyDSL | Shapes | Faster | Faster on both cards | Layer time | Median hardware | Median fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | M=49 | 48/48 | 48/48 | -4.11% | 77.7% → 81.1% | 78.6% → 82.1% |
| 0.4.1 | M=56 | 48/48 | 48/48 | -3.91% | 77.6% → 80.9% | 78.5% → 81.8% |
| 0.4.1 | M=64 | 48/48 | 48/48 | -3.09% | 78.9% → 81.1% | 79.8% → 82.0% |
| 0.4.1 | All changed | 147/147 | 147/147 | -3.67% | 78.1% → 81.1% | 79.0% → 82.0% |
| 0.4.1 | Controls | 25/56 | 15/56 | +0.07% | 79.1% → 79.2% | 80.0% → 80.1% |
| 0.5.5 | M=49 | 48/48 | 48/48 | -3.14% | 77.6% → 80.4% | 78.5% → 81.3% |
| 0.5.5 | M=56 | 48/48 | 48/48 | -3.06% | 77.8% → 80.0% | 78.7% → 80.9% |
| 0.5.5 | M=64 | 48/48 | 48/48 | -2.27% | 79.2% → 80.7% | 80.1% → 81.7% |
| 0.5.5 | All changed | 147/147 | 147/147 | -2.80% | 78.5% → 80.5% | 79.3% → 81.4% |
| 0.5.5 | Controls | 24/56 | 17/56 | +0.02% | 79.2% → 79.3% | 80.1% → 80.2% |

## Qwen3.8-27B full attention QKV

Only M=64, N=14336, K=5120 changes in the original 399 cases. We also sampled five intermediate row counts. Each time below is the median across the two card medians, in microseconds.

| M | FlyDSL 0.4.1 | Change | FlyDSL 0.5.5 | Change |
| ---: | ---: | ---: | ---: | ---: |
| 49 | 82.66 → 79.35 | -2.93% | 82.32 → 80.68 | -2.25% |
| 52 | 83.04 → 80.38 | -3.20% | 83.58 → 81.52 | -2.48% |
| 56 | 82.21 → 80.05 | -2.73% | 82.42 → 80.65 | -1.92% |
| 60 | 81.63 → 80.18 | -1.80% | 81.96 → 80.78 | -1.28% |
| 63 | 82.07 → 80.77 | -1.50% | 81.91 → 80.84 | -1.26% |
| 64 | 84.26 → 82.62 | -2.49% | 83.76 → 82.31 | -1.64% |

## Catalog and verification

The [catalog](gfx1201-vllm-band-catalog.csv) carries forward the 398 unchanged results per compiler. The row above for M=64 uses paired measurements from this run. Comparing those timings with the older catalog also captures changes between sessions.

| FlyDSL | Group | Median hardware | Median fused | ≥85% hardware | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | M=64 QKV | 82.8% | 83.7% | 0/1 | 0/1 | -11.53% |
| 0.4.1 | All M=64 | 79.6% | 80.5% | 2/19 | 3/19 | -33.16% |
| 0.4.1 | All cases | 82.7% | 91.3% | 183/399 | 300/399 | -21.49% |
| 0.5.5 | M=64 QKV | 83.1% | 84.1% | 0/1 | 0/1 | -11.85% |
| 0.5.5 | All M=64 | 78.9% | 79.8% | 2/19 | 2/19 | -32.87% |
| 0.5.5 | All cases | 82.6% | 91.4% | 184/399 | 301/399 | -20.71% |

The 85% hardware target remains out of reach for much of the catalog with the current arithmetic. As a reference, a compute-bound case needs 325.55 TFLOP/s to reach 85% of 383 TFLOP/s. The [register-only measurements](README.md) gave 139.93–146.73 TFLOP/s with decode and scaling. A different implementation could change that measured throughput. In the [time budgets](gfx1201-vllm-band-budgets.csv), 125 of 399 hardware targets would require a faster loop and 14 fall below the measured graph dispatch time. Of the remaining 260 cases, 77 on 0.4.1 and 76 on 0.5.5 still miss 85%.

We audited 48 selected WMMA kernels per version. FlyDSL 0.4.1 used 210 VGPRs and 0.5.5 used 216. Every selected build had zero register spills, zero private segment bytes and zero scratch instructions. The signed test inputs gave exact expected results and preserved both output guards. All 812 paired checks of the final graph outputs matched the control bit for bit. The maximum sampled relative L2 error was below 0.0018.

The initial rule passed all 114 targeted vLLM tests and 245 dynamic full-graph calls with the eager backend. The Qwen3-4B smoke test returned negative log-likelihood 1.577625 and 68.16% top-1 accuracy. After narrowing the rule, we repeated 54 dynamic calls covering the two excluded depths and the full M=48–65 interval on the QKV projection. All 114 targeted tests passed again in the final vLLM checkout.

The [next comparison](fence.md) changes WMMA instruction scheduling. To rerun this older comparison with the newer checkout, apply [the reverse patch](fence-control.patch) inside a separate copy of the backend’s `rdna4` directory first.

## Verification and reproduction

Run `python panel_results.py --band` in this directory to check the archived trials and regenerate the comparison, catalog and time budget CSVs. For live measurements use a separate absolute `run` directory per FlyDSL version. Set `vllm` to this version of the checkout and `weights` to the [checkpoint directory](README.md#reproduce). The [control patch](band-control.patch) restores the previous code in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/band-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --band
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_panel.py --band "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Use `python panel_results.py --band --backend "$backend" --data "$run041" "$run055"` to import new samples and replace the archive. The graph runs use two R9700s and Python 3.13.
