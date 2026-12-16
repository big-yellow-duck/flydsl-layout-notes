# R9700 · Instruction scheduling inside WMMA

[Paired layer times](gfx1201-vllm-fence.csv) · [399-case catalog](gfx1201-vllm-fence-catalog.csv) · [Time budgets](gfx1201-vllm-fence-budgets.csv) · [Graph samples and ISA metadata](gfx1201-vllm-fence.json.gz) · [Previous selector](band.md)

The weight lookup, FP8 WMMA and FP32 scale accumulation share registers. Scheduling these operations too far apart can keep more fragments live. We tested several ways to limit how the compiler moves instructions across the K16 groups. A compiler fence with mask zero prevents reordering across the selected point. It adds no workgroup synchronization. The existing LDS barriers, tiles, load widths, arithmetic and launch counts stay the same.

## Which shapes change?

The choice is made at compile time, with no new runtime parameter. It applies to the separate BF16 conversion path with non-temporal weight reads at M=17–64. Direct FP8 inputs and global split-K keep their previous schedules. The [shape grid](fence_shapes.py) includes controls where the converter falls back or the geometry changes.

| Existing tile | Where to put the fence |
| --- | --- |
| 32 or 48 rows, N64, K128 | After each WMMA, before applying the group scale, for N=5120–8192 and K=3840–8192. |
| 64 rows with two local K partitions | After all columns have accumulated the current group's scaled outputs. |
| 64 rows with four column waves, N64, K128 | After reading the operands for every group except the last. Requires 5120 < N ≤ 12288 and K=4096–8192 in steps of 1024. |
| 64 rows with 2 × 2 waves, N64, K128 | After the operand reads for K16 groups 2, 4, 6 and 8 at N=8192. Skip multiples of 2048 below 14336 and multiples of 8192 at all depths. |

The [screening runs](../../../../../../../experiments/nvfp4-rdna4/README.md#wmma-instruction-scheduling-in-vllm) explain the limits. A fence after each WMMA helped shorter tiles. Applying it to larger tiles caused spills or slowed down the layer. At M=256 and 1024, all 34 tests of that choice were slower on FlyDSL 0.5.5.

## Paired graph measurements

Each card ran the complete BF16 layer with the [previous schedule](band.md) and the revised one. Each graph alternated two input buffers and rotated through at least 128 MiB of weights and scales. Capture order was reversed between cards and replay order randomized in each of 13 timed rounds. A negative change means a shorter time. Each ratio is the median across cards of the median paired runtime ratios on that card. Group changes use geometric means. Hardware percentages use 640 GB/s and 383 TFLOP/s. The fused reference uses measured bandwidth and register-only throughput including lookup and group scaling.

| FlyDSL | Grid | Faster | Faster on both cards | Layer time | Median hardware | Median fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 32 or 48 rows | 146/146 | 146/146 | -2.46% | 81.6% → 82.8% | 82.5% → 83.7% |
| 0.4.1 | Local split-K | 109/109 | 108/109 | -5.04% | 68.1% → 71.9% | 68.9% → 72.7% |
| 0.4.1 | Four column waves | 66/66 | 66/66 | -2.69% | 73.4% → 75.5% | 74.2% → 76.3% |
| 0.4.1 | 2 × 2 waves | 32/32 | 32/32 | -2.26% | 77.3% → 78.8% | 78.1% → 79.7% |
| 0.4.1 | All changed | 353/353 | 352/353 | -3.29% | 75.6% → 78.8% | 76.5% → 79.7% |
| 0.4.1 | Changed catalog cases | 8/8 | 8/8 | -2.33% | 79.3% → 80.4% | 80.2% → 81.3% |
| 0.4.1 | Controls | 38/69 | 23/69 | -0.03% | 77.7% → 77.5% | 78.6% → 78.4% |
| 0.5.5 | 32 or 48 rows | 146/146 | 146/146 | -2.96% | 81.5% → 83.6% | 82.5% → 84.5% |
| 0.5.5 | Local split-K | 109/109 | 105/109 | -3.14% | 71.0% → 73.1% | 71.9% → 73.9% |
| 0.5.5 | Four column waves | 66/66 | 66/66 | -4.42% | 72.5% → 75.8% | 73.3% → 76.7% |
| 0.5.5 | 2 × 2 waves | 32/32 | 32/32 | -4.29% | 78.5% → 81.8% | 79.4% → 82.7% |
| 0.5.5 | All changed | 353/353 | 349/353 | -3.41% | 75.8% → 79.4% | 76.6% → 80.3% |
| 0.5.5 | Changed catalog cases | 8/8 | 8/8 | -2.45% | 79.9% → 82.3% | 80.8% → 83.2% |
| 0.5.5 | Controls | 27/69 | 14/69 | +0.03% | 78.4% → 78.4% | 79.3% → 79.3% |

In the [broader trial](gfx1201-vllm-fence-broad.json.gz), 0.5.5 improved all 363 changed cases. On 0.4.1 eight regressed on both cards. At N=8192 and K=16384, 24576 or 32768 the 2 × 2 grid lost 4.71–6.35%. At N=10240 and K=5632 the four-column grid lost 3.00–3.07%. We excluded the deep multiples of 8192 and required 1024 alignment on the four-column grid. This also leaves the two N=6144, K=4608 cases on their previous schedule. The table uses a full rerun of all 422 cases after narrowing the rule.

Across the 353 changed shapes the count reaching 85% of the hardware roof rose from 24 to 49 on 0.4.1 and from 35 to 62 on 0.5.5. Every paired result improved when combining both cards. Five comparisons across the two compilers were slower on one card, by at most 0.84%. All five used local split-K. The 69 controls per compiler moved by 0.03% in either direction overall.

## Original model shapes

Eight of the original 399 cases change. Times below use the median of the two card medians. The paired ratios above and below are calculated from individual rounds, so they can differ slightly from the ratio of the displayed times.

| M | N | K | 0.4.1 time (µs) | Change | 0.5.5 time (µs) | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 5120 | 6144 | 35.69 → 34.86 | -2.33% | 35.27 → 34.39 | -2.44% |
| 32 | 6144 | 4096 | 29.18 → 28.84 | -1.13% | 28.91 → 28.63 | -1.07% |
| 32 | 7168 | 5120 | 39.68 → 39.34 | -0.86% | 39.12 → 38.83 | -0.80% |
| 32 | 8192 | 3840 | 34.54 → 34.20 | -0.97% | 34.17 → 34.03 | -0.40% |
| 64 | 6144 | 4096 | 33.34 → 32.36 | -3.17% | 32.75 → 31.57 | -3.60% |
| 64 | 7168 | 5120 | 48.22 → 45.48 | -5.62% | 46.43 → 45.08 | -2.73% |
| 64 | 8192 | 3840 | 40.68 → 40.16 | -2.11% | 38.78 → 36.87 | -4.55% |
| 64 | 8192 | 28672 | 269.86 → 265.23 | -2.32% | 268.19 → 257.57 | -3.96% |

The [catalog](gfx1201-vllm-fence-catalog.csv) carries forward 391 unchanged measurements per compiler. The source field identifies the run behind each timing. Comparisons against the draft include run-to-run variation. Use the paired comparisons to isolate this scheduling change.

| FlyDSL | Group | Median hardware | Median fused | ≥85% hardware | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | M=1–16 | 90.1% | 91.2% | 170/228 | 176/228 | -21.90% |
| 0.4.1 | M=32 | 89.0% | 90.1% | 12/19 | 13/19 | -31.31% |
| 0.4.1 | M=64 | 79.6% | 80.5% | 2/19 | 3/19 | -33.29% |
| 0.4.1 | M=128 | 49.0% | 88.5% | 0/19 | 12/19 | -32.92% |
| 0.4.1 | M=256–8192 | 35.9% | 95.8% | 0/114 | 98/114 | -14.54% |
| 0.4.1 | All cases | 82.8% | 91.3% | 184/399 | 302/399 | -21.52% |
| 0.5.5 | M=1–16 | 90.3% | 91.3% | 171/228 | 176/228 | -22.00% |
| 0.5.5 | M=32 | 89.2% | 90.2% | 12/19 | 13/19 | -31.57% |
| 0.5.5 | M=64 | 79.7% | 80.6% | 2/19 | 2/19 | -33.78% |
| 0.5.5 | M=128 | 49.4% | 89.7% | 0/19 | 11/19 | -27.06% |
| 0.5.5 | M=256–8192 | 35.8% | 95.1% | 0/114 | 101/114 | -12.56% |
| 0.5.5 | All cases | 82.8% | 91.4% | 185/399 | 303/399 | -20.79% |

## Distance to 85%

The two rooflines answer different questions. For a compute-bound projection, 85% of the hardware peak requires 325.55 TFLOP/s. The [register-only loop](README.md) including FP4 lookup and per-group scaling measured 139.93–146.73 TFLOP/s. Across the 399 shapes, 125 have less time available than that loop would need, and 14 have less than the measured 2.18 µs for one graph dispatch. Those are measurements of this implementation and machine. A different compute path or a fused neighboring operation could change them.

Among the other 260 shapes, 76 on 0.4.1 and 75 on 0.5.5 still miss the target. For M up to 16, three projections account for 36 such misses on each compiler. They are DeepSeek KV-A (576 × 7168), SmolLM2 MLP down (2048 × 8192) and Qwen3 30B-A3B QKV (5120 × 2048).

## Validation

Each version compiled 137 pairs of selected and control WMMA kernels. Every build had zero VGPR and SGPR spills, zero private segment bytes and zero scratch instructions. Selected kernels used 99–147 VGPRs on 0.4.1 and 140–224 on 0.5.5. Signed test inputs produced exact outputs and preserved the guards on both sides. All 1,688 pairs of final graph outputs matched bit for bit. The maximum sampled relative L2 error against FP32 accumulation was below 0.00184.

The final policy passed 145 dynamic full-graph calls using the eager backend. They cover both row boundaries, the excluded K depths and M=8196. The Qwen3-4B smoke test returned a negative log-likelihood of 1.577625 and 68.16% top-1 accuracy, unchanged from the previous run.

The [next comparison](fused-fence.md) changes fused WMMA scheduling. To rerun this comparison with the newer checkout, apply [the reverse patch](fused-fence-control.patch) inside a separate copy of the backend’s `rdna4` directory first.

## Verification and reproduction

Run `python fence_results.py` in this directory to check the archived trials and regenerate the comparison, catalog and time budget CSVs. For live measurements use a separate absolute `run` directory per FlyDSL version. Set `vllm` to this version of the checkout and `weights` to the [checkpoint directory](README.md#reproduce). The [control patch](fence-control.patch) restores the previous code in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/fence-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --fence
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_panel.py --fence "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Use `python fence_results.py --backend "$backend" --data "$run041" "$run055"` to import new samples and replace the archive. The graph runs use two R9700s and Python 3.13.
