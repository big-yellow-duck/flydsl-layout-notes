# R9700 · WMMA tiles for M=33–64

[Next comparison · KV-A conversion and projection](mixed.md)

To replay this version from the next checkout, apply [mixed-control.patch](mixed-control.patch) in a copy of the `rdna4` directory.

[Model catalog](midrows-tables.md) · [Catalog CSV](gfx1201-vllm-midrows.csv) · [527-shape CSV](gfx1201-vllm-midrows-trials.csv) · [Boundary trials](midrows-trials.md) · [Catalog samples](gfx1201-vllm-midrows.json.gz) · [Search and repeat samples](gfx1201-vllm-midrows-search.json.gz)

For 33–48 tokens, 13 of the 17 wide model projections now use a 48-row tile. Across those 208 shapes, BF16 layer time fell by **3.97% on FlyDSL 0.4.1 and 3.88% on 0.5.5** against the [previous selector](rowwaves.md). The original catalog jumps from M=32 to M=64. All 399 of its schedules stayed the same. The added trials measure the gains between those points and check both sides of the width boundaries.

## Additional layer timings

| FlyDSL | Cases | Faster / tested | Geomean time change | Worst change | Ideal | Fused, previous → new |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Model widths, M=33–48 | 208/208 | -3.97% | -0.90% | 83.3% | 80.8% → 84.3% |
| 0.4.1 | Boundary widths, M=33–48 | 99/99 | -8.36% | -1.10% | 81.5% | 73.7% → 82.4% |
| 0.4.1 | Boundary widths, M=49–64 | 30/30 | -3.97% | -0.79% | 75.4% | 73.1% → 76.3% |
| 0.4.1 | Unchanged schedules | 89/190 | +0.01% | +0.38% | 76.9% | 77.8% → 77.8% |
| 0.5.5 | Model widths, M=33–48 | 208/208 | -3.88% | -0.97% | 83.4% | 80.7% → 84.4% |
| 0.5.5 | Boundary widths, M=33–48 | 99/99 | -8.50% | -1.28% | 80.8% | 72.7% → 81.7% |
| 0.5.5 | Boundary widths, M=49–64 | 30/30 | -3.98% | -1.53% | 75.1% | 71.6% → 76.0% |
| 0.5.5 | Unchanged schedules | 84/190 | +0.03% | +0.45% | 77.0% | 77.7% → 77.9% |

Among the 208 changed model shapes, coverage at 85% of the fused reference rose from 9 to 88 on 0.4.1 and from 4 to 87 on 0.5.5. On each compiler, 64 reached 85% of hardware ideal. All 337 changed shapes had lower median paired latency on both compilers. The smallest reduction was 0.79% on 0.4.1 and 0.97% on 0.5.5.

### Across all 17 wide model projections

These rows include the four unchanged projections through M=48 and all 17 unchanged projections from M=49 onward. Measurements at M=64 here use a separate set of seeds and both GPUs.

| FlyDSL | M | Changed | Paired time change | Median ideal | Median fused, previous → new | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 33 | 13/17 | -3.68% | 83.9% | 80.6% → 84.9% | 4 → 8 |
| 0.4.1 | 40 | 13/17 | -2.90% | 84.1% | 81.4% → 85.0% | 3 → 9 |
| 0.4.1 | 48 | 13/17 | -3.01% | 83.3% | 80.7% → 84.3% | 2 → 6 |
| 0.4.1 | 49 | 0/17 | -0.01% | 81.1% | 81.6% → 82.0% | 2 → 2 |
| 0.4.1 | 56 | 0/17 | -0.01% | 80.1% | 80.7% → 81.1% | 2 → 2 |
| 0.4.1 | 64 | 0/17 | -0.02% | 77.8% | 78.5% → 78.7% | 1 → 1 |
| 0.5.5 | 33 | 13/17 | -3.70% | 83.3% | 80.5% → 84.2% | 2 → 8 |
| 0.5.5 | 40 | 13/17 | -2.77% | 83.9% | 81.8% → 84.8% | 2 → 8 |
| 0.5.5 | 48 | 13/17 | -3.00% | 83.3% | 81.1% → 84.3% | 2 → 6 |
| 0.5.5 | 49 | 0/17 | +0.02% | 77.0% | 77.9% → 77.9% | 2 → 2 |
| 0.5.5 | 56 | 0/17 | +0.01% | 77.5% | 78.2% → 78.4% | 2 → 2 |
| 0.5.5 | 64 | 0/17 | +0.02% | 77.8% | 78.6% → 78.7% | 1 → 1 |

### Selected examples

| FlyDSL | M | N | K | Previous µs | New µs | Paired time change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 33 | 5120 | 2048 | 17.23 | 16.97 | -1.90% | 58.7% | 58.5% → 59.3% |
| 0.4.1 | 40 | 6144 | 4096 | 32.24 | 31.41 | -2.62% | 74.5% | 73.4% → 75.3% |
| 0.4.1 | 48 | 8192 | 3840 | 39.98 | 36.79 | -7.88% | 80.1% | 74.5% → 81.0% |
| 0.4.1 | 48 | 16384 | 5120 | 95.69 | 90.94 | -4.98% | 84.6% | 81.3% → 85.6% |
| 0.4.1 | 48 | 14784 | 5120 | 96.43 | 82.63 | -14.23% | 84.1% | 72.9% → 85.1% |
| 0.4.1 | 56 | 12288 | 2816 | 46.46 | 41.68 | -10.25% | 79.3% | 72.0% → 80.2% |
| 0.4.1 | 64 | 9216 | 5120 | 62.02 | 60.44 | -2.61% | 73.4% | 72.3% → 74.2% |
| 0.5.5 | 33 | 5120 | 2048 | 17.09 | 16.71 | -1.85% | 59.6% | 58.9% → 60.2% |
| 0.5.5 | 40 | 6144 | 4096 | 32.14 | 31.56 | -1.64% | 74.1% | 73.6% → 75.0% |
| 0.5.5 | 48 | 8192 | 3840 | 39.39 | 36.56 | -7.30% | 80.5% | 75.6% → 81.4% |
| 0.5.5 | 48 | 16384 | 5120 | 96.02 | 90.93 | -5.25% | 84.6% | 81.1% → 85.6% |
| 0.5.5 | 48 | 14784 | 5120 | 97.04 | 82.90 | -14.28% | 83.9% | 72.4% → 84.8% |
| 0.5.5 | 56 | 12288 | 2816 | 47.50 | 43.54 | -8.32% | 75.9% | 70.4% → 76.8% |
| 0.5.5 | 64 | 9216 | 5120 | 62.52 | 61.37 | -1.87% | 72.3% | 71.7% → 73.1% |

The top four examples per compiler use model dimensions. The remaining three use synthetic projections. Times are medians of the four trial medians. The paired time change uses the median of the ratios within a trial and then the median across trials. These statistics can differ slightly.

## How the selector chooses a tile

A 64-row wave computes four 16-row WMMA fragments. When only 33–48 rows are live, a 48-row wave skips the fourth fragment. Four waves each cover 16 columns. The 128 threads still load a full 64-column panel. The smaller tile removes a quarter of the row fragments, while loading the weights and quantizing the input still take time.

* For BF16 conversion on aligned shapes, the existing two-part workgroup reduction keeps priority. For M=33–48 the 48-row tile covers N up to 22528 when N exceeds 5120, K is at least 6144, or the previous selector uses two global splits at K=2048. The narrow path for N ≤ 1024 and the unmerged gate retain their own schedules.
* Use K128 through N=14336 and K64 above it on the 48-row tile. At N=14784 the K128 alternative regressed on 0.5.5. The K64 candidate cut time by 13.5% on 0.4.1 and 13.9% on 0.5.5 across 24 comparisons per version.
* For 49–64 rows, use one row wave and four column waves for 8192 < N ≤ 12288, for N=8192 with K below 3072, and for 16896 < N ≤ 22528 with 3072 < K ≤ 4096. The existing K=3072 rule already covers N=8192. In these regions a wave reuses the decoded weights across 64 rows. The grid has the same number of threads as the two-by-two layout.
* Keep the two-by-two layout at N=8192 for deeper K. Four column waves helped 0.5.5 and slowed 0.4.1. None of the 15 cache, padding and geometry alternatives there won on average on 0.4.1. The 0.5.5 results at N=12352 also favored retaining the old grid for deeper K.

The new choices require N divisible by 64, K divisible by 256 and a supported BF16 conversion. Global split counts stay the same. With two global partitions both tile heights read alternating K stages to preserve accumulation order. The weight layout, conversion kernel, workspace, launch count and configuration fields stay unchanged.

## Original 399 cases

| FlyDSL | Time vs draft | Time vs previous | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -21.0% | +0.01% | 80.8% | 90.6% | 179 | 295 |
| 0.5.5 | -20.3% | -0.02% | 80.2% | 90.8% | 179 | 296 |

The draft column measures cumulative tuning since the initial selector. Differences from the preceding selector in this table measure run variation. The [ideal reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The fused reference uses each card’s measured streaming bandwidth and its decode, WMMA and scale loop. Both include logical BF16 inputs and outputs.

| FlyDSL | Group | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 39.2% | 0/42 | 50.8% | 1/42 |
| 0.4.1 | M=1–16 | 90.1% | 167/204 | 91.2% | 173/204 |
| 0.4.1 | M=32 | 87.2% | 10/17 | 88.1% | 10/17 |
| 0.4.1 | M=64 | 78.5% | 2/17 | 79.3% | 2/17 |
| 0.4.1 | M=128 | 47.3% | 0/17 | 87.0% | 10/17 |
| 0.4.1 | M ≥ 256 | 36.1% | 0/102 | 95.5% | 99/102 |
| 0.5.5 | N ≤ 1024 | 39.5% | 1/42 | 51.3% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 166/204 | 91.2% | 171/204 |
| 0.5.5 | M=32 | 87.1% | 10/17 | 88.2% | 11/17 |
| 0.5.5 | M=64 | 78.2% | 2/17 | 79.0% | 2/17 |
| 0.5.5 | M=128 | 48.2% | 0/17 | 87.0% | 11/17 |
| 0.5.5 | M ≥ 256 | 36.2% | 0/102 | 96.1% | 100/102 |

### Where the largest gaps remain

The last column is the latency reduction needed for a single call to reach 85% of the fused reference. The largest remaining gap is DeepSeek-V3 KV-A prefill. That projection uses a separate narrow schedule, so the changes here do not address it.

| FlyDSL | M | N | K | Layer µs | Ideal | Fused | µs to save |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 8192 | 576 | 7168 | 658.70 | 30.6% | 70.0% | 116.33 |
| 0.4.1 | 4096 | 576 | 7168 | 342.83 | 30.0% | 67.2% | 71.64 |
| 0.4.1 | 2048 | 576 | 7168 | 183.78 | 28.9% | 62.7% | 48.19 |
| 0.4.1 | 4096 | 96 | 5120 | 100.25 | 67.0% | 67.7% | 20.35 |
| 0.4.1 | 1024 | 576 | 7168 | 86.03 | 33.0% | 67.0% | 18.24 |
| 0.4.1 | 8192 | 96 | 5120 | 176.14 | 76.1% | 76.9% | 16.84 |
| 0.5.5 | 8192 | 576 | 7168 | 644.98 | 31.3% | 71.5% | 102.60 |
| 0.5.5 | 4096 | 576 | 7168 | 334.44 | 30.7% | 68.9% | 63.25 |
| 0.5.5 | 2048 | 576 | 7168 | 180.13 | 29.5% | 64.0% | 44.54 |
| 0.5.5 | 4096 | 96 | 5120 | 101.62 | 66.1% | 66.8% | 21.72 |
| 0.5.5 | 8192 | 96 | 5120 | 177.81 | 75.3% | 76.1% | 18.52 |
| 0.5.5 | 1024 | 576 | 7168 | 82.00 | 34.6% | 70.3% | 14.20 |

## Validation

The search compiled 2,503 candidates and timed 5,622 candidate and shape combinations. It rejected 32 builds with scratch use before timing. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) describes the alternatives. No selected build used scratch, a private segment or spilled registers.

| FlyDSL | Catalog WMMA | Activation | Overlap | Additional WMMA | VGPRs per thread at M tile 48 | Max catalog relative L2 | Max repeat relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 106 | 87 | 1 | 97 | 109–212 | 0.002040 | 0.001797 |
| 0.5.5 | 106 | 87 | 1 | 97 | 102–208 | 0.002040 | 0.001797 |

For each compiler the [repeat program](repeat_midrows.py) tests all 16 token counts from 33 through 48 and M=49, 56 and 64 on 17 wide model projections. It also tests M=33, 40, 48, 49, 56 and 64 on 34 additional projections. Both R9700s run both capture orders, for 2,108 trials per compiler. Each trial checks the entire final output against the previous selector bit for bit and samples 32 output columns against FP32. Each timed graph rotates through at least 128 MiB of packed weights and scales. Three warmup rounds precede 13 paired rounds, each timing three replays with HIP events. The measurements include activation quantization, the projection, scaling and BF16 output.

Both compilers passed the [two-stream counter checks](check_counters.py) and [overlap checks](check_overlap.py). The local vLLM checkout passed 105 focused tests and 597 dynamic full-graph calls. The Qwen3-4B smoke test measured negative log likelihood of 1.57762 with FlyDSL and 1.57051 with emulation, matching the previous run.

## Reproduce

Run `python dispatch.py --midrows` and `python midrows_search.py` in this directory to regenerate the tables from the archives. For new GPU measurements follow the [checkpoint setup](README.md#reproduce). Set `weights` to the checkpoint directory, `vllm` to the tuned checkout and `run` to a separate absolute directory for each compiler. The [control patch](midrows-control.patch) restores the previous selector and WMMA kernel in a copy.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/midrows-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in rowwaves-control grid-control ba-control kva-control interleave-control reciprocal-control chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python audit.py "$run/extra" --midrows
HIP_VISIBLE_DEVICES=0 python check_counters.py
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --retile --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_midrows.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

With both runs complete, use `python dispatch.py --midrows --data "$run041" "$run055" --backend "$backend"` to update the catalog archive.
