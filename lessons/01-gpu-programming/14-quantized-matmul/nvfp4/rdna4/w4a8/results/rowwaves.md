# R9700 · Two row waves per K partition

[Next comparison · Tiles for M=33–64](midrows.md)

To replay this version from the next checkout, apply [midrows-control.patch](midrows-control.patch) in a copy of the `rdna4` directory.

[Full 399-case catalog](rowwaves-tables.md) · [CSV](gfx1201-vllm-rowwaves.csv) · [Tuning and independent trials](rowwaves-trials.md) · [Catalog graphs and ISA](gfx1201-vllm-rowwaves.json.gz) · [Search data](gfx1201-vllm-rowwaves-search.json.gz)

At M=64 the Qwen3 14B QKV layer took **0.70% less time on FlyDSL 0.4.1 and 3.32% less on 0.5.5** than with the [previous selector](grid.md). The change applies to BF16 input across a range of output widths and reduction depths. Just one of the 399 catalog cases lands in that range.

| FlyDSL | M | N | K | Previous µs | New µs | Time change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 64 | 7168 | 5120 | 50.71 | 50.65 | -0.70% | 68.5% | 69.3% → 69.4% |
| 0.5.5 | 64 | 7168 | 5120 | 50.57 | 48.84 | -3.32% | 71.1% | 69.5% → 71.9% |

The paired measurements include activation quantization, NVFP4 projection, scaling and BF16 output. Each time change uses the median of paired ratios, which can differ from the ratio of the medians shown.

## Why the schedule changed

For N=7168, a single row tile gives 224 workgroups of 32 columns. Within each group two sets of waves process contiguous halves of K and combine the partial sums in LDS. The new schedule keeps this reduction order on QKV.

| Per workgroup at N=7168 and K=5120 | Previous | New |
| --- | ---: | ---: |
| Output tile | 64 × 32 | 64 × 32 |
| K partitions | 2 | 2 |
| Row waves per partition | 4 | 2 |
| Output rows per wave | 16 | 32 |
| Threads | 256 | 128 |
| K values per stage | 128 | 64 |
| Stages unrolled | 1 | 2 |
| Buffers for decoded weights | 1 | 2 |

Each wave now uses its decoded weight fragment for twice as many rows. The two K64 buffers occupy the same space as one K128 buffer. The extra accumulators cost registers. The selector uses existing kernel options and adds no launch, workspace or tuning parameter. Input conversion and the packed weight layout stay the same.

| FlyDSL | VGPRs per lane | SGPRs per wave | LDS bytes | Spills |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 110 → 213 | 34 → 42 | 16,896 | 0 |
| 0.5.5 | 98 → 204 | 28 → 42 | 16,896 | 0 |

## Where the tile wins

The BF16 fast conversion path uses the tile for M=33–64, with N divisible by 64 and K divisible by 256. K must also admit a supported conversion vector. The two regions have different limits.

* **4096 < N ≤ 5120.** Use it for 2048 ≤ K < 6144. Keep global split-K for K=2048 and N ≥ 4608, where the conversion launch clears the counters.
* **6144 < N ≤ 7168.** Use it for 2048 ≤ K ≤ 16384 except K=8192. At that depth the older compiler lost time at all five widths tested in the fine sweep.

FP16 inputs, unsupported BF16 conversion sizes and unaligned input offsets keep their previous schedules. The trial tables include candidate timings on some fallback shapes, but those shapes are excluded from the selected counts.

The [width and depth sweeps](rowwaves-trials.md#dispatch-boundaries) tested M=33, 48, 56 and 64. The table counts distinct shapes in the selected region. For repeated points we use the median ratio at each shape, then take the geometric mean across shapes. These data guided selection.

| FlyDSL | Distinct N and K pairs | Faster shapes | Mean change | Worst change |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 161 | 644/644 | -5.75% | -1.48% |
| 0.5.5 | 161 | 644/644 | -8.30% | -2.57% |

At K=5120, increasing N from 7168 to 7232 raises the grid from 224 to 226 workgroups and reverses the gain. The table shows the candidate even where the selector keeps the old schedule. For overlapping measurements we use the finer sweep (f) then the first boundary sweep (d).

| FlyDSL | N | K | Candidate groups | Faster sizes | Mean change | Worst change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 5120 | 5120 | 160 | 4/4 | -6.53% | -5.99% |
| 0.4.1 | 5184 | 5120 | 162 | 0/4 | +3.77% | +4.57% |
| 0.4.1 | 6144 | 5120 | 192 | 0/4 | +3.43% | +3.95% |
| 0.4.1 | 6208 | 5120 | 194 | 4/4 | -5.05% | -4.36% |
| 0.4.1 | 7168 | 5120 | 224 | 4/4 | -2.35% | -1.01% |
| 0.4.1 | 7232 | 5120 | 226 | 0/4 | +11.58% | +13.34% |
| 0.4.1 | 7168 | 8192 | 224 | 0/4 | +2.38% | +3.02% |
| 0.4.1 | 6144 | 4096 | 192 | 0/4 | +4.66% | +5.29% |
| 0.4.1 | 8192 | 3840 | 256 | 0/4 | +13.67% | +16.17% |
| 0.5.5 | 5120 | 5120 | 160 | 4/4 | -5.73% | -5.29% |
| 0.5.5 | 5184 | 5120 | 162 | 4/4 | -0.41% | -0.08% |
| 0.5.5 | 6144 | 5120 | 192 | 1/4 | +0.16% | +0.67% |
| 0.5.5 | 6208 | 5120 | 194 | 4/4 | -8.67% | -8.27% |
| 0.5.5 | 7168 | 5120 | 224 | 4/4 | -5.18% | -4.44% |
| 0.5.5 | 7232 | 5120 | 226 | 0/4 | +13.15% | +14.62% |
| 0.5.5 | 7168 | 8192 | 224 | 4/4 | -2.36% | -1.48% |
| 0.5.5 | 6144 | 4096 | 192 | 1/4 | +0.99% | +1.51% |
| 0.5.5 | 8192 | 3840 | 256 | 0/4 | +14.63% | +16.41% |

## Independent repeats

We ran [new inputs](repeat_rowwaves.py) on both GPUs in both capture orders. At N=7168 and K=5120 this covers every M from 33 through 64. Other shapes check the limits and interior of each region. Each trial used 13 measured graph rounds after three warmups, with two alternating inputs and at least 128 MiB of packed weights and scales. Each shape contributes one median across four trials. Across all 116 shapes the geometric mean latency fell 7.32% on 0.4.1 and 7.86% on 0.5.5.

| FlyDSL | Projection | Faster shapes | Mean change | Worst change |
| --- | --- | ---: | ---: | ---: |
| 0.4.1 | Qwen3 14B QKV | 32/32 | -10.83% | -6.72% |
| 0.4.1 | Other N ≤ 5120 | 40/40 | -6.88% | -3.04% |
| 0.4.1 | Other N > 6144 | 44/44 | -5.09% | -2.19% |
| 0.5.5 | Qwen3 14B QKV | 32/32 | -8.27% | -6.37% |
| 0.5.5 | Other N ≤ 5120 | 40/40 | -8.58% | -5.13% |
| 0.5.5 | Other N > 6144 | 44/44 | -6.89% | -3.42% |

All 116 sizes had a lower median ratio on both compilers. Individual trials can still vary.

| FlyDSL | QKV rows | Faster trials | Median change | Trial range |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 33 | 4/4 | -8.75% | -12.58% to -5.73% |
| 0.4.1 | 40 | 4/4 | -18.73% | -20.63% to -15.06% |
| 0.4.1 | 48 | 4/4 | -11.45% | -11.92% to -10.04% |
| 0.4.1 | 56 | 4/4 | -9.51% | -11.24% to -6.60% |
| 0.4.1 | 63 | 4/4 | -6.99% | -10.65% to -6.60% |
| 0.4.1 | 64 | 4/4 | -6.72% | -9.33% to -5.44% |
| 0.5.5 | 33 | 4/4 | -8.54% | -9.95% to -6.81% |
| 0.5.5 | 40 | 4/4 | -11.99% | -15.14% to -8.49% |
| 0.5.5 | 48 | 4/4 | -8.03% | -10.04% to -6.78% |
| 0.5.5 | 56 | 4/4 | -7.75% | -8.08% to -6.48% |
| 0.5.5 | 63 | 4/4 | -6.81% | -7.24% to -6.33% |
| 0.5.5 | 64 | 4/4 | -6.73% | -7.33% to -6.35% |

For shapes that previously used one K partition, the new order of FP32 additions can affect rounding. Each repeat compared every output element with the previous K128 implementation configured for the same two K halves. All matched bit for bit. For QKV, the previous production schedule also matched bit for bit. The maximum sampled relative L2 error against FP32 in these repeats was 0.001756.

### Matching the catalog protocol

The two-way repeats above time one replay per sample. The main catalog also times the draft in the same randomized round and uses three replays per sample at M=64. To check how sensitive the QKV result is to the run, we repeated that three-way measurement with the original synthetic weights and inputs, then four new seeds. Each seed ran in both capture orders on each GPU. These repeats use separate graph captures. We retain the original catalog measurements in the coverage figures.

| FlyDSL | Weights and inputs | Faster trials | Median change | Trial range |
| --- | --- | ---: | ---: | ---: |
| 0.4.1 | All | 20/20 | -1.24% | -10.96% to -0.41% |
| 0.4.1 | Catalog seed | 4/4 | -1.62% | -4.18% to -0.46% |
| 0.4.1 | Other seeds | 16/16 | -1.24% | -10.96% to -0.41% |
| 0.5.5 | All | 20/20 | -5.77% | -9.52% to -4.34% |
| 0.5.5 | Catalog seed | 4/4 | -5.07% | -5.69% to -4.63% |
| 0.5.5 | Other seeds | 16/16 | -6.76% | -9.52% to -4.34% |

All 40 comparisons favored the new tile. The three-way medians are smaller gains than in the two-way replay, especially on 0.4.1. The experiments differ in seeds, captures, controls and replay count, so they do not isolate the cause of the difference.

## Roofline across 399 cases

The [ideal reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses the card’s measured streaming bandwidth and the NVFP4 decode, WMMA and scaling loop. Both count logical tensor sizes. The fixed column holds all 398 unchanged cases at a time ratio of one. Qwen3 14B QKV at M=64 remains below 85% of both references. Any change in coverage comes from timing variation on unchanged cases.

| FlyDSL | Time vs draft | Time vs previous | Time vs previous, fixed | Time on QKV M=64 | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -21.1% | +0.01% | -0.002% | -0.70% | 78.9% | 90.4% | 177 | 292 |
| 0.5.5 | -20.3% | +0.01% | -0.008% | -3.32% | 80.5% | 91.0% | 180 | 295 |

| FlyDSL | Cases | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 38.6% | 0/42 | 50.6% | 0/42 |
| 0.4.1 | M=1–16 | 90.2% | 165/204 | 91.2% | 172/204 |
| 0.4.1 | M=32 | 87.0% | 10/17 | 87.9% | 10/17 |
| 0.4.1 | M=64 | 77.8% | 2/17 | 78.8% | 2/17 |
| 0.4.1 | M=128 | 46.6% | 0/17 | 85.6% | 9/17 |
| 0.4.1 | M ≥ 256 | 35.4% | 0/102 | 94.0% | 99/102 |
| 0.5.5 | N ≤ 1024 | 39.3% | 1/42 | 51.1% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 167/204 | 91.1% | 170/204 |
| 0.5.5 | M=32 | 87.1% | 10/17 | 88.1% | 11/17 |
| 0.5.5 | M=64 | 78.2% | 2/17 | 79.2% | 2/17 |
| 0.5.5 | M=128 | 48.7% | 0/17 | 88.0% | 11/17 |
| 0.5.5 | M ≥ 256 | 36.2% | 0/102 | 96.4% | 100/102 |

### Remaining gaps

The last column sums latency above the 85% fused budget assuming one call to each listed case. A serving workload has its own mix. Wide projections have N > 1024.

| FlyDSL | Cases | Count | Below 85% ideal | Below 85% fused | Total µs to save for 85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | KV-A | 21 | 21 | 21 | 338.3 |
| 0.4.1 | BA | 21 | 21 | 21 | 97.0 |
| 0.4.1 | Wide M ≤ 32 | 221 | 46 | 39 | 61.7 |
| 0.4.1 | Wide M=64 | 17 | 15 | 15 | 99.7 |
| 0.4.1 | Wide M=128–256 | 34 | 34 | 10 | 55.7 |
| 0.4.1 | Wide M ≥ 512 | 85 | 85 | 1 | 0.8 |
| 0.5.5 | KV-A | 21 | 21 | 21 | 298.3 |
| 0.5.5 | BA | 21 | 20 | 20 | 92.9 |
| 0.5.5 | Wide M ≤ 32 | 221 | 44 | 40 | 57.6 |
| 0.5.5 | Wide M=64 | 17 | 15 | 15 | 84.3 |
| 0.5.5 | Wide M=128–256 | 34 | 34 | 8 | 32.7 |
| 0.5.5 | Wide M ≥ 512 | 85 | 85 | 0 | 0.0 |

| FlyDSL | M | N | K | Layer µs | Ideal | Fused | µs to save for 85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 8192 | 576 | 7168 | 661.32 | 30.5% | 69.7% | 118.94 |
| 0.4.1 | 4096 | 576 | 7168 | 344.22 | 29.9% | 67.0% | 73.03 |
| 0.4.1 | 2048 | 576 | 7168 | 185.07 | 28.7% | 62.3% | 49.48 |
| 0.4.1 | 4096 | 96 | 5120 | 101.57 | 66.2% | 66.9% | 21.66 |
| 0.4.1 | 1024 | 576 | 7168 | 86.93 | 32.7% | 66.3% | 19.14 |
| 0.4.1 | 8192 | 96 | 5120 | 177.77 | 75.4% | 76.2% | 18.48 |
| 0.5.5 | 8192 | 576 | 7168 | 645.11 | 31.3% | 71.5% | 102.73 |
| 0.5.5 | 4096 | 576 | 7168 | 334.39 | 30.7% | 68.9% | 63.20 |
| 0.5.5 | 2048 | 576 | 7168 | 179.86 | 29.6% | 64.1% | 44.27 |
| 0.5.5 | 4096 | 96 | 5120 | 100.23 | 67.0% | 67.8% | 20.33 |
| 0.5.5 | 8192 | 96 | 5120 | 176.27 | 76.0% | 76.8% | 16.97 |
| 0.5.5 | 1024 | 576 | 7168 | 82.43 | 34.5% | 69.9% | 14.64 |

## Remaining time on QKV

The [component graphs](kv_cost.py) timed BF16 conversion, WMMA on prepared FP8 inputs and the full layer separately on each card. These are independent medians. Cache state and launch overhead differ, so the two parts need not add up to the layer time. The last column compares prepared WMMA alone with the entire layer budget for 85% of the measured fused reference.

| FlyDSL | GPU | Convert µs | WMMA µs | Layer µs | 85% budget µs | WMMA minus budget µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 0 | 3.79 | 43.17 | 46.08 | 41.28 | +1.89 |
| 0.4.1 | 1 | 3.86 | 44.13 | 47.90 | 41.33 | +2.80 |
| 0.5.5 | 0 | 3.72 | 42.27 | 45.23 | 41.28 | +0.99 |
| 0.5.5 | 1 | 3.83 | 42.91 | 46.96 | 41.33 | +1.58 |

Even with inputs already converted, WMMA exceeded the full 85% fused budget by 0.99–2.80 µs. Removing conversion alone cannot close the measured gap here. The next useful comparison should reduce WMMA time or overlap conversion with the projection while reducing work in the projection itself.

## Validation

* Two R9700s split 19 projections × 21 token counts at TP=1. Six use checkpoint weights and thirteen use synthetic weights. Each main graph rotates at least 128 MiB of packed weights and scales. There are 13 randomized rounds after three warmups, with three graph replays through M=128 and one above.
* The [captured boundary checks](check_overlap.py) tested 52 prefill sizes with two input draws per size per compiler. They matched separate conversion and WMMA bit for bit. The maximum sampled relative L2 error against FP32 in the main catalog was 0.002040. Every catalog case retained the previous sampled error.
* All 388 production builds had zero VGPR spills, SGPR spills, scratch instructions and private bytes. We excluded search candidates with spills before timing.
* The vLLM checkout passed 101 focused tests and 562 dynamic full-graph calls. Qwen3-4B negative log likelihood was 1.57762 with this backend and 1.57051 with emulation. This smoke test covers backend integration. The separate QKV repeats exercise the changed tile.

## Reproduce

Run `python dispatch.py --rowwaves` and `python rowwaves_search.py` here to rebuild the CSV and both tables from the archives. For GPU replay, follow the [checkpoint setup](README.md#reproduce), set `weights` to the checkpoint directory and `vllm` to the tuned checkout. Use a separate absolute `run` directory for each compiler. The [control patch](rowwaves-control.patch) recovers the preceding selector.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/rowwaves-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in grid-control ba-control kva-control interleave-control reciprocal-control chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --retile --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_rowwaves.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_rowwaves.py "$weights" "$run" --index "$i" --catalog &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

For the component graphs run `HIP_VISIBLE_DEVICES=0 python kv_cost.py "$weights" "$run/wide-0.jsonl" --wide` and repeat with GPU 1 and a separate output file on each compiler.

With both runs complete, use `python dispatch.py --rowwaves --data "$run041" "$run055" --backend "$backend"` to regenerate the main archive.
