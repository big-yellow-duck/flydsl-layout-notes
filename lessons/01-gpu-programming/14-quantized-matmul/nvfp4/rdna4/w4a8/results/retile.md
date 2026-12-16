# R9700 · WMMA tile selection for medium batches

[Next pass on group-scale loads](scales.md)

[All batches](retile-tables.md) · [Per-shape CSV](gfx1201-vllm-retile.csv) · [Graph samples and ISA](gfx1201-vllm-retile.json.gz) · [Search and correctness checks](gfx1201-vllm-retile-search.json.gz)

Four of the 399 model cases changed schedules. All four were faster on both compilers. **None crossed the 85% threshold.** Over those four, the geometric mean reduction in BF16 layer time was 2.9% on FlyDSL 0.4.1 and 3.8% on 0.5.5. Holding the 395 unchanged cases fixed, the corresponding reductions over the catalog were 0.03% and 0.04%.

## Paired HIP graph timings

The [previous selector](eight.md), [draft](README.md) and new selector ran together on the same inputs. Times in microseconds are medians over 13 rounds. Each change uses the median of paired latency ratios, which can differ slightly from the ratio of the two medians. The [ideal roofline](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses the card’s streaming bandwidth and a register loop that includes decode and per-group scaling.

| FlyDSL | M | N | K | Previous µs | New µs | Time | Fused, previous → new | Ideal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 64 | 576 | 7168 | 13.24 | 12.54 | -5.3% | 39.5% → 41.7% | 41.3% |
| 0.4.1 | 256 | 576 | 7168 | 28.62 | 28.11 | -2.6% | 50.3% → 51.3% | 35.0% |
| 0.4.1 | 512 | 576 | 7168 | 50.56 | 49.39 | -1.8% | 57.0% → 58.3% | 32.4% |
| 0.4.1 | 64 | 5120 | 2048 | 19.52 | 19.13 | -1.7% | 55.1% → 56.3% | 55.7% |
| 0.5.5 | 64 | 576 | 7168 | 13.04 | 12.44 | -4.6% | 40.1% → 42.1% | 41.6% |
| 0.5.5 | 256 | 576 | 7168 | 28.14 | 27.36 | -2.8% | 51.2% → 52.7% | 35.9% |
| 0.5.5 | 512 | 576 | 7168 | 49.52 | 48.32 | -2.6% | 58.2% → 59.6% | 33.2% |
| 0.5.5 | 64 | 5120 | 2048 | 19.55 | 18.50 | -5.2% | 55.0% → 58.2% | 57.6% |

These are full BF16 input layers with per-token FP8 conversion and BF16 outputs. The [model catalog](catalog.py) uses Qwen checkpoint tensors where available and generated packed weights elsewhere. Both changed projections use generated weights. Preparation, serving and W4A4 input rounding are outside the graphs.

### Full catalog

Each row covers 19 projections at 21 batch sizes. Changes use geometric means, percentages of the two rooflines use medians, and coverage counts use the same 399 cases per compiler. As all changed cases stayed below the threshold, any movement in coverage comes from replay variation among unchanged schedules.

| FlyDSL | Time vs draft | Time vs previous | Changed four vs previous | Ideal | Fused | ≥85% fused, previous → new | ≥85% ideal, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -19.2% | -0.03% | -2.9% | 78.3% | 90.2% | 280 → 280 | 160 → 161 |
| 0.5.5 | -18.4% | -0.05% | -3.8% | 78.5% | 90.0% | 281 → 281 | 161 → 161 |

At M=64 the median measured fused percentages were 75.3% and 73.7% in compiler order. Reaching 85% on the median case would require cutting another 11.4% and 13.3% of layer time. The N=96 and N=576 projections alone accounted for 42 and 41 misses out of 42. For M=1, N=96, K=5120 the 85% ideal target allows about 0.53 µs. The [single-wave graph benchmark](launch.json) took 2.18 µs at that graph length.

### How much could activation reuse save?

A separate paired replay compares the full layer to the same WMMA schedule with FP8 inputs and token scales already available. Both columns use the **same BF16 layer time budget** to isolate the latency difference. The prepared result assumes another operation paid the full cost of conversion. The core’s own FP8 input payload would give a smaller memory budget.

| FlyDSL | M | BF16 layer | With prepared FP8 | Median time saved | ≥85% out of 19 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 32 | 87.1% | 91.7% | 5.7% | 10 → 14 |
| 0.4.1 | 64 | 76.2% | 84.6% | 8.8% | 3 → 9 |
| 0.4.1 | 128 | 88.0% | 91.7% | 6.0% | 12 → 15 |
| 0.5.5 | 32 | 87.4% | 91.8% | 6.1% | 10 → 16 |
| 0.5.5 | 64 | 73.9% | 82.8% | 8.9% | 2 → 4 |
| 0.5.5 | 128 | 87.4% | 90.8% | 6.5% | 10 → 14 |

These graphs required bitwise equality for the outputs. The difference includes the temporary buffer and cache effects of preparing the input. It cannot be interpreted as a standalone quantizer timing.

### M=64 time budget by projection

All times are in microseconds from the separate input reuse experiment. Replay conditions vary slightly from the three-way selector comparison above. The budget is the measured fused reference time divided by 0.85. The final column shows how much faster the prepared core would still have to run on 0.5.5, expressed as a fraction of its current time. Zero means it fits the budget if the activation is already available.

| N × K | Budget | Layer 0.4.1 | Core 0.4.1 | Layer 0.5.5 | Core 0.5.5 | Further cut on 0.5.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 × 5120 | 1.75 | 6.74 | 3.81 | 6.63 | 3.78 | 53.5% |
| 576 × 7168 | 6.16 | 12.74 | 9.45 | 12.81 | 9.49 | 35.1% |
| 2048 × 8192 | 19.99 | 27.14 | 23.72 | 27.41 | 24.08 | 17.0% |
| 4096 × 14336 | 65.75 | 74.51 | 64.50 | 75.61 | 67.31 | 2.3% |
| 5120 × 2048 | 12.66 | 19.00 | 16.20 | 18.76 | 15.95 | 20.6% |
| 5120 × 6144 | 35.60 | 43.98 | 38.12 | 44.34 | 38.96 | 8.6% |
| 5120 × 14336 | 81.44 | 90.89 | 81.32 | 92.58 | 83.57 | 2.6% |
| 5120 × 17408 | 98.63 | 107.18 | 95.69 | 110.00 | 99.83 | 1.2% |
| 5120 × 32768 | 184.35 | 196.97 | 182.22 | 197.53 | 184.50 | 0.1% |
| 6144 × 4096 | 28.74 | 33.16 | 30.05 | 33.49 | 30.77 | 6.6% |
| 7168 × 5120 | 41.33 | 49.62 | 46.01 | 51.64 | 47.75 | 13.4% |
| 8192 × 3840 | 35.78 | 39.46 | 36.30 | 41.65 | 38.23 | 6.4% |
| 8192 × 28672 | 254.24 | 256.09 | 245.72 | 266.80 | 254.54 | 0.1% |
| 14336 × 5120 | 81.34 | 83.87 | 77.43 | 86.13 | 80.11 | 0.0% |
| 16384 × 3072 | 57.23 | 61.77 | 57.48 | 62.77 | 58.64 | 2.4% |
| 16384 × 5120 | 92.90 | 112.37 | 99.69 | 108.42 | 95.83 | 3.1% |
| 28672 × 4096 | 130.70 | 129.66 | 125.38 | 132.85 | 129.07 | 0.0% |
| 34816 × 5120 | 195.80 | 192.51 | 187.40 | 191.38 | 186.91 | 0.0% |
| 51200 × 5120 | 287.73 | 271.86 | 266.36 | 281.42 | 276.04 | 0.0% |

For example, N=14336 and K=5120 fits the budget with prepared inputs on both compilers. N=5120 and K=2048 still takes 15.95 µs against a 12.66 µs budget on 0.5.5. For this projection, eliminating the whole conversion step would still leave 3.29 µs to save inside the multiplication. The N=96 budget at M=64 is already shorter than the single-wave graph measurement.

## What changed in the selector

**DeepSeek KV-A, N=576 and K=7168.** At M=48–64 each workgroup computes 32 rows and 16 columns. Four waves each consume 14 stages of 128 K values, with two stages per loop iteration. The old tile used eight waves and 64 values per stage. Both read the same weights. Four waves leave fewer partial results to combine in LDS.

At M=225–256, 353–384 and 481–512 each workgroup computes 64 rows and 16 columns, again with four K slices. These buckets leave at most 31 rows unused in the last pair of 64-row tiles. At M=257 and 320 the candidate lost on 0.5.5, so the rule keeps the old schedule there.

**QKV and other short reductions.** For 33–64 rows and N divisible by 64 the following rules use one K partition, swizzled LDS, 128 K values per stage and a weight cache modifier of 6. The first matching row wins. There is no new tuning parameter.

| K | N | Tile M × N | Waves M × N |
| ---: | --- | ---: | ---: |
| 2048, 3072 or 5120 | 4608–5120 | 64 × 32 | 4 × 1 |
| 5120 | 3072 | 64 × 32 | 4 × 1 |
| 2048 | 2048–12288 | 64 × 64 | 1 × 4 |
| 3072 | 4096–8192 | 64 × 64 | 1 × 4 |

For Qwen3 30B-A3B QKV at M=64, halving the tile width increases the workgroup count from 80 to 160. Four waves cover different rows and share decoded weights. This keeps the K summation order unchanged. The repack, FP8 conversion, WMMA kernel and scaling paths all match the previous selector.

## Selection and verification

The first six sweeps on 0.5.5 compiled 970 candidates. We excluded 23 for spills or scratch. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md#wmma-tiles-for-medium-batches-in-vllm) records rejected strategies, including a ten-wave tile that won on just one of the two cards at M=128.

The width sweep measured 44 projections per compiler, including generated widths outside the model catalog. The adopted rules matched 64 comparisons per compiler. They won 64 on 0.4.1 and 63 on 0.5.5, with median time reductions of 3.45% and 5.72%. The exception was M=33, N=6656, K=2048, up 0.48% on 0.5.5. In a 31-round repeat on the second R9700, this shape was effectively tied (+0.003% on 0.5.5, −0.09% on 0.4.1). The other 48 boundary checks were faster on both compilers. This sweep samples the width ranges. It does not guarantee an improvement at every intermediate N.

The narrow follow-up repeated identical inputs on each R9700, using 31 rounds per shape. All 12 tested cases covered by the new narrow rule improved in each of the four GPU and compiler combinations. The full catalog replay above was separate.

* Python 3.13.18, PyTorch 2.13, ROCm 10.1. One GPU handled each projection for both compilers. Each graph rotated through at least 128 MiB of prepared weights. We shuffled graph order each round, discarded three warmups and timed three graph replays per sample through M=128 and one for larger batches.
* The audit checked 106 standalone WMMA variants per compiler and reused 59 activation and fused audits after checking their source and dispatch. No selected variant showed VGPR or SGPR spills, scratch instructions or private segment bytes.
* Every catalog graph produced finite output. The comparison requires exact BF16 agreement with the previous selector for unchanged schedules and for the retiled QKV projection. Reducing different K slices can change FP32 rounding. All cases were checked at sampled coordinates against FP32 matrix products. The [all-column check](check_columns.py) covers every changed case directly from packed bytes. The worst relative L2 errors over complete outputs were 0.1670% and 0.1670% against a 0.5% limit.
* The vLLM checkout passed 57 focused tests and 133 dynamic full-graph calls. A Qwen3-4B prefill check over 16 sequences of 256 tokens gave mean token negative log likelihood of 1.577625 with FlyDSL and 1.570515 with emulation. This separate smoke test does not exercise the four changed catalog cases.

### Reading the search archive

Suffix 41 denotes FlyDSL 0.4.1 and 13 denotes 0.5.5. Indices are local to a sweep. Use index −1 for the previous selector and compare samples at matching M, N and K. The `isa` entries give the schedule, register counts and spill checks. The `rows` entries contain graph samples in microseconds.

| Sweep | Measured rounds | Candidate family |
| --- | ---: | --- |
| groups, cache, skinny | 13 | Tile geometry, cache modifiers and workgroup K slices |
| conv | 13 | Variant bits 1, 2 and 4 select 16-byte activation copies, FP32 scales in LDS and transposed scales |
| bigger | 13 | Variants 8–9 use K256, 10–13 use wider decoded stores, 12–13 also use transposed FP32 scales. Odd variants widen activation copies |
| ep | 13 | Variants 14–18 test early tensor and token scales, wave shuffles and loading scales before draining the pipeline |
| range | 23 | Width sweep over 44 projections |
| confirm | 31 | Nine projections with a reduced candidate set |
| near | 15 | Additional token counts using confirm schedules |
| again | 31 | Narrow shapes on each GPU, suffix −0 or −1 |
| edge | 31 | Boundary checks using range and confirm schedules |

The `columns` entries contain relative L2 error over all output elements for each changed case. The graph archive stores the input reuse measurements in `prepared`. The CSV includes the paired medians and the core-to-layer time ratio for these cases.

## Replay

Run `python dispatch.py --retile` here to validate the archive and regenerate the CSV and tables on CPU.

To replay this historical pass from the next checkout, first copy the backend and apply [scales-control.patch](scales-control.patch) inside the copy’s `rdna4` directory.

For new measurements set `vllm` to the checkout with these schedules, `weights` to the [checkpoint directory](README.md) and `run` to a fresh absolute directory for each compiler. The [control patch](retile-control.patch) reconstructs the eight-row selector in a separate package. The draft uses three earlier patches and the schedules in the initial archive.

```bash
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/retile-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
control="$PWD/eight-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/decode-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/previous.patch"
(cd "$run/draft" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/columns.jsonl" --retile
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --retile --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --prepared --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs, use `python dispatch.py --retile --data "$run041" "$run055" --backend "$backend"`.
