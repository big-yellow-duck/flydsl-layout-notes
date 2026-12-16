# R9700 · Initializing split-K counters during FP8 conversion

[Next comparison · Paired LDS reduction](pairs.md)

To restore this version from the next checkout, apply [pairs-control.patch](pairs-control.patch) in a copy of the `rdna4` directory.

[Batch and projection tables](counters-tables.md) · [Per-shape CSV](gfx1201-vllm-counters.csv) · [Graph samples and ISA](gfx1201-vllm-counters.json.gz) · [Search and checks](gfx1201-vllm-counters-search.json.gz)

Two changes affect 15 of the [399 BF16 layer cases](README.md). The converter initializes the global split-K counters, and the selector changes how two projections divide their K reduction at M=64. Together they cut geometric mean time on the affected cases by **3.49% and 3.11%** on FlyDSL 0.4.1 and 0.5.5 respectively, compared with the [previous selector](streaming.md). The paired comparisons favored the new schedules in 14/15 cases on 0.4.1 and 15/15 on 0.5.5.

## What changed

Global split-K divides a reduction among workgroups. Each thread publishes its partial result, then increments a counter shared with the corresponding threads in the other partitions. The last arrival combines those results. Each call needs all its counters reset before the WMMA kernel runs.

Previously the BF16 layer launched FP8 conversion, cleared a new counter buffer, then ran WMMA. Now it allocates uninitialized counters for that call. Converter lanes write four adjacent zeros after loading BF16 and before finding the row maximum. The next kernel on the same stream sees the initialized counters. The clear itself preserves the tile and order of reduction. No global workspace or new tuning parameter is needed.

For example, at M=33, N=5120, K=8192, the converter uses 256 threads per row, giving 8,448 lanes. WMMA uses 80 output groups with 128 counters each, or 10,240 counters. One zero per lane would miss 1,792 counters. Four per lane cover the full buffer. The counter count is a multiple of 32, so the final vector cannot cross the end. The launch checks capacity, and the compiled conversion cache distinguishes calls that clear counters. The length remains dynamic.

Prepared FP8, FP16, fallback conversion, row-split calls and grids with insufficient capacity retain a separate clear whenever global split-K needs one. Workgroup split-K reduces locally and needs no global counters.

### Selecting the partition strategy

In a separate run with the counter change alone, all 399 cases matched bitwise. All 13 original global split-K cases improved, with geometric mean savings of 3.04% and 2.88% on FlyDSL 0.4.1 and 0.5.5. They won 153 of 156 additional paired runs. With that lower launch cost, we compared global and workgroup splits again. Both changes require the optimized BF16 conversion path, N divisible by 64 and M=33–64.

| K | N | Work per tile | Result in the boundary sweep |
| ---: | ---: | --- | --- |
| 2048 | 4608–5120 | Two workgroups divide K for each 64×64 tile. With four waves along N, 72–80 output tiles produce 144–160 workgroups. | Faster in 24/24 checks across both compilers |
| 5120 | 6656–7168 | Each 64×32 tile uses two K partitions in one workgroup. Four waves per partition reuse the decoded weights across rows and read FP8 inputs directly. | Faster in 23/24 checks. M=48 at N=7168 was 0.38% slower on 0.4.1. |

The catalog includes N=5120 at K=2048 and N=7168 at K=5120. Only their M=64 cases change reduction order. The first joins the global split-K path, bringing the number of catalog cases using the new clear to 14. The second needs no global counters.

### Fallback inputs

FP16 and BF16 inputs with a storage offset that is not a multiple of eight elements use the existing vLLM converter. Applying the new K=2048 global split to these inputs caused regressions in all 24 checks at N=5120. Median FP16 latency rose 3.76% on 0.4.1 and 6.42% on 0.5.5. For BF16 offset by one element the increases were 4.77% and 8.57%. At K=5120 the local split also had mixed results on these inputs. Both ranges keep the previous schedules for fallback conversion.

The `fallback` series tested M=33, 48 and 64 on each GPU for both retiled catalog projections, with 19 paired rounds. The `guards` series checks that the deployed fallback matches the previous outputs exactly in eager execution and graph replay. All 48 checks passed.

## All 399 cases

The [catalog](README.md) spans 19 projections and 21 batch sizes. Two R9700s split the projections. On the same card, each projection ran randomized graphs for the draft, the previous selector and the current selector. Each graph rotates through at least 128 MiB of weights with two input buffers. We timed 13 rounds after three warmups, with three replays through M=128 and one thereafter. Latency includes per-token FP8 conversion and BF16 output. Time changes use geometric means of paired ratios. Roofline columns show medians.

| FlyDSL | Time vs draft | Time vs previous | Changed 15 | Wide M=64 | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.6% | -0.15% | -3.49% | -2.31% | 79.2% | 90.4% | 179 | 293 |
| 0.5.5 | -19.8% | -0.09% | -3.11% | -1.74% | 80.4% | 90.6% | 179 | 295 |

With the 384 unchanged cases held fixed, the aggregate time change is -0.13% and -0.12%. Small shifts in unchanged timings can move cases across the threshold. The [ideal reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses streaming bandwidth and a register loop that includes decode and group scaling. For 125 cases, reaching 85% of ideal would require exceeding that measured reference.

| FlyDSL | Shapes | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 36.4% | 0/42 | 49.8% | 0/42 |
| 0.4.1 | M=1–16 | 90.3% | 167/204 | 91.3% | 172/204 |
| 0.4.1 | M=32 | 86.4% | 10/17 | 87.3% | 10/17 |
| 0.4.1 | M=64 | 77.7% | 2/17 | 78.7% | 2/17 |
| 0.4.1 | M=128 | 47.0% | 0/17 | 86.2% | 9/17 |
| 0.4.1 | M ≥ 256 | 35.5% | 0/102 | 93.5% | 100/102 |
| 0.5.5 | N ≤ 1024 | 37.3% | 1/42 | 50.0% | 1/42 |
| 0.5.5 | M=1–16 | 90.0% | 167/204 | 91.1% | 171/204 |
| 0.5.5 | M=32 | 87.0% | 10/17 | 88.0% | 10/17 |
| 0.5.5 | M=64 | 77.6% | 1/17 | 78.6% | 2/17 |
| 0.5.5 | M=128 | 48.5% | 0/17 | 87.1% | 11/17 |
| 0.5.5 | M ≥ 256 | 36.1% | 0/102 | 96.0% | 100/102 |

## Individual results for the 15 changed cases

Times are median microseconds per layer. Changes use medians of paired ratios, which can differ from ratios of the displayed medians.

| FlyDSL | M | N | K | Previous | New | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 64 | 2048 | 8192 | 26.75 | 24.60 | -8.40% | 68.3% | 63.5% → 69.1% |
| 0.4.1 | 64 | 4096 | 14336 | 72.82 | 70.74 | -3.33% | 78.2% | 76.7% → 79.0% |
| 0.4.1 | 128 | 4096 | 14336 | 133.18 | 129.65 | -2.30% | 45.5% | 76.9% → 79.0% |
| 0.4.1 | 64 | 5120 | 14336 | 90.41 | 88.00 | -2.50% | 77.7% | 76.6% → 78.7% |
| 0.4.1 | 64 | 5120 | 2048 | 19.67 | 17.75 | -9.23% | 60.0% | 54.7% → 60.6% |
| 0.4.1 | 64 | 5120 | 32768 | 192.13 | 190.20 | -1.28% | 81.5% | 81.6% → 82.4% |
| 0.4.1 | 64 | 5120 | 17408 | 108.95 | 106.77 | -1.99% | 77.6% | 77.0% → 78.5% |
| 0.4.1 | 64 | 5120 | 6144 | 43.89 | 40.96 | -6.52% | 73.0% | 68.9% → 73.9% |
| 0.4.1 | 128 | 5120 | 14336 | 155.04 | 153.33 | -1.34% | 47.2% | 86.6% → 87.6% |
| 0.4.1 | 128 | 5120 | 32768 | 342.00 | 338.02 | -1.07% | 48.1% | 85.6% → 86.6% |
| 0.4.1 | 128 | 5120 | 17408 | 193.62 | 189.11 | -2.25% | 46.2% | 84.2% → 86.2% |
| 0.4.1 | 128 | 5120 | 6144 | 72.91 | 70.90 | -3.73% | 45.4% | 78.9% → 81.2% |
| 0.4.1 | 64 | 7168 | 5120 | 51.99 | 50.02 | -4.39% | 69.4% | 67.6% → 70.2% |
| 0.4.1 | 128 | 7168 | 5120 | 81.84 | 79.17 | -3.90% | 47.0% | 82.0% → 84.8% |
| 0.4.1 | 128 | 8192 | 28672 | 470.72 | 468.87 | +0.34% | 47.2% | 87.1% → 87.4% |
| 0.5.5 | 64 | 2048 | 8192 | 26.63 | 24.43 | -8.82% | 68.7% | 63.8% → 69.6% |
| 0.5.5 | 64 | 4096 | 14336 | 72.59 | 70.25 | -3.34% | 78.7% | 77.0% → 79.6% |
| 0.5.5 | 128 | 4096 | 14336 | 123.01 | 120.69 | -1.72% | 48.9% | 83.3% → 84.9% |
| 0.5.5 | 64 | 5120 | 14336 | 90.74 | 88.10 | -2.23% | 77.6% | 76.3% → 78.6% |
| 0.5.5 | 64 | 5120 | 2048 | 18.46 | 17.65 | -4.27% | 60.3% | 58.3% → 61.0% |
| 0.5.5 | 64 | 5120 | 32768 | 191.78 | 187.86 | -1.25% | 82.5% | 81.7% → 83.4% |
| 0.5.5 | 64 | 5120 | 17408 | 108.77 | 106.69 | -1.92% | 77.6% | 77.1% → 78.6% |
| 0.5.5 | 64 | 5120 | 6144 | 44.05 | 41.23 | -6.30% | 72.5% | 68.7% → 73.4% |
| 0.5.5 | 128 | 5120 | 14336 | 152.54 | 149.16 | -1.73% | 48.5% | 88.0% → 90.0% |
| 0.5.5 | 128 | 5120 | 32768 | 325.40 | 327.61 | -0.19% | 49.6% | 90.0% → 89.3% |
| 0.5.5 | 128 | 5120 | 17408 | 191.94 | 185.77 | -2.79% | 47.0% | 85.0% → 87.8% |
| 0.5.5 | 128 | 5120 | 6144 | 71.53 | 69.75 | -4.10% | 46.1% | 80.5% → 82.5% |
| 0.5.5 | 64 | 7168 | 5120 | 52.51 | 50.67 | -2.67% | 68.5% | 66.9% → 69.3% |
| 0.5.5 | 128 | 7168 | 5120 | 81.14 | 77.86 | -3.84% | 47.7% | 82.7% → 86.2% |
| 0.5.5 | 128 | 8192 | 28672 | 443.13 | 440.90 | -1.08% | 50.2% | 92.5% → 92.9% |

## Repeatability

Each case ran three more times per GPU with freshly captured graphs, the same seeds and 13 randomized timing rounds. The new path was faster in 175 of 180 comparisons. The largest increase in time was 4.08%. These repeats are separate from the catalog results. The 0.34% slowdown in the main 0.4.1 run at M=128, N=8192 and K=28672 did not persist. Four of six repeats improved with a median time reduction of 0.46%.

| FlyDSL | M | N | K | Faster runs | Median change | Range |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0.4.1 | 64 | 2048 | 8192 | 6/6 | -8.56% | -9.25% to -7.83% |
| 0.4.1 | 64 | 4096 | 14336 | 6/6 | -3.07% | -3.85% to -1.99% |
| 0.4.1 | 64 | 5120 | 2048 | 6/6 | -8.33% | -9.05% to -7.39% |
| 0.4.1 | 64 | 5120 | 6144 | 6/6 | -5.28% | -5.57% to -4.94% |
| 0.4.1 | 64 | 5120 | 14336 | 6/6 | -2.20% | -2.39% to -1.88% |
| 0.4.1 | 64 | 5120 | 17408 | 6/6 | -2.15% | -2.44% to -1.49% |
| 0.4.1 | 64 | 5120 | 32768 | 6/6 | -1.22% | -1.59% to -0.86% |
| 0.4.1 | 64 | 7168 | 5120 | 5/6 | -3.44% | -3.96% to +4.08% |
| 0.4.1 | 128 | 4096 | 14336 | 6/6 | -1.09% | -2.33% to -0.72% |
| 0.4.1 | 128 | 5120 | 6144 | 6/6 | -3.82% | -4.13% to -3.36% |
| 0.4.1 | 128 | 5120 | 14336 | 6/6 | -1.76% | -2.21% to -1.14% |
| 0.4.1 | 128 | 5120 | 17408 | 6/6 | -1.76% | -1.96% to -0.93% |
| 0.4.1 | 128 | 5120 | 32768 | 5/6 | -0.81% | -2.19% to +0.12% |
| 0.4.1 | 128 | 7168 | 5120 | 6/6 | -3.59% | -4.24% to -2.63% |
| 0.4.1 | 128 | 8192 | 28672 | 4/6 | -0.46% | -2.06% to +0.28% |
| 0.5.5 | 64 | 2048 | 8192 | 6/6 | -8.46% | -9.34% to -7.49% |
| 0.5.5 | 64 | 4096 | 14336 | 6/6 | -2.88% | -4.01% to -2.66% |
| 0.5.5 | 64 | 5120 | 2048 | 6/6 | -4.20% | -4.73% to -3.59% |
| 0.5.5 | 64 | 5120 | 6144 | 6/6 | -5.31% | -6.38% to -5.10% |
| 0.5.5 | 64 | 5120 | 14336 | 6/6 | -2.27% | -2.60% to -1.99% |
| 0.5.5 | 64 | 5120 | 17408 | 6/6 | -1.60% | -2.15% to -1.08% |
| 0.5.5 | 64 | 5120 | 32768 | 6/6 | -1.18% | -1.38% to -0.94% |
| 0.5.5 | 64 | 7168 | 5120 | 6/6 | -3.00% | -3.52% to -1.91% |
| 0.5.5 | 128 | 4096 | 14336 | 6/6 | -2.28% | -2.88% to -1.77% |
| 0.5.5 | 128 | 5120 | 6144 | 6/6 | -3.71% | -3.82% to -3.42% |
| 0.5.5 | 128 | 5120 | 14336 | 6/6 | -1.59% | -2.10% to -1.44% |
| 0.5.5 | 128 | 5120 | 17408 | 6/6 | -1.86% | -2.41% to -0.09% |
| 0.5.5 | 128 | 5120 | 32768 | 6/6 | -0.97% | -1.58% to -0.26% |
| 0.5.5 | 128 | 7168 | 5120 | 6/6 | -3.09% | -3.90% to -2.64% |
| 0.5.5 | 128 | 8192 | 28672 | 5/6 | -0.65% | -1.42% to +0.62% |

## Distance to 85%

For the 17 wider M=64 projections, median fused efficiency rose from 77.0% to 78.7% on 0.4.1 and from 77.1% to 78.6% on 0.5.5. These are the five lowest on FlyDSL 0.5.5. The last column shows how much more latency each layer must save to reach 85% of the measured fused reference.

| N | K | Current µs | Fused | Remaining µs |
| ---: | ---: | ---: | ---: | ---: |
| 5120 | 2048 | 17.65 | 61.0% | 4.99 |
| 7168 | 5120 | 50.67 | 69.3% | 9.34 |
| 2048 | 8192 | 24.43 | 69.6% | 4.43 |
| 8192 | 3840 | 42.63 | 71.3% | 6.85 |
| 6144 | 4096 | 33.65 | 72.6% | 4.91 |

## Validation

* Both compilers passed sampled FP32 checks on all 399 cases. All 397 cases that retained the same summation order matched the previous selector bitwise. [Full-output comparisons](check_columns.py) covered 312 boundary cases and 150 fused cases per compiler. A separate 576-case check per compiler covered every M=33–64 at all 18 selected widths. Relative L2 error stayed below 0.18%.
* [ISA checks](audit.py) covered 85 activation or fused kernels and 106 WMMA kernels per compiler. All 382 had zero VGPR spills, SGPR spills, scratch instructions and private segment bytes. All 12 converter variants that clear counters per compiler zeroed prefilled buffers and matched the FP8 bytes and token scales from vLLM.
* [Two-stream checks](check_counters.py) exercised two independent graphs and eager calls with changing inputs for 64 iterations on four shapes. All 1,024 outputs per compiler matched the separate-clear reference. Guard words beyond the counter buffer stayed intact.
* The backend passed 84 targeted tests and 385 dynamic full-graph calls. A Qwen3-4B smoke test on 16 sequences of length 256 gave mean token negative log likelihood of 1.577625 for FlyDSL and 1.570515 for emulation, unchanged from the last pass.

## Search archive

All 671 candidate builds passed the spill and scratch checks. See the [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) for the schedule search. In the archive `13` denotes FlyDSL 0.5.5 and `41` denotes 0.4.1. Pair samples by GPU, M, N, K and round. Index `i=-1` is the control. The `after13` and `edge` screens compare with the new clear enabled. Earlier series use the previous selector. Other indices reference the ISA entries. `repeat` keys end with the compiler suffix and GPU index. `cols`, `grid` and `fused` hold full-output checks. `counter_only` and `counter_repeats` retain the separate initialization experiment.

| Series | Builds | Measured rounds | Experiment |
| --- | ---: | ---: | --- |
| rows13 | 194 | 11 | Wave shapes, shared or direct activations and local K reductions on six projections |
| sweep13 | 104 | 13 | Local K partitions, unrolling, swizzles and cache policies on four projections |
| wide13 | 65 | 17 | Direct activation loads with 2 or 4 local K partitions across 17 projections |
| clear13, clear41 | 66 each | 15 | Six ways to clear counters across 11 converter variants |
| after13 | 116 | 17 | Recheck two and four global partitions and selected local schedules against the new clear |
| edge13, edge41 | 30 each | 21 | Check the two best projection families at five widths each and M=33, 48, 56 and 64 |

All screening runs used three warmups. The clear trials used two replays per round, the others three. Variants 1–3 zero one counter per lane before loading BF16, after loading it or after FP8 packing. Variants 4–6 zero four counters in the same positions. Variant 5 won all 13 comparisons on each compiler, with geometric mean savings of 2.96% and 2.83% in the screen.

## Replay

The timing archive records the source hashes from the catalog run. The [measurement patch](counters-measured.patch) restores the host code used for those timings when applied in a copy of the NVFP4 backend directory. The only subsequent change restricts the two new schedules to the optimized BF16 path. The activation and WMMA kernels are identical. We verified that the deployed BF16 selector retains the measured schedules across 9,473 shape combinations, including all 399 catalog cases. The search archive records the deployed hashes under `deployed_sha256`.

Run `python dispatch.py --counters` here to validate the archive and regenerate the CSV and tables on CPU. For GPU replay set `vllm` to the checkout containing this version, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory per compiler. The [control patch](counters-control.patch) recreates the previous kernels in a separate package. The comparison calls those kernels directly.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/counters-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/counters.jsonl" --counters
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/fused.jsonl"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/grid.jsonl" --partitions
HIP_VISIBLE_DEVICES=0 python check_counters.py
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --retile --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs use `python dispatch.py --counters --data "$run041" "$run055" --backend "$backend"`.
