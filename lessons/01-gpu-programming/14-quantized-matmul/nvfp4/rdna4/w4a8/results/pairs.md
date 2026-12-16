# R9700 · Reducing pairs of columns in LDS

[Next comparison · Overlapping KV-A conversion](overlap.md)

To restore this version from the next checkout, apply [overlap-control.patch](overlap-control.patch) in a copy of its `rdna4` directory and [overlap-wrapper.patch](overlap-wrapper.patch) in the parent directory.

[Batch and projection tables](pairs-tables.md) · [Per-shape CSV](gfx1201-vllm-pairs.csv) · [Graph samples and ISA](gfx1201-vllm-pairs.json.gz) · [Search and checks](gfx1201-vllm-pairs-search.json.gz)

On the Qwen3.8-27B linear attention BA projection (N=96, K=5120), reducing two columns per lane cut BF16 layer time by **9.13% and 11.11%** at M=4096 and 8192 combined on FlyDSL 0.4.1 and 0.5.5 respectively. These are the only two of the [399 catalog cases](README.md) where the schedule differs from the [previous selector](counters.md). Both remain below 85% of the measured fused reference.

| FlyDSL | M | N | K | Previous µs | New µs | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 96 | 5120 | 114.99 | 106.29 | -7.50% | 63.2% | 59.1% → 63.9% |
| 0.4.1 | 8192 | 96 | 5120 | 207.01 | 184.84 | -10.73% | 72.5% | 65.4% → 73.3% |
| 0.5.5 | 4096 | 96 | 5120 | 114.50 | 102.81 | -10.00% | 65.4% | 59.3% → 66.1% |
| 0.5.5 | 8192 | 96 | 5120 | 205.73 | 181.01 | -12.20% | 74.0% | 65.8% → 74.8% |

Three additional runs per card used both R9700s for each shape. The range covers all six paired changes.

| FlyDSL | M | Faster runs | Median change | Range |
| --- | ---: | ---: | ---: | --- |
| 0.4.1 | 4096 | 6/6 | -9.49% | -10.01% to -8.93% |
| 0.4.1 | 8192 | 6/6 | -11.23% | -11.96% to -10.55% |
| 0.5.5 | 4096 | 6/6 | -9.97% | -9.98% to -9.71% |
| 0.5.5 | 8192 | 6/6 | -11.93% | -12.09% to -11.85% |

## Why pair columns

One workgroup converts 16 BF16 rows to FP8 and computes all 96 outputs in three passes of 32 columns. Twenty waves divide K, each covering 16 groups of 16 values. Each wave produces two N16 tiles per pass. Its lanes already hold FP32 partial sums for the same row in columns j and j+16.

Previously each lane stored the sums separately. After the barrier 512 threads each reduced one output over all 20 waves. The new layout stores each pair together at pair index `(wave * 8 + i) * 32 + lane`, where `i` is the WMMA row slot. After the barrier, wave `i` reads that slot from every wave. Its two half-waves cover rows `i` and `i + 8`. The 256 active threads reduce two outputs each in the same wave order. The final store still checks the row for partial batches.

The compiled prototype used 64-bit LDS loads and stores on both compilers. In the deployed kernel the VGPR count fell from 156 to 142 on 0.4.1 and from 158 to 143 on 0.5.5. LDS stayed at 42,304 bytes per workgroup. Weight layout, FP8 conversion, group and tensor scaling are unchanged. The selector derives the layout from the fused width and batch size and includes it in the compilation cache key.

## Where the schedule changes

The selector uses full-width fusion at M=456–512 and M ≥ 2688, previously 480–512 and M ≥ 2816. The shorter range keeps scalar reduction. Pairing there lost time at M=512. The smaller 32- and 48-column schedules are unchanged. In a separate boundary sweep we compared the previous and current selectors using all 486 weights per graph, one replay per round, three warmups and 11 randomized rounds. The new selector won all 53 sampled comparisons on each compiler.

| Sampled M | Batches | Change | Geometric mean time change, 0.4.1 | 0.5.5 |
| --- | ---: | --- | ---: | ---: |
| 456–479 | 24 | Fuse BF16 conversion and WMMA, scalar reduction | −4.32% | −6.85% |
| 2688–2815 | 15 | Fuse BF16 conversion and WMMA, paired reduction | −22.85% | −21.44% |
| 2816–16384 | 14 | Pair the existing fused reduction | −10.81% | −8.13% |

The first two ranges avoid writing and rereading an intermediate FP8 activation. Their reduction order can differ from the separate WMMA kernel. See the [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) for the rejected alternatives.

## Full catalog

Two R9700s split 19 projections, each with 21 batch sizes. The draft (`10a409c`), previous and current selectors ran on the same GPU for each case in randomized order. Each graph rotates at least 128 MiB of repacked weights with two activation buffers. The 13 measured rounds follow three warmups, with three replays through M=128 and one thereafter. Times include BF16 input, per-token conversion and BF16 output.

| FlyDSL | Time vs draft | Time vs previous | Holding 397 fixed | Changed two | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.6% | -0.07% | -0.048% | -9.13% | 79.5% | 90.5% | 176 | 290 |
| 0.5.5 | -19.9% | -0.04% | -0.059% | -11.11% | 79.5% | 90.3% | 178 | 291 |

Time changes use geometric means of paired ratios. Holding the unchanged cases fixed isolates the two changes from measurement noise. All threshold counts use the observed times. The first row per compiler covers two narrow projections and the remaining rows cover the 17 wider projections.

| FlyDSL | Shapes | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 36.5% | 0/42 | 49.9% | 0/42 |
| 0.4.1 | M=1–16 | 90.2% | 164/204 | 91.3% | 169/204 |
| 0.4.1 | M=32 | 86.5% | 10/17 | 87.4% | 10/17 |
| 0.4.1 | M=64 | 77.2% | 2/17 | 78.1% | 2/17 |
| 0.4.1 | M=128 | 46.7% | 0/17 | 85.1% | 10/17 |
| 0.4.1 | M ≥ 256 | 35.7% | 0/102 | 94.4% | 99/102 |
| 0.5.5 | N ≤ 1024 | 36.7% | 1/42 | 49.7% | 1/42 |
| 0.5.5 | M=1–16 | 90.0% | 166/204 | 91.0% | 169/204 |
| 0.5.5 | M=32 | 86.8% | 10/17 | 87.7% | 10/17 |
| 0.5.5 | M=64 | 77.3% | 1/17 | 78.2% | 2/17 |
| 0.5.5 | M=128 | 46.9% | 0/17 | 86.7% | 10/17 |
| 0.5.5 | M ≥ 256 | 35.9% | 0/102 | 94.9% | 99/102 |

The [ideal roofline](README.md#roofline-definitions) assumes 640 GB/s and 383 dense FP8 TFLOP/s. The fused reference uses measured streaming bandwidth and a register loop including LUT decode and K16 scaling. On 125 cases, 85% of ideal exceeds the measured fused reference. On 14 small cases the ideal 85% latency budget is below the [2.18 µs single-wave launch probe](launch.json). Here is the remaining latency gap on the changed projection.

| FlyDSL | M | Current µs | Budget for 85% fused, µs | Still to save, µs |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 106.29 | 79.90 | 26.38 |
| 0.4.1 | 8192 | 184.84 | 159.29 | 25.54 |
| 0.5.5 | 4096 | 102.81 | 79.90 | 22.91 |
| 0.5.5 | 8192 | 181.01 | 159.29 | 21.72 |

## Where tuning still matters

On FlyDSL 0.5.5 the wide projections at M ≥ 256 reach 85% of the fused reference in 99 of 102 cases. At M=64 only two of the 17 reach it. Among narrow projections, DeepSeek KV-A (N=576, K=7168) has the three largest absolute gaps in the catalog. These are full BF16 layer costs. The gap includes conversion, so a faster WMMA tile by itself may have limited impact.

| DeepSeek M | Current µs | Fused | Still to save for 85% fused, µs |
| ---: | ---: | ---: | ---: |
| 8192 | 728.39 | 63.3% | 186.01 |
| 4096 | 367.82 | 62.7% | 96.63 |
| 2048 | 196.68 | 58.6% | 61.09 |

We also [timed the two kernels separately](kv_cost.py) with the same 58-layer rotation and two input buffers. Each compiler ran twice, 0.4.1 on GPU 1 and 0.5.5 on GPU 0. The table shows the second run. The [graph samples](gfx1201-vllm-kv-cost.json.gz) include both. The prepared WMMA graph reuses preconverted FP8 input. The conversion graph reads BF16 and writes FP8 and token scales. They see different cache states from the full layer, so adding their times does not predict full layer time.

| FlyDSL | M | Conversion µs | Prepared WMMA µs | Full layer µs |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 1024 | 15.01 | 77.28 | 91.65 |
| 0.4.1 | 2048 | 74.54 | 131.58 | 200.97 |
| 0.4.1 | 4096 | 146.83 | 232.96 | 369.62 |
| 0.4.1 | 8192 | 289.90 | 470.61 | 732.42 |
| 0.5.5 | 1024 | 14.94 | 73.46 | 90.19 |
| 0.5.5 | 2048 | 74.58 | 123.18 | 191.54 |
| 0.5.5 | 4096 | 146.80 | 226.44 | 359.89 |
| 0.5.5 | 8192 | 290.02 | 456.57 | 714.21 |

At M=8192 a single conversion reads 112 MiB of BF16 values and writes 56 MiB of FP8 values, plus scales. Streaming those 168 MiB once at 640 GB/s would take about 275 µs. The standalone conversion is already close to that time. Reusing FP8 inputs across compatible projections or reducing intermediate traffic would change this budget.

## Validation

* Both compilers passed the [ISA checks](audit.py) for 86 activation or fused kernels and 106 WMMA kernels each. All 384 binaries had zero VGPR and SGPR spills, scratch instructions and private segment bytes.
* All 399 catalog cases per compiler gave identical output to the previous selector. The [full-output checks](check_columns.py) covered 116 boundary cases and 150 fused cases per compiler. Maximum relative L2 error against the FP32 reference was below 0.00179.
* [Shifted diagonals](check_identity.py) checked every K position and all 96 columns exactly at M=456, 479, 512, 2688, 2703 and 4097. A separate [conversion test](rounding.py) matched 144,703,488 FP8 bytes and the token scales per compiler at width 32.
* The backend passed 86 targeted tests and 405 dynamic full-graph calls. The 16-sequence Qwen3-4B check at 256 tokens gave mean negative log likelihood 1.577625 for FlyDSL and 1.570515 for emulation, unchanged from the previous pass.

## Replay

Run `python dispatch.py --pairs` here to regenerate the tables and CSV on CPU. For GPU replay set `vllm` to the tuned checkout, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory for each compiler. The [control patch](pairs-control.patch) recreates the previous kernels in a separate package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/pairs-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/pairs.jsonl" --pairs
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/fused.jsonl"
HIP_VISIBLE_DEVICES=0 python check_identity.py --pairs
HIP_VISIBLE_DEVICES=0 python rounding.py --width 32
HIP_VISIBLE_DEVICES=0 python kv_cost.py "$weights" "$run/kv.jsonl"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --retile --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs use `python dispatch.py --pairs --data "$run041" "$run055" --backend "$backend"`.
