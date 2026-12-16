# R9700 · Workgroup split-K order

[Next comparison · KV-A workgroup tiles](kva.md)

To replay this version from the next checkout, apply [kva-control.patch](kva-control.patch) in a copy of the `rdna4` directory.

[Batch and projection tables](interleave-tables.md) · [Per-shape CSV](gfx1201-vllm-interleave.csv) · [Trial results](interleave-trials.md) · [Graph samples and ISA](gfx1201-vllm-interleave.json.gz) · [Search samples](gfx1201-vllm-interleave-search.json.gz)

The change affects 40 of 399 cases. Relative to the [previous selector](reciprocal.md), BF16 layer time on the affected shapes fell **1.00% on FlyDSL 0.4.1 and 0.94% on 0.5.5**. This comparison includes the FP8 activation conversion and the BF16 output. Negative time changes mean less time. Each shape contributes the median of paired time ratios. Grouped results use the geometric mean of those ratios.

| FlyDSL | N × K | Changed | Faster | Time vs previous | Median ideal | Median fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 576 × 7168 | 1 | 1 | -7.18% | 37.8% | 37.8% → 40.5% |
| 0.4.1 | 4096 × 14336 | 11 | 10 | -0.34% | 88.0% | 88.7% → 88.9% |
| 0.4.1 | 5120 × 6144 | 4 | 4 | -0.53% | 82.5% | 83.0% → 83.5% |
| 0.4.1 | 5120 × 14336 | 11 | 11 | -0.42% | 89.1% | 90.1% → 90.2% |
| 0.4.1 | 5120 × 32768 | 13 | 13 | -1.71% | 93.8% | 93.3% → 94.8% |
| 0.5.5 | 576 × 7168 | 1 | 1 | -4.78% | 38.6% | 39.3% → 41.4% |
| 0.5.5 | 4096 × 14336 | 11 | 11 | -0.40% | 88.2% | 88.8% → 89.2% |
| 0.5.5 | 5120 × 6144 | 4 | 4 | -0.83% | 82.6% | 82.9% → 83.6% |
| 0.5.5 | 5120 × 14336 | 11 | 11 | -0.42% | 89.3% | 90.2% → 90.4% |
| 0.5.5 | 5120 × 32768 | 13 | 13 | -1.56% | 93.8% | 93.3% → 94.8% |

## Which K stages does a wave read?

The previous kernel assigns a consecutive interval of K to each wave or group of waves in a local split. Now each partition starts one stage after its neighbor, then advances by the total number of partitions. For example, consider a K=7168 projection with 64 inputs per stage and four local partitions. Each partition still computes 28 stages.

| Partition | Consecutive stages | Interleaved stages |
| ---: | --- | --- |
| 0 | 0–27 | 0, 4, 8, …, 108 |
| 1 | 28–55 | 1, 5, 9, …, 109 |
| 2 | 56–83 | 2, 6, 10, …, 110 |
| 3 | 84–111 | 3, 7, 11, …, 111 |

Cooperating waves now read adjacent panels at each step. They still reduce FP32 partial sums in LDS in the same workgroup. Each stage advances the existing LDS pipeline by one slot. The number of launches, tile shapes, workgroup size, packed layout and per-group scaling stay the same. The [global split-K rule](striped.md) is unchanged.

The selector needs a single global partition, more than one local partition, evenly divisible K and at most 32 rows per tile. It uses the new order in these ranges.

* For 513–1024 outputs, use four local partitions with a 32-row tile and a K64 stage at 3072 ≤ K ≤ 7168.
* For 2049–8192 outputs, use the new order at 6144 ≤ K ≤ 14336.
* For 2048–8192 outputs, use it at K=32768.

These ranges filter schedules that already use local split-K. The selector keeps its existing alignment rules and dot or fused activation paths. There is no new user option.

## Repeatability

Both cards replayed all 40 shapes with both capture orders. Each trial compares the prior and current selectors on the same tensors. A shape counts as faster if the median of the four trial ratios is below one.

| FlyDSL | Faster trials | Faster shapes | Geometric mean change | Worst trial |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 157/160 | 40/40 | -1.05% | +0.12% |
| 0.5.5 | 157/160 | 39/40 | -0.97% | +0.15% |

On 0.4.1 the only slower main-sweep result was M=4, N=4096, K=14336 (+0.05%). Its four independent repeats all improved, with a median change of −0.20%. On 0.5.5 all 40 cases improved in the main sweep. One case at M=3, N=5120, K=14336 took 0.02% longer at the median of its repeats. Its two trials on one card improved while both on the other card slowed down. We kept the shared schedule.

The [search](../../../../../../../experiments/nvfp4-rdna4/README.md) included 1,708 candidate comparisons. The selected ranges improved 179/180 cases on 0.4.1 and 176/180 on 0.5.5 in the boundary sweep. These measurements were used for selection. The separate full-catalog and repeat runs measure the chosen rule with larger weight rotations.

## Roofline across 399 cases

The [ideal reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses streaming bandwidth and the throughput of a register loop that includes NVFP4 decoding and K16 group scaling. At large M, dense FP8 throughput substantially exceeds that of the fused instruction sequence. Both percentages use the complete BF16 layer latency.

| FlyDSL | Time vs [draft](README.md) | Time vs previous | Holding 359 unchanged cases fixed | Time vs previous on 40 changed | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.8% | -0.07% | -0.101% | -1.00% | 79.8% | 90.5% | 177 | 293 |
| 0.5.5 | -20.1% | -0.10% | -0.094% | -0.94% | 80.3% | 90.9% | 180 | 296 |

The table below counts cases at or above 85% in each paired run. Small timing variations can move unchanged paths across the threshold. The last column for each reference counts these crossings in either direction.

| FlyDSL | Ideal, all 399 | Ideal, changed 40 | Unchanged crossings | Fused, all 399 | Fused, changed 40 | Unchanged crossings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 176 → 177 | 35 → 35 | 1 | 290 → 293 | 35 → 35 | 3 |
| 0.5.5 | 180 → 180 | 35 → 35 | 0 | 298 → 296 | 35 → 35 | 4 |

The first row per compiler contains the two narrow projections. The other rows cover the 17 projections with N > 1024.

| FlyDSL | Cases | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 38.8% | 0/42 | 50.7% | 1/42 |
| 0.4.1 | M=1–16 | 90.2% | 165/204 | 91.3% | 171/204 |
| 0.4.1 | M=32 | 87.1% | 10/17 | 88.0% | 10/17 |
| 0.4.1 | M=64 | 78.4% | 2/17 | 79.2% | 2/17 |
| 0.4.1 | M=128 | 47.4% | 0/17 | 86.8% | 9/17 |
| 0.4.1 | M ≥ 256 | 36.0% | 0/102 | 95.4% | 100/102 |
| 0.5.5 | N ≤ 1024 | 39.5% | 1/42 | 50.9% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 167/204 | 91.1% | 171/204 |
| 0.5.5 | M=32 | 87.0% | 10/17 | 88.1% | 10/17 |
| 0.5.5 | M=64 | 78.3% | 2/17 | 79.2% | 2/17 |
| 0.5.5 | M=128 | 48.9% | 0/17 | 87.2% | 12/17 |
| 0.5.5 | M ≥ 256 | 36.2% | 0/102 | 96.5% | 100/102 |

The 85–95% target remains open. The new rule leaves M=64 unchanged. Among the 17 wide M=64 cases, we tested instruction order, compiler occupancy targets and staggered K reads on ten projections, plus scale exchange between lanes on six. None consistently lowered latency. The earlier [conversion cost breakdown](reciprocal.md#wide-projections-at-m64) indicates that the WMMA step still needs work.

## Cases that still need the largest time reductions

This table ranks cases by the additional time that must be saved to reach 85% of the fused reference. The budgets use the original card-specific streaming and instruction measurements. Each case represents a single layer execution. This ranking assigns no serving frequency to a shape.

| FlyDSL | M | N | K | Layer µs | Ideal | Fused | µs to save for 85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 8192 | 576 | 7168 | 670.47 | 30.1% | 68.8% | 128.09 |
| 0.4.1 | 4096 | 576 | 7168 | 342.36 | 30.0% | 67.3% | 71.17 |
| 0.4.1 | 2048 | 576 | 7168 | 183.80 | 28.9% | 62.7% | 48.20 |
| 0.4.1 | 1024 | 576 | 7168 | 90.46 | 31.4% | 63.7% | 22.66 |
| 0.4.1 | 4096 | 96 | 5120 | 100.09 | 67.1% | 67.9% | 20.19 |
| 0.4.1 | 8192 | 96 | 5120 | 175.58 | 76.3% | 77.1% | 16.29 |
| 0.5.5 | 8192 | 576 | 7168 | 655.19 | 30.8% | 70.4% | 112.81 |
| 0.5.5 | 4096 | 576 | 7168 | 334.57 | 30.7% | 68.9% | 63.38 |
| 0.5.5 | 2048 | 576 | 7168 | 179.78 | 29.6% | 64.1% | 44.19 |
| 0.5.5 | 4096 | 96 | 5120 | 101.55 | 66.2% | 66.9% | 21.65 |
| 0.5.5 | 1024 | 576 | 7168 | 86.74 | 32.8% | 66.4% | 18.94 |
| 0.5.5 | 8192 | 96 | 5120 | 177.74 | 75.4% | 76.2% | 18.45 |

## Validation

* Six projections use checkpoint weights and 13 use synthetic NVFP4 weights, including DeepSeek KV-A. At TP=1 two R9700s split the 19 projections across 21 token counts. We alternate two BF16 inputs and rotate through at least 128 MiB of weights and scales. HIP events measure 13 shuffled paired rounds after three warmups, with three rotations per sample through M=128 and one above.
* Local split-K changes the order of FP32 additions. For each changed case we rearranged the FP8 input, packed NVFP4 weight and scale panels explicitly and passed them to the previous kernel outside timing. Its output matched the new result bit for bit. Unchanged cases matched the previous kernel directly. Across the main runs, the worst sampled relative L2 error against independently unpacked weights and FP32 multiplication of the same quantized activations was 0.2040% with a limit of 0.5%.
* On 30 additional shapes per compiler the reordered reference matched exactly, including intermediate K dimensions that use vLLM’s fallback FP8 conversion. The maximum sampled relative L2 error there was 0.1872%.
* We checked 106 WMMA kernels, 86 activation or fused kernels and one mixed kernel per compiler. All 386 had zero VGPR or SGPR spills, private segment bytes and scratch instructions. The KV-A pipeline matched separate conversion followed by WMMA on 104 captured outputs at 52 sizes per compiler.
* All 92 focused vLLM tests and 472 dynamic full-graph calls passed. On Qwen3-4B, negative log likelihood over 16 sequences of 256 tokens remained at 1.577625 for FlyDSL and 1.570515 for emulation. This is a model smoke test. The changed schedules are covered separately by the projection tests.

## Reproduce

Run `python dispatch.py --interleave` and `python interleave_search.py` in this directory to regenerate the CSV and both table files from the saved samples on CPU. For a GPU run, set `vllm` to the tuned checkout, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory for each FlyDSL version. The [control patch](interleave-control.patch) restores the previous selector in a separate package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/interleave-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in reciprocal-control chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --interleave --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_interleave.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
HIP_VISIBLE_DEVICES=1 python check_interleave.py "$weights"
```

Once both compiler runs finish, run `python dispatch.py --interleave --data "$run041" "$run055" --backend "$backend"`.
