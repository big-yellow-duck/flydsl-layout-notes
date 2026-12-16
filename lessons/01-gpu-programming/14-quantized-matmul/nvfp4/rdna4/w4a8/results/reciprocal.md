# R9700 · Narrow WMMA conversion

[Next comparison · Workgroup split-K order](interleave.md)

To replay this version from the next checkout, apply [interleave-control.patch](interleave-control.patch) in a copy of the `rdna4` directory.

[Batch and projection tables](reciprocal-tables.md) · [Per-shape CSV](gfx1201-vllm-reciprocal.csv) · [Graph samples and ISA](gfx1201-vllm-reciprocal.json.gz) · [Tuning runs](gfx1201-vllm-reciprocal-search.json.gz)

For the 18 cases that changed, BF16 layer time fell **3.54% on FlyDSL 0.4.1 and 3.17% on 0.5.5** compared with the [previous selector](chunks.md). They cover Qwen3.8-27B linear attention BA and DeepSeek-V3 standalone KV-A. All 18 still fall below 85% of the measured fused reference. The other 381 cases keep their previous schedule.

## Whole catalog

| FlyDSL | Time vs [draft](README.md) | Time vs previous | Holding 381 unchanged cases fixed | Time vs previous on 18 changed | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.8% | -0.17% | -0.162% | -3.54% | 79.6% | 90.3% | 175 | 287 |
| 0.5.5 | -20.1% | -0.15% | -0.145% | -3.17% | 80.5% | 90.7% | 180 | 297 |

Each row uses 19 projections at 21 token counts. Negative changes mean less time. We take the median paired time ratio for each shape, then the geometric mean across shapes. The fixed column sets the ratio to one for every unchanged case. On 0.5.5 the count reaching 85% of the fused reference moved from 298 to 297 in the paired comparison. All crossings occurred on unchanged paths.

The [ideal roofline](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The fused reference uses measured streaming bandwidth and a register loop with LUT decoding and K16 group scaling. At large M that loop has much lower throughput than dense FP8. Reaching 95% of the fused reference can still mean less than 40% of ideal.

The first row for each compiler contains both narrow projections. The other rows cover the 17 projections with N > 1024.

| FlyDSL | Cases | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 37.1% | 0/42 | 50.8% | 0/42 |
| 0.4.1 | M=1–16 | 90.2% | 163/204 | 91.2% | 168/204 |
| 0.4.1 | M=32 | 86.6% | 10/17 | 87.5% | 10/17 |
| 0.4.1 | M=64 | 77.6% | 2/17 | 78.6% | 2/17 |
| 0.4.1 | M=128 | 46.2% | 0/17 | 85.0% | 9/17 |
| 0.4.1 | M ≥ 256 | 35.5% | 0/102 | 94.1% | 98/102 |
| 0.5.5 | N ≤ 1024 | 38.3% | 1/42 | 51.2% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 167/204 | 91.1% | 172/204 |
| 0.5.5 | M=32 | 86.8% | 10/17 | 87.7% | 11/17 |
| 0.5.5 | M=64 | 77.9% | 2/17 | 78.8% | 2/17 |
| 0.5.5 | M=128 | 48.8% | 0/17 | 86.8% | 11/17 |
| 0.5.5 | M ≥ 256 | 36.2% | 0/102 | 95.8% | 100/102 |

## What changed

When the selector already fuses activation conversion into WMMA and N ≤ 640, each lane keeps eight independent maxima and merges them before the wave reduction. This shortens the chain of dependent instructions. For each row scale s, compute the FP32 reciprocal r with the AMD reciprocal instruction. Clear the bottom eight mantissa bits after subtracting one from its positive bit pattern to get hi. The subtraction ensures that the high part rounds down even at a truncation boundary.

```text
s  = max(max(abs(x)), 1/512) / 448
lo = fma(-hi, s, 1) * r
q  = fma(x, lo, x * hi)
```

A BF16 input has eight significant bits and hi has sixteen. Their product fits the 24 significant bits of normal FP32. The correction now costs one FMA per element after that product. Both terms preserve the sign of a zero input. Using only x times the reciprocal can round an FP8 midpoint incorrectly.

This rule changes no launch counts, tensor shapes, weight layouts or public configuration fields. The dot kernel, standalone conversion and pipelined prefill retain the earlier arithmetic. The [search](../../../../../../../experiments/nvfp4-rdna4/README.md) compared 2,223 candidates against controls. The chosen combination won 102 of 102 width sweep cases through N=640 on each compiler, with some losses at N=704 and 768. The cutoff is empirical.

## Stability across cards and capture order

Each shape was measured twice per card, reversing the order of the previous and selected graph captures. We counted a shape as faster when the median of its four trial ratios was below one.

| FlyDSL | Projection | Faster trials | Faster shapes | Geometric mean change | Trial range |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | BA | 36/36 | 9/9 | -3.94% | -7.385% to -0.734% |
| 0.4.1 | KV-A | 36/36 | 9/9 | -3.09% | -9.921% to -1.456% |
| 0.5.5 | BA | 36/36 | 9/9 | -3.92% | -9.592% to -0.004% |
| 0.5.5 | KV-A | 35/36 | 9/9 | -2.28% | -4.810% to +2.153% |

The main run had one regression on 0.5.5, BA at M=256 (+2.42%). Its four follow-ups improved by 0.39% to 2.47%. The one slower repeat was KV-A at M=7 (+2.15%). We kept the same rule for both shapes.

## Main run, changed cases

The time columns show separate medians. Their quotient can differ slightly from the median of paired ratios.

| FlyDSL | M | N | K | Previous µs | New µs | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 12 | 96 | 5120 | 4.64 | 4.43 | -4.68% | 14.2% | 13.7% → 14.3% |
| 0.4.1 | 13 | 96 | 5120 | 4.65 | 4.44 | -4.57% | 14.5% | 14.0% → 14.7% |
| 0.4.1 | 16 | 96 | 5120 | 4.64 | 4.45 | -4.30% | 15.6% | 15.1% → 15.7% |
| 0.4.1 | 64 | 96 | 5120 | 6.06 | 5.83 | -3.75% | 25.3% | 24.6% → 25.6% |
| 0.4.1 | 128 | 96 | 5120 | 6.60 | 6.40 | -3.29% | 39.4% | 38.5% → 39.8% |
| 0.4.1 | 256 | 96 | 5120 | 8.60 | 8.37 | -2.70% | 55.0% | 54.1% → 55.6% |
| 0.4.1 | 512 | 96 | 5120 | 13.61 | 13.39 | -1.90% | 65.6% | 65.2% → 66.3% |
| 0.4.1 | 4096 | 96 | 5120 | 108.91 | 101.22 | -6.71% | 66.4% | 62.4% → 67.1% |
| 0.4.1 | 8192 | 96 | 5120 | 186.99 | 176.63 | -5.31% | 75.8% | 72.4% → 76.7% |
| 0.4.1 | 4 | 576 | 7168 | 7.55 | 7.37 | -2.44% | 50.6% | 49.9% → 51.1% |
| 0.4.1 | 5 | 576 | 7168 | 7.64 | 7.46 | -2.44% | 50.3% | 49.6% → 50.8% |
| 0.4.1 | 6 | 576 | 7168 | 7.69 | 7.52 | -2.24% | 50.2% | 49.6% → 50.8% |
| 0.4.1 | 7 | 576 | 7168 | 7.75 | 7.56 | -2.43% | 50.3% | 49.5% → 50.8% |
| 0.4.1 | 8 | 576 | 7168 | 7.77 | 7.58 | -2.57% | 50.5% | 49.7% → 51.0% |
| 0.4.1 | 9 | 576 | 7168 | 7.55 | 7.29 | -3.55% | 52.8% | 51.5% → 53.3% |
| 0.4.1 | 12 | 576 | 7168 | 7.65 | 7.39 | -3.26% | 53.0% | 51.8% → 53.6% |
| 0.4.1 | 13 | 576 | 7168 | 7.66 | 7.42 | -3.22% | 53.2% | 52.1% → 53.7% |
| 0.4.1 | 16 | 576 | 7168 | 7.86 | 7.52 | -4.19% | 53.4% | 51.7% → 54.0% |
| 0.5.5 | 12 | 96 | 5120 | 4.66 | 4.40 | -5.51% | 14.3% | 13.6% → 14.4% |
| 0.5.5 | 13 | 96 | 5120 | 4.67 | 4.41 | -5.50% | 14.6% | 13.9% → 14.8% |
| 0.5.5 | 16 | 96 | 5120 | 4.66 | 4.40 | -5.43% | 15.7% | 15.0% → 15.9% |
| 0.5.5 | 64 | 96 | 5120 | 6.10 | 5.79 | -4.84% | 25.5% | 24.4% → 25.7% |
| 0.5.5 | 128 | 96 | 5120 | 6.61 | 6.31 | -4.86% | 39.9% | 38.5% → 40.4% |
| 0.5.5 | 256 | 96 | 5120 | 8.49 | 8.68 | +2.42% | 53.0% | 54.8% → 53.6% |
| 0.5.5 | 512 | 96 | 5120 | 13.66 | 13.52 | -1.45% | 64.9% | 65.0% → 65.6% |
| 0.5.5 | 4096 | 96 | 5120 | 103.25 | 100.19 | -2.54% | 67.1% | 65.8% → 67.8% |
| 0.5.5 | 8192 | 96 | 5120 | 181.51 | 176.27 | -2.74% | 76.0% | 74.6% → 76.8% |
| 0.5.5 | 4 | 576 | 7168 | 7.49 | 7.26 | -3.06% | 51.3% | 50.3% → 51.9% |
| 0.5.5 | 5 | 576 | 7168 | 7.58 | 7.40 | -2.57% | 50.7% | 50.0% → 51.2% |
| 0.5.5 | 6 | 576 | 7168 | 7.63 | 7.44 | -2.41% | 50.7% | 50.0% → 51.2% |
| 0.5.5 | 7 | 576 | 7168 | 7.68 | 7.50 | -2.40% | 50.7% | 50.0% → 51.2% |
| 0.5.5 | 8 | 576 | 7168 | 7.73 | 7.53 | -2.61% | 50.8% | 50.0% → 51.3% |
| 0.5.5 | 9 | 576 | 7168 | 7.49 | 7.28 | -2.80% | 52.9% | 51.9% → 53.4% |
| 0.5.5 | 12 | 576 | 7168 | 7.60 | 7.36 | -3.22% | 53.3% | 52.1% → 53.8% |
| 0.5.5 | 13 | 576 | 7168 | 7.63 | 7.39 | -3.31% | 53.4% | 52.2% → 54.0% |
| 0.5.5 | 16 | 576 | 7168 | 7.80 | 7.49 | -4.02% | 53.6% | 52.0% → 54.2% |

## Wide projections at M=64

Only two of 17 wide projections reach 85% of the fused reference on either compiler. For 11 of the 17 the time to save exceeds the separately measured conversion time on each compiler. Improving the WMMA path remains important. Here are four examples from the 17 independent graph measurements per compiler.

| FlyDSL | N | K | Conversion µs | Prepared WMMA µs | BF16 layer µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 7168 | 5120 | 3.84 | 45.23 | 48.74 |
| 0.4.1 | 5120 | 2048 | 2.95 | 16.91 | 17.35 |
| 0.4.1 | 5120 | 32768 | 9.80 | 183.22 | 191.78 |
| 0.4.1 | 8192 | 28672 | 9.42 | 258.98 | 267.67 |
| 0.5.5 | 7168 | 5120 | 3.75 | 44.91 | 48.30 |
| 0.5.5 | 5120 | 2048 | 2.88 | 16.88 | 17.34 |
| 0.5.5 | 5120 | 32768 | 9.60 | 179.74 | 188.52 |
| 0.5.5 | 8192 | 28672 | 9.30 | 251.96 | 263.46 |

Conversion includes counter initialization where fused. Prepared WMMA starts from FP8 and performs any required counter initialization separately. These graph timings are not additive. Changing the activation layout, padding rows or keeping scales in registers gave no consistent improvement, so we retained the existing wide path.

## Checks

* HIP events measure graph replay at TP=1. Six projections use checkpoint weights and 13 use seeded synthetic weights including KV-A. The two R9700s split the catalog. We alternate two BF16 input buffers and rotate at least 128 MiB of weights and scales. After three warm rounds we measure 13 shuffled paired rounds with three rotations per sample through M=128 and one above.
* The final captured output matched the previous selector exactly for all 399 cases on each compiler. Maximum sampled relative L2 error against FP32 multiplication of independently unpacked weights and the same quantized inputs was 0.2040%, below the 0.5% limit.
* Both compilers matched vLLM token scales and FP8 bytes for 144,703,488 BF16 entries each, including signed zero, the scale floor and midpoint cases. The KV-A pipeline also matched separate conversion and WMMA for 104 captured outputs over 52 sizes per compiler.
* The audit covered 106 WMMA, 86 activation or fused kernels and one mixed kernel per compiler. All 386 binaries had zero register spills, scratch operations and private segment bytes. Seven activation kernel resource records changed per compiler.
* The vLLM subset passed 90 tests and 450 dynamic full-graph calls. The Qwen3-4B smoke test on 16 sequences of 256 tokens retained negative log likelihoods of 1.577625 for FlyDSL and 1.570515 for emulation. It exercises different projections.

## Reproduce

Run `python dispatch.py --reciprocal` here to regenerate the main tables and CSV on CPU. Run `python reciprocal_search.py` to verify the search archive, capture order results and M=64 cost comparison. For GPU replay set `vllm` to the tuned checkout, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory per compiler. The [control patch](reciprocal-control.patch) restores the previous selector in a separate package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/reciprocal-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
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
    HIP_VISIBLE_DEVICES=$i python repeat_reciprocal.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
HIP_VISIBLE_DEVICES=1 python check_reciprocal.py
HIP_VISIBLE_DEVICES=0 python kv_cost.py "$weights" "$run/wide.jsonl" --wide
```

After both compiler runs finish, run `python dispatch.py --reciprocal --data "$run041" "$run055" --backend "$backend"`.
