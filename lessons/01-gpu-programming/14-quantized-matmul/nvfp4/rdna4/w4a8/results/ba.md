# R9700 · Narrow dot and BA fusion

[Next comparison · KV-A prefill grid](grid.md)

To replay this version from the next checkout, apply [grid-control.patch](grid-control.patch) in a copy of the `rdna4` directory.

[All projections](ba-tables.md) · [Per-shape CSV](gfx1201-vllm-ba.csv) · [Trial tables](ba-trials.md) · [Graph timings and ISA](gfx1201-vllm-ba.json.gz) · [Search archive](gfx1201-vllm-ba-search.json.gz)

Relative to the [previous selector](kva.md), BF16 layer time fell **8.70% on FlyDSL 0.4.1 and 8.76% on 0.5.5** across eight changed cases. Seven are Qwen BA (N=96, K=5120) and one is DeepSeek-V3 KV-A (N=576, K=7168). At M=32 the BA layer now converts each block of activations in the same kernel that projects it. The graph uses one launch there, down from two.

| FlyDSL | M | N | K | Previous µs | New µs | Time change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 9 | 96 | 5120 | 4.13 | 4.02 | -2.67% | 14.4% | 14.2% → 14.6% |
| 0.4.1 | 12 | 96 | 5120 | 4.43 | 4.33 | -2.50% | 14.5% | 14.3% → 14.7% |
| 0.4.1 | 13 | 96 | 5120 | 4.44 | 4.32 | -2.56% | 14.9% | 14.7% → 15.1% |
| 0.4.1 | 16 | 96 | 5120 | 4.45 | 4.31 | -3.02% | 16.1% | 15.7% → 16.2% |
| 0.4.1 | 32 | 96 | 5120 | 6.30 | 4.32 | -31.38% | 22.1% | 15.3% → 22.3% |
| 0.4.1 | 64 | 96 | 5120 | 5.92 | 5.01 | -14.91% | 29.5% | 25.2% → 29.8% |
| 0.4.1 | 256 | 96 | 5120 | 8.40 | 7.95 | -4.86% | 57.9% | 55.4% → 58.6% |
| 0.4.1 | 3 | 576 | 7168 | 7.40 | 7.17 | -3.12% | 51.6% | 50.6% → 52.2% |
| 0.5.5 | 9 | 96 | 5120 | 4.15 | 3.97 | -4.29% | 14.6% | 14.1% → 14.7% |
| 0.5.5 | 12 | 96 | 5120 | 4.39 | 4.28 | -2.75% | 14.7% | 14.4% → 14.8% |
| 0.5.5 | 13 | 96 | 5120 | 4.41 | 4.28 | -2.93% | 15.1% | 14.8% → 15.2% |
| 0.5.5 | 16 | 96 | 5120 | 4.40 | 4.26 | -3.19% | 16.3% | 15.9% → 16.4% |
| 0.5.5 | 32 | 96 | 5120 | 6.24 | 4.29 | -31.27% | 22.2% | 15.4% → 22.5% |
| 0.5.5 | 64 | 96 | 5120 | 5.77 | 4.95 | -14.07% | 29.8% | 25.9% → 30.1% |
| 0.5.5 | 256 | 96 | 5120 | 8.42 | 8.09 | -4.23% | 56.9% | 55.3% → 57.5% |
| 0.5.5 | 3 | 576 | 7168 | 7.36 | 7.15 | -2.96% | 51.8% | 50.8% → 52.3% |

Layer times include dynamic conversion from BF16, the projection and BF16 output. The table shows median times and the median of paired time ratios. Dividing the displayed times can give a slightly different result. Aggregates use geometric means of the ratios. Negative time changes indicate lower latency.

## How the selector works

| BA rows | Path | Rows × columns per workgroup | BF16 values per thread | Waves |
| --- | --- | --- | ---: | ---: |
| 9–10 | Fused FP8 dot | 1 × 16 | 16 | 10 |
| 11–40 | Fused FP8 WMMA | 8 × 16 | 64 | 20 |
| 41–80 | Fused FP8 WMMA | 16 × 16 | 160 | 16 |
| 81–160 | Unchanged fused WMMA | 16 × 32 | 128 | 20 |
| 161–256 | Fused WMMA with cached weight and scale reads | 16 × 48 | 128 | 20 |

At M=32 the 8×16 tile needs four row blocks and six column blocks, for 24 workgroups. M=40 needs 30. At M=41 the same tile would need 36, and moving to 16×16 cuts that to 18. At M=81 a 16×16 tile also needs 36 groups, so the selector retains the existing 16×32 schedule. Buffer loads use cache modifier 6 for BF16, weights and scales on the 16-column BA WMMA tiles. The 48-column tile uses modifier 0 for weights and scales. No new public tuning parameter is needed.

### Dot lane order

Four lanes compute four adjacent outputs, sharing packed activations. Each wave handles 32 K16 groups. The first four lanes used to read groups 0, 8, 16 and 24 for their respective columns. They now read groups 0, 1, 2 and 3, which share one K64 panel. The next four lanes read 4 through 7. This shortens the distance between weight and scale reads and changes the order of FP32 additions. The repacked weights, scale values and conversion arithmetic stay the same.

The change applies to 16-column dot workgroups with K divisible by 512. For N below 256, K must be at most 6144. From N=256 through 1024, K may reach 8192. Larger widths, partial waves and smaller dot tiles keep the original order. The [boundary sweeps](ba-trials.md) found losses on partial waves and some short grids with long K reductions.

## Repeatability

The [search](../../../../../../../experiments/nvfp4-rdna4/README.md) includes 5,164 candidate comparisons. Independent repeats cover all eight changed catalog shapes plus 45 other batch sizes. On each R9700, we captured both implementations twice, switching the capture order. Each size contributes the median of four trial ratios. The first row for each compiler includes KV-A at M=3 and BA at M=9 and 10.

| FlyDSL | M | Faster sizes | Mean change | Worst change |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 3–10 | 3/3 | -4.15% | -3.65% |
| 0.4.1 | 11–16 | 6/6 | -3.36% | -3.05% |
| 0.4.1 | 17–32 | 9/9 | -31.78% | -31.49% |
| 0.4.1 | 33–40 | 4/4 | -25.05% | -24.60% |
| 0.4.1 | 41–80 | 16/16 | -14.61% | -13.79% |
| 0.4.1 | 161–256 | 15/15 | -1.48% | -0.76% |
| 0.5.5 | 3–10 | 3/3 | -4.17% | -3.73% |
| 0.5.5 | 11–16 | 6/6 | -3.51% | -3.25% |
| 0.5.5 | 17–32 | 9/9 | -31.35% | -31.05% |
| 0.5.5 | 33–40 | 4/4 | -23.28% | -22.80% |
| 0.5.5 | 41–80 | 16/16 | -13.75% | -12.87% |
| 0.5.5 | 161–256 | 15/15 | -1.35% | -0.56% |

Across the four trials per size, all 53 sizes had a lower median time ratio on each compiler.

The gain from changing the cache policy for M=161–256 differed by card. The table uses each GPU’s median over the two capture orders at each size.

| FlyDSL | GPU | Faster sizes | Geometric mean time change | Worst change |
| --- | --- | ---: | ---: | ---: |
| 0.4.1 | 0 | 15/15 | −2.29% | −1.18% |
| 0.4.1 | 1 | 15/15 | −0.66% | −0.06% |
| 0.5.5 | 0 | 15/15 | −2.16% | −0.91% |
| 0.5.5 | 1 | 13/15 | −0.53% | +0.19% |

On GPU 1 with 0.5.5, M=168 and 176 took 0.01% and 0.19% longer. The two capture orders disagreed on the direction for both sizes. We kept modifier 0 for all 48-column tiles because it improved the mean on each card and the combined median at every size.

## Roofline across 399 cases

The [ideal hardware reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses each device’s streaming bandwidth and the throughput of its NVFP4 decode, WMMA and scaling loop. Both count logical tensor sizes. The fixed column gives all 391 unchanged cases a ratio of one to isolate the effect of the selector.

| FlyDSL | Time vs draft | Time vs previous | Time vs previous, fixed | Time on 8 changes | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -21.1% | -0.18% | -0.182% | -8.70% | 79.3% | 90.5% | 174 | 287 |
| 0.5.5 | -20.3% | -0.14% | -0.184% | -8.76% | 80.2% | 90.7% | 177 | 296 |

All eight changed cases improved on both compilers. Each still falls below 85% of both references. Among the 391 unchanged cases, timing variation moved a few shapes across the threshold. The previous selector reached 85% of ideal on 172 and 179 cases and 85% of the fused reference on 288 and 297 cases, respectively.

The [single-wave launch probe](launch.json) took 2.18 µs per node at a graph length of 486, the BA weight rotation. At M=32 the entire ideal 85% budget is 1.12 µs. Even an inexpensive graph node exceeded that budget in the probe. This illustrates why removing one launch had a large effect and why the target remains difficult on small BA grids.

| FlyDSL | Cases | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 38.7% | 0/42 | 50.6% | 0/42 |
| 0.4.1 | M=1–16 | 90.2% | 162/204 | 91.2% | 169/204 |
| 0.4.1 | M=32 | 87.3% | 10/17 | 88.3% | 10/17 |
| 0.4.1 | M=64 | 77.0% | 2/17 | 77.9% | 2/17 |
| 0.4.1 | M=128 | 46.0% | 0/17 | 85.0% | 8/17 |
| 0.4.1 | M ≥ 256 | 35.5% | 0/102 | 94.1% | 98/102 |
| 0.5.5 | N ≤ 1024 | 39.2% | 1/42 | 51.0% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 165/204 | 91.1% | 171/204 |
| 0.5.5 | M=32 | 86.9% | 10/17 | 87.9% | 10/17 |
| 0.5.5 | M=64 | 77.5% | 1/17 | 78.4% | 2/17 |
| 0.5.5 | M=128 | 48.5% | 0/17 | 87.2% | 12/17 |
| 0.5.5 | M ≥ 256 | 36.1% | 0/102 | 95.9% | 100/102 |

## Cases below 85%

Each sum assumes one layer call per catalog case. It captures the time needed to reach the fused target under equal weighting. A serving workload has a different mix. Wide projections have N > 1024.

| FlyDSL | Cases | Count | Below 85% ideal | Below 85% fused | Total µs to save for 85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | KV-A | 21 | 21 | 21 | 347.8 |
| 0.4.1 | BA | 21 | 21 | 21 | 95.5 |
| 0.4.1 | Wide M ≤ 32 | 221 | 49 | 42 | 64.1 |
| 0.4.1 | Wide M=64 | 17 | 15 | 15 | 103.3 |
| 0.4.1 | Wide M=128–256 | 34 | 34 | 11 | 56.2 |
| 0.4.1 | Wide M ≥ 512 | 85 | 85 | 2 | 1.1 |
| 0.5.5 | KV-A | 21 | 21 | 21 | 311.6 |
| 0.5.5 | BA | 21 | 20 | 20 | 93.0 |
| 0.5.5 | Wide M ≤ 32 | 221 | 46 | 40 | 58.9 |
| 0.5.5 | Wide M=64 | 17 | 16 | 15 | 93.8 |
| 0.5.5 | Wide M=128–256 | 34 | 34 | 7 | 32.1 |
| 0.5.5 | Wide M ≥ 512 | 85 | 85 | 0 | 0.0 |

### Largest latency gaps per call

| FlyDSL | M | N | K | Layer µs | Ideal | Fused | µs to save for 85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 8192 | 576 | 7168 | 673.05 | 30.0% | 68.5% | 130.67 |
| 0.4.1 | 4096 | 576 | 7168 | 343.82 | 29.9% | 67.0% | 72.63 |
| 0.4.1 | 2048 | 576 | 7168 | 184.63 | 28.8% | 62.4% | 49.04 |
| 0.4.1 | 4096 | 96 | 5120 | 101.30 | 66.3% | 67.0% | 21.40 |
| 0.4.1 | 1024 | 576 | 7168 | 86.45 | 32.9% | 66.7% | 18.65 |
| 0.4.1 | 8192 | 96 | 5120 | 176.92 | 75.7% | 76.5% | 17.63 |
| 0.5.5 | 8192 | 576 | 7168 | 656.47 | 30.8% | 70.2% | 114.09 |
| 0.5.5 | 4096 | 576 | 7168 | 335.19 | 30.7% | 68.8% | 64.00 |
| 0.5.5 | 2048 | 576 | 7168 | 180.76 | 29.4% | 63.8% | 45.16 |
| 0.5.5 | 4096 | 96 | 5120 | 100.28 | 67.0% | 67.7% | 20.37 |
| 0.5.5 | 8192 | 96 | 5120 | 176.38 | 76.0% | 76.8% | 17.08 |
| 0.5.5 | 64 | 8192 | 28672 | 269.97 | 79.2% | 80.0% | 15.73 |

## Validation

* Two R9700s split 19 projections × 21 token counts at TP=1. Six use checkpoint weights, including BA. Thirteen use seeded synthetic NVFP4 weights and scales, including KV-A. Each graph alternates two BF16 inputs and rotates at least 128 MiB of weights and scales. The main sweep measures 13 randomized HIP graph rounds after three warmups. Each sample replays the graph three times through M=128 and once above.
* The [numerical checks](check_ba.py) cover every K position and output column with shifted diagonals, including partial tiles and nearly zero activations. The previous dot kernel produced bitwise identical output after permuting each wave’s K16 groups in the activation, weight and scale tensors to match the new order. The 48-column WMMA outputs matched exactly without permutation. Maximum sampled relative L2 error against FP32 in the catalog was 0.002040, below 0.005.
* Each compiler produced 106 prepared WMMA, 87 conversion or fused, and one mixed kernel build. All 388 had zero VGPR and SGPR spills, scratch instructions and private bytes. The consecutive dot kernel used 59 VGPRs per lane. The 8×16 and 16×16 BA WMMA paths used 102 and 194 respectively. The 16×48 path used 162 on 0.4.1 and 163 on 0.5.5.
* The backend passed 97 focused vLLM tests and 530 dynamic full-graph calls. Negative log likelihood on 16 sequences of 256 tokens from the Qwen3-4B smoke test stayed at 1.57762 for this backend and 1.57051 for emulation.

## Reproduce

Run `python dispatch.py --ba` and `python ba_search.py` from this directory to rebuild the CSV and both tables from the archived samples. For GPU replay, follow the [checkpoint setup](README.md#reproduce), set `weights` to the checkpoint directory, `vllm` to the tuned checkout and `run` to a new absolute directory for each compiler. The [control patch](ba-control.patch) recovers the preceding implementation.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/ba-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in kva-control interleave-control reciprocal-control chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --decode --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_ba.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
HIP_VISIBLE_DEVICES=1 python check_ba.py
```

With both runs complete, use `python dispatch.py --ba --data "$run041" "$run055" --backend "$backend"` to regenerate the main archive.
