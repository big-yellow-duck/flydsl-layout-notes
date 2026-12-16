# R9700 · KV-A workgroup tiles

[Next comparison · Narrow dot and BA fusion](ba.md)

To replay this version from the next checkout, apply [ba-control.patch](ba-control.patch) in a copy of the `rdna4` directory.

[All projections](kva-tables.md) · [Per-shape CSV](gfx1201-vllm-kva.csv) · [Trial tables](kva-trials.md) · [Graph timings and ISA](gfx1201-vllm-kva.json.gz) · [Search archive](gfx1201-vllm-kva-search.json.gz)

For the standalone DeepSeek-V3 KV-A projection (N=576, K=7168), BF16 layer time at M=256, 512 and 1024 fell **5.75% on FlyDSL 0.4.1 and 4.94% on 0.5.5** relative to the [previous selector](interleave.md). These are the only three changed shapes in the 399-case catalog. All three remain below 85% of both roofline references.

| FlyDSL | M | N | K | Previous µs | New µs | Time change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 256 | 576 | 7168 | 28.17 | 26.25 | -7.03% | 37.4% | 51.1% → 54.9% |
| 0.4.1 | 512 | 576 | 7168 | 49.13 | 46.00 | -6.37% | 34.8% | 58.7% → 62.6% |
| 0.4.1 | 1024 | 576 | 7168 | 90.36 | 86.83 | -3.84% | 32.7% | 63.8% → 66.4% |
| 0.5.5 | 256 | 576 | 7168 | 27.09 | 25.73 | -4.73% | 38.2% | 53.2% → 56.0% |
| 0.5.5 | 512 | 576 | 7168 | 46.52 | 44.91 | -3.59% | 35.7% | 61.9% → 64.2% |
| 0.5.5 | 1024 | 576 | 7168 | 88.15 | 82.30 | -6.48% | 34.5% | 65.4% → 70.0% |

Each time includes dynamic conversion from BF16, WMMA and the BF16 output. Times are medians. Changes use the median of paired ratios, so dividing the displayed times can give a slightly different percentage. Aggregates use the geometric mean of the ratios. Negative changes mean less time.

## How the selector chooses the grid

Every new schedule covers 32 columns per workgroup. KV-A has 576 outputs, so each row tile needs 18 workgroups. A group has four waves and processes K64 stages.

| M | Output tile | Waves per K partition | Local K partitions | Row tiles grouped for traversal | K unroll |
| --- | --- | ---: | ---: | ---: | ---: |
| 129–608 | 32 × 32 | 1 | 4 | 1 | 2 |
| 609–960 | 64 × 32 | 2 | 2 | 4 | 1 |
| 961–1024 | 64 × 32 | 2 | 2 | 4 | 2 |
| 1025–1088 and 1281–1536 | 64 × 32 | 2 | 2 | 4 | 1 |

At M=256 the previous register tile covered 64 rows and 16 columns. The new tile covers 32 rows and 32 columns. Both launch 144 workgroups. The new tile keeps activations in registers, stages decoded weights and their group scales in LDS and uses the existing [interleaved K order](interleave.md). At M=1024 the tile and partition count stay the same. Grouping four row tiles changes which workgroups read the same weight panel close together.

The 32-row tile lost at every tested size from 609 to 640 on 0.5.5. Above 1024, the 64-row candidate lost on 0.4.1 throughout the tested 1089–1280 interval. Those rows keep the 128×64 tile, as do rows above 1536. No parameter or launch was added. The [pipelined converter](chunks.md) remains unchanged for M ≥ 1696.

## Repeatability away from catalog sizes

The [search](../../../../../../../experiments/nvfp4-rdna4/README.md) includes 4,257 comparisons. In its final selection sweep the chosen schedules improved 129/129 sampled sizes on 0.4.1 and 127/129 on 0.5.5. Those runs used 24 weights per graph. We then captured both implementations again, with different seeds, 58 weights and two capture orders on each R9700. The [repeat tables](kva-trials.md) include 47 intermediate sizes and all three catalog sizes. Each size contributes the median of its four trials.

| FlyDSL | M | Faster sizes | Mean change | Worst change |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 129–608 | 28/28 | -7.62% | -3.52% |
| 0.4.1 | 609–960 | 9/9 | -3.10% | -2.54% |
| 0.4.1 | 961–1024 | 3/3 | -4.05% | -3.88% |
| 0.4.1 | 1025–1088 | 3/3 | -3.83% | -3.76% |
| 0.4.1 | 1281–1536 | 7/7 | -7.44% | -2.95% |
| 0.5.5 | 129–608 | 25/28 | -4.63% | +0.43% |
| 0.5.5 | 609–960 | 9/9 | -2.67% | -1.23% |
| 0.5.5 | 961–1024 | 3/3 | -6.96% | -6.75% |
| 0.5.5 | 1025–1088 | 3/3 | -10.06% | -9.92% |
| 0.5.5 | 1281–1536 | 7/7 | -10.91% | -5.63% |

0.4.1 improved 50/50 sizes. The median changes for M=304 and 448 were -4.65% and -5.43%. 0.5.5 improved 47/50 sizes. The median changes for M=304 and 448 were +0.08% and -0.69%.

The three slower medians on 0.5.5 were M=289 (+0.17%), M=304 (+0.08%), M=320 (+0.43%). We ran two more comparisons with the chosen selector as control. At M=289–320 a 64×32 tile with a traversal group of one (option 344) reduced time by 3.20% and 2.90% on 0.5.5. The same tile increased time by 0.25% and 1.12% on 0.4.1. We kept the shared 32×32 schedule in that range.

## Roofline across the full catalog

The [ideal hardware reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses the corresponding card’s streaming bandwidth and throughput of a register loop that decodes, multiplies and scales. The latter includes the cost of NVFP4 arithmetic. Both use logical tensor sizes and omit the intermediate FP8 write and reread. The fixed column assigns a time ratio of one to all 396 unchanged cases to isolate the selector change.

| FlyDSL | Time vs draft | Time vs previous | Time vs previous, fixed | Time on 3 changes | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.9% | -0.08% | -0.045% | -5.75% | 80.0% | 90.5% | 179 | 294 |
| 0.5.5 | -20.1% | -0.05% | -0.038% | -4.94% | 80.8% | 90.6% | 178 | 297 |

| FlyDSL | Cases | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 39.1% | 0/42 | 50.6% | 0/42 |
| 0.4.1 | M=1–16 | 90.1% | 167/204 | 91.2% | 174/204 |
| 0.4.1 | M=32 | 86.9% | 10/17 | 87.9% | 10/17 |
| 0.4.1 | M=64 | 78.3% | 2/17 | 79.1% | 2/17 |
| 0.4.1 | M=128 | 47.0% | 0/17 | 87.0% | 9/17 |
| 0.4.1 | M ≥ 256 | 36.0% | 0/102 | 95.4% | 99/102 |
| 0.5.5 | N ≤ 1024 | 39.3% | 1/42 | 51.2% | 1/42 |
| 0.5.5 | M=1–16 | 90.0% | 166/204 | 91.1% | 172/204 |
| 0.5.5 | M=32 | 87.0% | 10/17 | 88.1% | 10/17 |
| 0.5.5 | M=64 | 77.8% | 1/17 | 78.8% | 2/17 |
| 0.5.5 | M=128 | 48.7% | 0/17 | 87.0% | 12/17 |
| 0.5.5 | M ≥ 256 | 36.2% | 0/102 | 95.8% | 100/102 |

For compute-bound cases, 85% of the ideal dense FP8 peak requires 325.55 TFLOP/s. The [measured register loops](README.md#roofline-definitions) delivered 254–259 TFLOP/s for WMMA alone and 140–147 TFLOP/s with NVFP4 decoding and scaling. These benchmarks do not prove an upper bound, but they explain why an efficient fused kernel can remain far below the ideal hardware line.

## Cases below 85%

Each sum below assumes one layer call per catalog case. It helps distinguish a few expensive misses from many small ones. Actual serving costs depend on model and traffic mix. Wide projections here have N > 1024.

| FlyDSL | Cases | Count | Below 85% ideal | Below 85% fused | Total µs to save for 85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | KV-A | 21 | 21 | 21 | 347.2 |
| 0.4.1 | BA | 21 | 21 | 21 | 96.9 |
| 0.4.1 | Wide M ≤ 32 | 221 | 44 | 37 | 61.1 |
| 0.4.1 | Wide M=64 | 17 | 15 | 15 | 87.0 |
| 0.4.1 | Wide M=128–256 | 34 | 34 | 11 | 48.9 |
| 0.4.1 | Wide M ≥ 512 | 85 | 85 | 0 | 0.0 |
| 0.5.5 | KV-A | 21 | 21 | 21 | 310.4 |
| 0.5.5 | BA | 21 | 20 | 20 | 100.1 |
| 0.5.5 | Wide M ≤ 32 | 221 | 45 | 39 | 57.6 |
| 0.5.5 | Wide M=64 | 17 | 16 | 15 | 94.5 |
| 0.5.5 | Wide M=128–256 | 34 | 34 | 7 | 34.0 |
| 0.5.5 | Wide M ≥ 512 | 85 | 85 | 0 | 0.0 |

## Largest remaining gaps

The last column estimates the time that would have to be saved per layer to reach 85% of the measured fused reference. Each shape has equal weight in this study.

| FlyDSL | M | N | K | Layer µs | Ideal | Fused | µs to save for 85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 8192 | 576 | 7168 | 672.36 | 30.0% | 68.6% | 129.98 |
| 0.4.1 | 4096 | 576 | 7168 | 343.72 | 29.9% | 67.1% | 72.53 |
| 0.4.1 | 2048 | 576 | 7168 | 184.50 | 28.8% | 62.5% | 48.91 |
| 0.4.1 | 4096 | 96 | 5120 | 100.39 | 66.9% | 67.7% | 20.48 |
| 0.4.1 | 1024 | 576 | 7168 | 86.83 | 32.7% | 66.4% | 19.03 |
| 0.4.1 | 8192 | 96 | 5120 | 176.13 | 76.1% | 76.9% | 16.84 |
| 0.5.5 | 8192 | 576 | 7168 | 656.45 | 30.8% | 70.2% | 114.07 |
| 0.5.5 | 4096 | 576 | 7168 | 334.95 | 30.7% | 68.8% | 63.76 |
| 0.5.5 | 2048 | 576 | 7168 | 180.33 | 29.5% | 63.9% | 44.74 |
| 0.5.5 | 4096 | 96 | 5120 | 101.76 | 66.0% | 66.7% | 21.86 |
| 0.5.5 | 8192 | 96 | 5120 | 177.95 | 75.3% | 76.1% | 18.66 |
| 0.5.5 | 64 | 8192 | 28672 | 271.32 | 78.8% | 79.6% | 17.08 |

For long KV-A prefill, changing the projection tile inside the mixed grid lost all 186 comparisons. Changing the tile only in the last grid increased time by 1.24% for the best option averaged across six sizes. None of the tested conversion or buffer changes gave a consistent gain on the large batches. We retained the existing schedules.

## Validation

* Two R9700s split 19 projections × 21 sizes at TP=1. Six projections use checkpoint weights. Thirteen use seeded synthetic NVFP4 weights and scales, including KV-A. Each HIP graph rotates at least 128 MiB of weights and scales, alternating two BF16 inputs. We measured 13 randomized rounds after three warmups. Up to M=128, each sample replays the graph three times.
* The [reference check](check_kva.py) covers 41 sizes per compiler, including partially filled tiles. It uses the old 128-row dispatch for four interleaved K partitions and the old 1024-row dispatch for two consecutive partitions. Every output matched bit for bit at the same reduction order. The greatest sampled relative L2 error against FP32 in the full catalog was 0.002040, below 0.005.
* On each compiler all 106 WMMA, 86 conversion or fused and one mixed kernel builds showed zero VGPR spills, SGPR spills, scratch instructions and private bytes. The 32×32 tile used 249 VGPRs per thread on 0.4.1 and 245 on 0.5.5. The 64×32 tile at M=1024 used 175 and 180. The extra unroll-one schedule used between catalog sizes also passed with 152 and 177 VGPRs. Five VGPR spills ruled out an alternative swizzle on 0.4.1.
* All 94 focused vLLM tests and 493 dynamic full-graph calls passed. For 16 sequences of 256 tokens on Qwen3-4B, negative log likelihood was 1.57762 with this backend and 1.57051 with emulation. This smoke test does not exercise DeepSeek KV-A.

## Reproduce

Run `python dispatch.py --kva` and `python kva_search.py` from this directory to rebuild the CSV and both tables from the archives. For a GPU run use the [checkpoint setup](README.md#reproduce), set `weights` to the checkpoint directory, `vllm` to the tuned checkout and `run` to a new absolute directory for each compiler. The [control patch](kva-control.patch) recovers the preceding selector.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/kva-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in interleave-control reciprocal-control chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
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
    HIP_VISIBLE_DEVICES=$i python repeat_kva.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
HIP_VISIBLE_DEVICES=1 python check_kva.py "$weights"
```

With both runs complete, use `python dispatch.py --kva --data "$run041" "$run055" --backend "$backend"` to regenerate the main archive.
