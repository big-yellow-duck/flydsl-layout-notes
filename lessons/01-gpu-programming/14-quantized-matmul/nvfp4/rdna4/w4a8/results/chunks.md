# R9700 · Pipelined KV-A prefill

[Next comparison · Narrow WMMA conversion](reciprocal.md)

To replay this version from the next checkout, apply [reciprocal-control.patch](reciprocal-control.patch) in a copy of the `rdna4` directory.

[Batch and projection tables](chunks-tables.md) · [Per-shape CSV](gfx1201-vllm-chunks.csv) · [Graph samples and ISA](gfx1201-vllm-chunks.json.gz) · [Tuning runs](gfx1201-vllm-chunks-search.json.gz)

For the DeepSeek-V3 standalone KV-A projection (N=576, K=7168), geometric mean BF16 layer latency fell **5.24% on FlyDSL 0.4.1 and 5.71% on 0.5.5** relative to the [previous selector](vectors.md). Three of the 399 catalog cases use the new schedule. All three remain below 85% of the measured fused reference.

| FlyDSL | M | N | K | Previous µs | New µs | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 2048 | 576 | 7168 | 197.37 | 181.84 | -7.75% | 29.3% | 58.4% → 63.4% |
| 0.4.1 | 4096 | 576 | 7168 | 357.98 | 342.29 | -4.36% | 30.0% | 64.4% → 67.3% |
| 0.4.1 | 8192 | 576 | 7168 | 694.72 | 670.43 | -3.55% | 30.1% | 66.4% → 68.8% |
| 0.5.5 | 2048 | 576 | 7168 | 193.57 | 178.51 | -8.07% | 29.8% | 59.5% → 64.6% |
| 0.5.5 | 4096 | 576 | 7168 | 352.65 | 333.95 | -5.21% | 30.8% | 65.4% → 69.0% |
| 0.5.5 | 8192 | 576 | 7168 | 683.39 | 657.44 | -3.81% | 30.7% | 67.5% → 70.1% |

The change is the median of paired latency ratios. Dividing two median times can give a slightly different result. Negative changes mean less time.

## How the pipeline works

The [earlier schedule](overlap.md) converted the entire activation through M=3839. Above that it used two chunks and interleaved one WMMA workgroup with two conversion workgroups. We changed both the chunk boundaries and the order of workgroup IDs. The new mixed grid assigns the first IDs to all projection tiles, then assigns one workgroup per row of the next chunk. Workgroups can run concurrently because they access disjoint rows. The stream orders successive grids.

At M=8192 the graph runs four kernels.

1. Convert rows 0–1023 from BF16 to FP8 with one FP32 scale per row.
2. Project these rows with 72 workgroups. In the same grid, 3072 more workgroups convert rows 1024–4095.
3. Project the second chunk with 216 workgroups while 4096 workgroups convert rows 4096–8191.
4. Run the existing WMMA kernel on the last 4096 rows.

Each projection workgroup computes one unsplit 128×64 tile. Each conversion workgroup uses 128 threads, each reading seven vectors of eight BF16 values. The LUT, K16 scaling, accumulation order and final multipliers stay the same. No new tuning parameter or stream is required.

| M | Chunk sizes | Kernel launches, previous → new |
| ---: | --- | ---: |
| 2048 | 1152 + 896 | 2 → 3 |
| 4096 | 1024 + 3072 | 3 → 3 |
| 8192 | 1024 + 3072 + 4096 | 3 → 4 |
| 16384 | 1024 + 5 × 3072 | 3 → 7 |

* Through M=1695 the original schedule stays in place. The new rule applies only to this projection when the wrapper selects BF16 conversion. Prepared FP8 and FP16 paths are unchanged.
* At M=1696–3968 the first chunk spans seven to nine full row tiles. Each row tile requires nine workgroups. The selector favors a final grid near a multiple of 32 workgroups, an empirical choice from the sweep.
* From M=3969 the first chunk contains 1024 rows. The selector takes successive 3072-row chunks while leaving at least 1280 rows for the final WMMA grid. The first extra chunk appears at M=5376.

Two alternating buffers let a later conversion reuse space after the previous projection finishes with it. The first conversion owns separate storage. Across all 299,593 positive M values allowed by the conversion index bound, the schedule needs at most 8447 rows of FP8 data and scales, or 57.78 MiB before allocator rounding. We checked the partition arithmetic on CPU throughout that range. GPU measurements stop at M=32768.

| M | Chunks | Previous peak MiB | New peak MiB |
| ---: | ---: | ---: | ---: |
| 2048 | 2 | 16.26 | 16.26 |
| 4096 | 2 | 32.52 | 32.52 |
| 8192 | 3 | 65.03 | 65.03 |
| 16384 | 6 | 130.06 | 67.03 |
| 32768 | 11 | 260.12 | 92.03 |

These measurements use the median increase in peak allocated memory for a single eager call on 0.5.5, including BF16 output. Graph pools, inputs and weights are excluded.

## Repeatability and batch boundaries

We repeated each catalog comparison six times per R9700 with fresh inputs and balanced graph capture order. Each trial rotated 58 layers, discarded three warmups and measured 11 randomized rounds.

| FlyDSL | M | Faster trials | Median change | Range |
| --- | ---: | ---: | ---: | --- |
| 0.4.1 | 2048 | 12/12 | -7.17% | -7.97% to -6.59% |
| 0.4.1 | 4096 | 12/12 | -4.93% | -5.23% to -4.67% |
| 0.4.1 | 8192 | 12/12 | -3.72% | -3.80% to -3.58% |
| 0.5.5 | 2048 | 12/12 | -7.44% | -8.50% to -7.01% |
| 0.5.5 | 4096 | 12/12 | -5.34% | -5.52% to -5.22% |
| 0.5.5 | 8192 | 12/12 | -4.05% | -4.19% to -4.01% |

On 40 additional batch sizes with the same 58-layer rotation on GPU 1, the initial candidate starting at M=1665 won 38/40 on 0.4.1 (-5.46% geometric mean change) and 40/40 on 0.5.5 (-5.70% geometric mean change). The table includes selected boundaries, long sequences and every observed slowdown. Each size has one trial per compiler.

| FlyDSL | M | Previous µs | New µs | Change |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 1665 | 152.86 | 154.30 | +0.41% |
| 0.4.1 | 1673 | 153.14 | 154.24 | +0.72% |
| 0.4.1 | 3969 | 363.02 | 346.61 | -4.51% |
| 0.4.1 | 5376 | 472.31 | 450.80 | -4.58% |
| 0.4.1 | 8448 | 745.09 | 694.64 | -6.72% |
| 0.4.1 | 16384 | 1437.17 | 1333.89 | -7.16% |
| 0.4.1 | 32768 | 2905.92 | 2659.18 | -8.57% |
| 0.5.5 | 1665 | 150.76 | 149.80 | -0.32% |
| 0.5.5 | 3969 | 359.24 | 338.71 | -5.21% |
| 0.5.5 | 5376 | 465.77 | 443.55 | -4.64% |
| 0.5.5 | 8448 | 735.88 | 685.23 | -6.89% |
| 0.5.5 | 16384 | 1425.33 | 1317.24 | -7.57% |
| 0.5.5 | 32768 | 2882.42 | 2631.07 | -8.71% |

### Rechecking the first tile

The longer rotation gave two small regressions close to M=1665 on 0.4.1. We repeated seven nearby sizes six times per GPU, alternating capture order and using new inputs. Each entry is the median of the paired changes across trials.

| FlyDSL | M | Faster trials | GPU 0 | GPU 1 | Both GPUs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1665 | 1/12 | +0.08% | +0.32% | +0.25% |
| 0.4.1 | 1673 | 1/12 | +0.09% | +0.23% | +0.11% |
| 0.4.1 | 1696 | 12/12 | -0.67% | -0.57% | -0.63% |
| 0.4.1 | 1728 | 12/12 | -1.42% | -1.32% | -1.34% |
| 0.4.1 | 1760 | 12/12 | -2.81% | -2.62% | -2.71% |
| 0.4.1 | 1792 | 12/12 | -4.33% | -4.11% | -4.24% |
| 0.4.1 | 1793 | 12/12 | -2.98% | -2.78% | -2.86% |
| 0.5.5 | 1665 | 12/12 | -0.38% | -0.44% | -0.41% |
| 0.5.5 | 1673 | 12/12 | -0.56% | -0.58% | -0.57% |
| 0.5.5 | 1696 | 12/12 | -1.51% | -1.15% | -1.30% |
| 0.5.5 | 1728 | 12/12 | -2.18% | -2.08% | -2.12% |
| 0.5.5 | 1760 | 12/12 | -3.31% | -3.44% | -3.38% |
| 0.5.5 | 1792 | 12/12 | -4.84% | -5.03% | -4.94% |
| 0.5.5 | 1793 | 12/12 | -2.64% | -2.95% | -2.84% |

The final cutoff is **M=1696**. The first two sizes lost 11 of 12 trials each on 0.4.1. Each compiler won all 60 trials from M=1696 through 1793. The 38 larger sizes in the 40-size screen all improved on both compilers. Below the cutoff the selector retains standalone conversion, including the two sizes that improved only on 0.5.5.

We measured the 399 cases before moving the cutoff. None falls in the excluded range of 1665–1695. We verified that the cutoff was the only source change and checked all 399 schedules on both versions. The search archive preserves the timing source hashes. The graph archive records the final checkout and the repeated output checks, including both sides of the new cutoff.

### Chunk selection

The earlier tuning sweep used 12 layers and nine measured rounds. These results include the points used to select the schedule. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) describes the 4776 comparisons and excluded attempts.

| FlyDSL | M range | Faster sizes | Geometric mean change | Range |
| --- | ---: | ---: | ---: | --- |
| 0.4.1 | 1665–3968 | 56/56 | -7.06% | -13.93% to -0.31% |
| 0.4.1 | 3969–5375 | 32/32 | -4.58% | -9.23% to -0.56% |
| 0.4.1 | 5376–8192 | 19/19 | -4.72% | -8.09% to -3.41% |
| 0.4.1 | 8193–32768 | 15/15 | -6.96% | -9.14% to -3.24% |
| 0.4.1 | 1665–32768 | 122/122 | -6.04% | -13.93% to -0.31% |
| 0.5.5 | 1665–3968 | 56/56 | -7.10% | -13.38% to -0.86% |
| 0.5.5 | 3969–5375 | 32/32 | -4.61% | -9.29% to -0.86% |
| 0.5.5 | 5376–8192 | 19/19 | -5.09% | -8.72% to -3.50% |
| 0.5.5 | 8193–32768 | 15/15 | -7.13% | -9.21% to -3.28% |
| 0.5.5 | 1665–32768 | 122/122 | -6.14% | -13.38% to -0.86% |

### Traversal and caching

With the chunk sizes fixed, we tried 23 other combinations of row traversal and input or weight cache modifiers. Each ran at 16 sizes on a 12-layer rotation for nine rounds after three warmups. The control groups four row tiles and uses modifiers 0 for FP8 activations and 6 for weights. The four lowest geometric mean latencies per compiler follow.

| FlyDSL | Row tiles | Activation modifier | Weight modifier | Faster sizes | Geometric mean change | Range |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0.4.1 | 4 | 0 | 0 | 13/16 | -0.33% | -0.88% to +0.18% |
| 0.4.1 | 1 | 0 | 0 | 7/16 | -0.11% | -2.44% to +0.99% |
| 0.4.1 | 16 | 0 | 6 | 5/16 | +0.20% | -0.77% to +1.08% |
| 0.4.1 | 2 | 0 | 0 | 4/16 | +0.20% | -0.40% to +0.79% |
| 0.5.5 | 4 | 0 | 0 | 12/16 | -0.22% | -0.99% to +0.70% |
| 0.5.5 | 1 | 0 | 0 | 6/16 | +0.01% | -0.93% to +0.55% |
| 0.5.5 | 2 | 0 | 0 | 4/16 | +0.12% | -0.70% to +0.86% |
| 0.5.5 | 1 | 0 | 6 | 4/16 | +0.39% | -0.72% to +1.08% |

We compared the best short-sweep configuration against the original cache modifiers using 58 layers, six trials per card and balanced capture order. This comparison uses the candidate pipeline on both sides, including at the two sizes since excluded from dispatch.

| FlyDSL | M | Faster trials | GPU 0 | GPU 1 | Both GPUs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1665 | 9/12 | -0.15% | -0.29% | -0.23% |
| 0.4.1 | 1673 | 9/12 | -0.09% | -0.36% | -0.27% |
| 0.4.1 | 2048 | 8/12 | -0.43% | +0.08% | -0.13% |
| 0.4.1 | 4096 | 12/12 | -0.17% | -0.15% | -0.15% |
| 0.4.1 | 8192 | 12/12 | -0.23% | -0.19% | -0.21% |
| 0.5.5 | 1665 | 11/12 | -0.19% | -0.18% | -0.18% |
| 0.5.5 | 1673 | 11/12 | -0.19% | -0.26% | -0.21% |
| 0.5.5 | 2048 | 6/12 | +0.06% | -0.03% | -0.03% |
| 0.5.5 | 4096 | 12/12 | -0.20% | -0.37% | -0.31% |
| 0.5.5 | 8192 | 12/12 | -0.24% | -0.23% | -0.24% |

Changing the weight modifier to 0 saved 0.15–0.31% at M=4096 and 8192. At M=2048 the effect depended on the card. We retained the existing modifier for now. Extending a cache override throughout prefill would require evidence beyond those two long sequences. All 96 mixed and final kernel builds in this sweep passed the register and scratch checks.

## Entire catalog

Each R9700 ran a fixed subset of projections, covering all 21 batch sizes per projection. The graphs rotate at least 128 MiB of weights and scales and alternate two activation buffers. After three warmups we measured 13 randomized rounds with HIP events, using three rotations per sample through M=128 and one above. All times include BF16 conversion, projection and output. The [draft](README.md), previous selector and new selector ran together. Time changes use geometric means. Holding unchanged cases fixed assigns a ratio of one to all 396 unaffected cases to isolate the effect of this change.

| FlyDSL | Time vs draft | Time vs previous | Holding unchanged cases fixed | Three changed cases | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.7% | -0.06% | -0.040% | -5.24% | 79.7% | 90.3% | 179 | 297 |
| 0.5.5 | -20.0% | -0.07% | -0.044% | -5.71% | 80.6% | 90.7% | 179 | 295 |

The [ideal roofline](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s with one read per input and one output write. The fused reference uses each card's streaming bandwidth and a register loop including LUT decode and K16 scaling. It is a diagnostic for the instruction mix. The 85% hardware target remains out of reach for many shapes. In particular, KV-A still materializes FP8 activations. Larger wide projections can approach the fused reference while spending substantial time decoding and scaling weights.

On 125 of the 399 cases, reaching 85% of ideal would require exceeding the measured fused reference. In 14 cases the time budget is shorter than the [2.18 µs graph launch probe](launch.json). Both quantities help interpret the results. Neither is a hard lower bound on every implementation.

The 396 unchanged cases moved -0.02% and -0.03% in geometric mean latency. None of the three changes crossed the 85% threshold on either metric. Changes to the threshold counts come from timing variation on unaffected schedules.

The first row per compiler covers all narrow projections. Subsequent rows cover only N > 1024.

| FlyDSL | Cases | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 36.8% | 0/42 | 49.8% | 1/42 |
| 0.4.1 | M=1–16 | 90.3% | 167/204 | 91.3% | 174/204 |
| 0.4.1 | M=32 | 86.5% | 10/17 | 87.4% | 10/17 |
| 0.4.1 | M=64 | 78.2% | 2/17 | 79.0% | 2/17 |
| 0.4.1 | M=128 | 47.1% | 0/17 | 86.9% | 11/17 |
| 0.4.1 | M ≥ 256 | 36.1% | 0/102 | 95.3% | 99/102 |
| 0.5.5 | N ≤ 1024 | 37.2% | 1/42 | 50.2% | 1/42 |
| 0.5.5 | M=1–16 | 90.0% | 166/204 | 91.1% | 170/204 |
| 0.5.5 | M=32 | 86.8% | 10/17 | 87.7% | 11/17 |
| 0.5.5 | M=64 | 78.0% | 2/17 | 79.0% | 2/17 |
| 0.5.5 | M=128 | 48.6% | 0/17 | 87.1% | 11/17 |
| 0.5.5 | M ≥ 256 | 36.1% | 0/102 | 95.9% | 100/102 |

### Model coverage

The [RDNA 3 shape catalog](../../../rdna3/w4a16/results/gfx1151-vllm-model-shapes.md) supplies the projection dimensions. Six projections use Qwen3.8-27B checkpoint weights and 13 use synthetic weights. Every call uses generated BF16 activations. We give each projection and batch size equal weight. The results describe individual layers and do not estimate end-to-end serving throughput.

| FlyDSL | Weights | Cases | Time vs draft | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Qwen3.8-27B checkpoint | 126 | -26.3% | 82.0% | 61 | 92.1% | 96 |
| 0.4.1 | Synthetic weights | 273 | -17.9% | 78.3% | 118 | 90.1% | 201 |
| 0.5.5 | Qwen3.8-27B checkpoint | 126 | -26.1% | 82.0% | 62 | 91.9% | 96 |
| 0.5.5 | Synthetic weights | 273 | -17.0% | 79.0% | 117 | 90.4% | 199 |

## Where the largest gaps remain

These six 0.5.5 layer calls need the largest absolute time savings to reach 85% of the fused reference. The KV-A projection at M=8192 still needs about 115 µs less per call. For coverage across more models, M=64 remains a distinct problem. Only two of the 17 wider projections reached 85% fused on either compiler.

| M | N | K | Current µs | Ideal | Fused | Time to save for 85% fused, µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 576 | 7168 | 657.44 | 30.7% | 70.1% | 115.06 |
| 4096 | 576 | 7168 | 333.95 | 30.8% | 69.0% | 62.76 |
| 2048 | 576 | 7168 | 178.51 | 29.8% | 64.6% | 42.91 |
| 4096 | 96 | 5120 | 102.90 | 65.3% | 66.0% | 23.00 |
| 8192 | 96 | 5120 | 181.22 | 73.9% | 74.7% | 21.93 |
| 1024 | 576 | 7168 | 87.35 | 32.5% | 66.0% | 19.56 |

## Validation

* All 399 captured results per compiler matched the previous selector exactly. The maximum sampled relative L2 error against FP32 multiplication of unpacked weights and the same quantized inputs was 0.204%, below the 0.5% limit.
* For each compiler, 104 captured outputs across 52 sizes from M=1664 through 32768 exactly matched separate conversion followed by WMMA. The checks include partial tiles and reuse of both buffers.
* The 106 WMMA and 86 activation or fused kernel resource records per compiler matched the previous run. The mixed kernel used 205 VGPRs on 0.5.5 and 207 on 0.4.1, with 24 SGPRs and 25,104 bytes of LDS. All 386 audited binaries had zero register spills, scratch instructions and private segment bytes.
* The vLLM test subset passed 90 tests. Another 450 dynamic full-graph calls passed. Qwen3-4B negative log likelihood on 16 sequences of 256 tokens stayed at 1.577625 for FlyDSL and 1.570515 for emulation. This smoke test exercises other projections. The KV-A inputs here are synthetic.

## Reproduce

Run `python dispatch.py --chunks` in this directory to regenerate the tables and CSV on CPU. For a GPU run, set `vllm` to the tuned checkout, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory per compiler. The boundary and cache modes also replay the rejected M=1665 and 1673 candidates explicitly. The [control patch](chunks-control.patch) restores the preceding implementation in a separate package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/chunks-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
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
    HIP_VISIBLE_DEVICES=$i python repeat_chunks.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_chunks.py "$weights" "$run" --index "$i" --boundary &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_chunks.py "$weights" "$run" --index "$i" --cache &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Once both runs finish, run `python dispatch.py --chunks --data "$run041" "$run055" --backend "$backend"`.
