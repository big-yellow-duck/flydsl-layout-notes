# R9700 · Eight-wave KV-A prefill

[Final comparison with two buffers](reuse.md)

To reproduce this version from the next checkout, apply [reuse-control.patch](reuse-control.patch) in a copy of the `rdna4` directory.

[Full catalog](mixed-tables.md) · [399-case CSV](gfx1201-vllm-mixed.csv) · [Search and repeats](mixed-trials.md) · [89-size CSV](gfx1201-vllm-mixed-trials.csv) · [Catalog graphs and ISA](gfx1201-vllm-mixed.json.gz) · [Search data](gfx1201-vllm-mixed-search.json.gz)

On the DeepSeek-V3 KV-A projection, each BF16 row has 7168 values and produces 576 outputs. At **M=8192**, paired layer time fell by **7.34% on FlyDSL 0.4.1 and 6.90% on 0.5.5** against the [previous selector](midrows.md). All 396 catalog shapes outside these three KV-A prefill cases keep their schedules.

| FlyDSL | M | Previous µs | New µs | Paired change | Ideal | Fused, previous → new | µs to save for 85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 2048 | 183.05 | 180.67 | -1.15% | 29.4% | 63.0% → 63.8% | 45.08 |
| 0.4.1 | 4096 | 341.93 | 335.25 | -1.97% | 30.6% | 67.4% → 68.8% | 64.06 |
| 0.4.1 | 8192 | 657.64 | 610.04 | -7.34% | 33.1% | 70.1% → 75.6% | 67.66 |
| 0.5.5 | 2048 | 179.63 | 178.50 | -0.49% | 29.8% | 64.2% → 64.6% | 42.90 |
| 0.5.5 | 4096 | 334.27 | 327.30 | -2.09% | 31.4% | 69.0% → 70.4% | 56.11 |
| 0.5.5 | 8192 | 644.53 | 600.11 | -6.90% | 33.6% | 71.5% → 76.8% | 57.73 |

The medians include dynamic BF16 conversion to FP8, NVFP4 decoding, group scaling, WMMA, tensor scaling and BF16 output. The time change is the median of within-round ratios, which can differ from the ratio of the displayed medians. The 85% target still requires another 176.8 µs and 156.7 µs across one call to each of the three sizes, respectively.

## What changed

The first launch converts a chunk of BF16 input. Intermediate launches project the prepared rows while other workgroups convert the next chunk. The last launch projects the remaining rows. The [earlier pipeline](grid.md) used 128 threads per workgroup throughout.

| Work per group in a mixed launch | Previous | Eight waves |
| --- | ---: | ---: |
| Threads | 128 | 256 |
| Projection tile | 128 × 64 | 256 × 64 |
| Wave grid | 2 × 2 | 4 × 2 |
| Output per wave | 64 × 32 | 64 × 32 |
| K values per stage | 128 | 128 |
| Activation load per lane per copy | 8 B | 16 B |
| BF16 values per conversion lane | 56 | 28 |
| LDS per group | 25,104 B | 41,504 B |

Doubling the row waves lets the workgroup share one decoded weight panel across twice as many rows. The number of accumulators per thread stays the same. One K128 panel has 512 K16 weight groups across its 64 columns. Each of the 256 lanes loads one pair. Each activation copy reads 16 FP8 values, and the swizzled LDS layout keeps that vector together.

A conversion group still produces one token scale. In the short schedule each lane reads seven vectors of four BF16 values. In the long schedule it reads three vectors of eight and one vector of four. In both cases, 256 × 28 covers the entire row. The quantization formula, packed weights, sum order and final 128-row WMMA grid stay unchanged.

### Choosing the chunks

Seven 256-row tiles cover 1792 rows and launch 63 projection workgroups. That is close to two groups per workgroup processor across the card. The selector repeats that chunk through the middle, using the remainder to select the initial conversion. The final projection can handle a partial 128-row tile.

| M | Previous chunks | New chunks | Launches | FP8 and scale storage |
| ---: | --- | --- | ---: | ---: |
| 2048 | 1152 + 896 | 768 + 1280 | 3 → 3 | 14.01 → 14.01 MiB |
| 4096 | 1024 + 3072 | 1024 + 1792 + 1280 | 3 → 4 | 28.02 → 28.02 MiB |
| 8192 | 1024 + 4 × 1792 | 1536 + 3 × 1792 + 1280 | 6 → 6 | 31.52 → 35.02 MiB |

The initial FP8 tensor and its FP32 scales stay live while two alternating buffers serve later chunks. The storage column counts these tensors only. The measured peak below also includes the output and allocator rounding.

The CPU checks covered all 299,593 positive M with M × 7168 below 2³¹. Every active split sums to M, every intermediate projection uses full tiles and every four-wave split matches the previous selector. Across that range the maximum temporary storage fell from 46.40 MiB to 36.77 MiB. The largest increase at a single M was 6.13 MiB. GPU timings cover up to M=32768.

The existing overlap path starts at 1696 tokens. The four-wave variant remains active at M=1696–1792, 2049–2432 and 2817–2944. It avoids short final grids that lost in testing. For instance, at M=2176 all of the tested larger grids in screen i regressed by more than 6% on FlyDSL 0.5.5. The eight-wave short schedule applies at M=1793–2048 and 2433–2560. The long schedule applies at M=2561–2816 and M ≥ 2945. No other projection uses the new schedule.

## Independent checks

The [repeat benchmark](repeat_mixed.py) used all 58 weight copies with new random activations. Each trial warmed up for three rounds and timed eleven paired HIP graph replays. Thirty sizes ran on both GPUs in both capture orders. The other 59 sizes ran once, on alternating cards. For each size we take the median of the trial ratios before computing geometric means.

| FlyDSL | Schedule | Faster / sizes | Geomean time change | Worst change | Median fused, previous → new |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | K4 conversion | 10/10 | -2.76% | -1.12% | 62.9% → 64.2% |
| 0.4.1 | K8 and K4 conversion | 71/71 | -3.86% | -0.32% | 68.1% → 70.6% |
| 0.4.1 | All changed | 81/81 | -3.72% | -0.32% | 67.9% → 70.0% |
| 0.4.1 | Unchanged | 2/8 | +0.08% | +0.47% | 64.7% → 64.6% |
| 0.5.5 | K4 conversion | 10/10 | -2.57% | -1.25% | 64.6% → 65.6% |
| 0.5.5 | K8 and K4 conversion | 71/71 | -3.87% | -0.31% | 69.3% → 72.3% |
| 0.5.5 | All changed | 81/81 | -3.71% | -0.31% | 69.0% → 71.3% |
| 0.5.5 | Unchanged | 6/8 | -0.01% | +0.33% | 66.6% → 66.6% |

All 81 sizes routed to eight waves improved on both compilers. The largest slowdowns among the eight controls were 0.47% on 0.4.1 and 0.33% on 0.5.5. At M=8192 the repeat reductions were 6.37% and 6.11%, respectively.

| FlyDSL | M | Graph trials | Median change | Worst trial | Eager change | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 2048 | 4 | -2.00% | -1.70% | -2.96% | 16.26 → 16.26 |
| 0.4.1 | 4096 | 4 | -0.88% | -0.63% | -0.74% | 32.52 → 32.52 |
| 0.4.1 | 6144 | 4 | -6.18% | -5.69% | -6.58% | 40.02 → 36.52 |
| 0.4.1 | 8192 | 4 | -6.37% | -6.14% | -6.71% | 40.52 → 44.52 |
| 0.4.1 | 12288 | 4 | -8.15% | -8.09% | -8.10% | 48.52 → 48.52 |
| 0.4.1 | 16384 | 4 | -7.94% | -7.69% | -7.60% | 50.39 → 47.77 |
| 0.4.1 | 32768 | 1 | -7.68% | -7.68% | -7.62% | 68.27 → 68.27 |
| 0.5.5 | 2048 | 4 | -1.25% | -1.01% | -3.46% | 16.26 → 16.26 |
| 0.5.5 | 4096 | 4 | -1.26% | -1.21% | -0.51% | 32.52 → 32.52 |
| 0.5.5 | 6144 | 4 | -4.79% | -4.55% | -5.70% | 40.02 → 36.52 |
| 0.5.5 | 8192 | 4 | -6.11% | -5.58% | -6.29% | 40.52 → 44.52 |
| 0.5.5 | 12288 | 4 | -6.99% | -6.92% | -7.03% | 48.52 → 48.52 |
| 0.5.5 | 16384 | 4 | -7.59% | -7.41% | -7.54% | 50.39 → 47.77 |
| 0.5.5 | 32768 | 1 | -6.69% | -6.69% | -7.05% | 68.27 → 68.27 |

The [eager check](eager_mixed.py) uses synchronized wall time on GPU 1 and includes the host launch cost. All seven sizes improved on both compilers. The additional launch at M=4096 left a smaller gain in eager execution, 0.74% on 0.4.1 and 0.51% on 0.5.5. Reductions from M=6144 through M=32768 ranged from 5.70% to 8.10%.

## Original 399 cases

| FlyDSL | Time vs draft | Time vs previous | Three changed cases | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -21.0% | -0.03% | -3.53% | 80.5% | 90.6% | 178 | 296 |
| 0.5.5 | -20.3% | -0.03% | -3.20% | 80.7% | 90.7% | 180 | 296 |

Both benchmarks used Python 3.13.18 and PyTorch 2.13.0+rocm10.1.0. The draft column measures all tuning since the initial selector. The three changes have little weight in an unweighted average over 399 shapes. Across the 396 unchanged controls, the geometric mean moved less than 0.01% on either compiler. The [ideal reference](README.md#roofline-definitions) counts logical bytes and dense FP8 work at 640 GB/s and 383 TFLOP/s. The measured fused reference uses each card’s streaming bandwidth and the throughput of its NVFP4 decode, scale and WMMA loop.

| FlyDSL | Group | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 39.2% | 0/42 | 50.7% | 1/42 |
| 0.4.1 | M=1–16 | 90.4% | 166/204 | 91.4% | 172/204 |
| 0.4.1 | M=32 | 87.3% | 10/17 | 88.3% | 10/17 |
| 0.4.1 | M=64 | 78.8% | 2/17 | 79.7% | 2/17 |
| 0.4.1 | M=128 | 47.9% | 0/17 | 87.9% | 11/17 |
| 0.4.1 | M ≥ 256 | 36.2% | 0/102 | 96.3% | 100/102 |
| 0.5.5 | N ≤ 1024 | 39.3% | 1/42 | 51.0% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 167/204 | 91.2% | 171/204 |
| 0.5.5 | M=32 | 87.2% | 10/17 | 88.2% | 11/17 |
| 0.5.5 | M=64 | 78.7% | 2/17 | 79.6% | 2/17 |
| 0.5.5 | M=128 | 48.3% | 0/17 | 87.3% | 11/17 |
| 0.5.5 | M ≥ 256 | 36.3% | 0/102 | 96.4% | 100/102 |

### Remaining time to reach 85%

For each shape below 85% of the measured fused reference, the time to save is its current layer time minus the reference time divided by 0.85. The sum counts one invocation per shape. A serving workload with a different mix of layers and token counts will weight those gaps differently.

| FlyDSL | Shapes | Cases | Below 85% ideal | Below 85% fused | Total µs to save for 85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | KV-A | 21 | 21 | 21 | 269.6 |
| 0.4.1 | BA | 21 | 21 | 20 | 92.8 |
| 0.4.1 | Wide M ≤ 32 | 221 | 45 | 39 | 60.6 |
| 0.4.1 | Wide M=64 | 17 | 15 | 15 | 79.9 |
| 0.4.1 | Wide M=128–256 | 34 | 34 | 8 | 40.7 |
| 0.4.1 | Wide M ≥ 512 | 85 | 85 | 0 | 0.0 |
| 0.5.5 | KV-A | 21 | 21 | 21 | 244.1 |
| 0.5.5 | BA | 21 | 20 | 20 | 93.3 |
| 0.5.5 | Wide M ≤ 32 | 221 | 44 | 39 | 57.3 |
| 0.5.5 | Wide M=64 | 17 | 15 | 15 | 83.6 |
| 0.5.5 | Wide M=128–256 | 34 | 34 | 8 | 32.0 |
| 0.5.5 | Wide M ≥ 512 | 85 | 85 | 0 | 0.0 |

For wide, compute-bound prefill, 85% of the ideal reference would require about 326 TFLOP/s. The [register probes](README.md#roofline-definitions) measured 254–259 TFLOP/s for FP8 WMMA alone and 140–147 TFLOP/s with NVFP4 decoding and scaling. This explains why high fused percentages can coexist with much lower ideal percentages. These measured rates are specific to the instruction sequences in the probes.

### Largest individual gaps

| FlyDSL | M | N | K | Layer µs | Ideal | Fused | µs to save for 85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 8192 | 576 | 7168 | 610.04 | 33.1% | 75.6% | 67.66 |
| 0.4.1 | 4096 | 576 | 7168 | 335.25 | 30.6% | 68.8% | 64.06 |
| 0.4.1 | 2048 | 576 | 7168 | 180.67 | 29.4% | 63.8% | 45.08 |
| 0.4.1 | 4096 | 96 | 5120 | 100.17 | 67.1% | 67.8% | 20.26 |
| 0.4.1 | 1024 | 576 | 7168 | 84.99 | 33.4% | 67.8% | 17.19 |
| 0.4.1 | 8192 | 96 | 5120 | 175.79 | 76.2% | 77.0% | 16.49 |
| 0.5.5 | 8192 | 576 | 7168 | 600.11 | 33.6% | 76.8% | 57.73 |
| 0.5.5 | 4096 | 576 | 7168 | 327.30 | 31.4% | 70.4% | 56.11 |
| 0.5.5 | 2048 | 576 | 7168 | 178.50 | 29.8% | 64.6% | 42.90 |
| 0.5.5 | 4096 | 96 | 5120 | 100.26 | 67.0% | 67.7% | 20.36 |
| 0.5.5 | 8192 | 96 | 5120 | 176.59 | 75.9% | 76.7% | 17.30 |
| 0.5.5 | 1024 | 576 | 7168 | 81.64 | 34.8% | 70.6% | 13.84 |

## Validation

The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) describes the 4,202 timed comparisons. Of 273 candidate builds, 29 used scratch and were dropped before timing. All 196 inspected production builds per compiler had zero VGPR spills, SGPR spills, scratch operations and private storage.

| FlyDSL | WMMA builds | Activation builds | Four-wave VGPRs | Short VGPRs | Long VGPRs | Max overlap relative L2 | Max catalog relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 106 | 87 | 207 | 190 | 190 | 0.001663 | 0.002040 |
| 0.5.5 | 106 | 87 | 205 | 190 | 190 | 0.001663 | 0.002040 |

The [overlap check](check_overlap.py) captured 52 sizes with two inputs per size, including zeros, small values and maxima on chunk boundaries. Every full output matched separate FP8 conversion and WMMA bit for bit. Every catalog case kept the previous sampled error. Both compiler versions passed [counter isolation](check_counters.py). The local vLLM checkout passed 107 focused tests and 630 dynamic full-graph calls using the eager backend of `torch.compile`. A 16-sample Qwen3-4B integration check yielded negative log likelihood 1.57762 with FlyDSL and 1.57051 with emulation, matching the previous run.

## Reproduce

Run `python dispatch.py --mixed` and `python mixed_search.py` here to regenerate the CSVs and tables from the archives. For GPU replay, follow the [checkpoint setup](README.md#reproduce) and set `weights` to the checkpoint directory and `vllm` to the tuned checkout. Use a separate absolute `run` directory per compiler. The [control patch](mixed-control.patch) restores the previous selector, activation kernel and WMMA kernel in a copy.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/mixed-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in midrows-control rowwaves-control grid-control ba-control kva-control interleave-control reciprocal-control chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_counters.py
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --retile --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_mixed.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
HIP_VISIBLE_DEVICES=1 python eager_mixed.py "$weights" "$run"
```

After both runs, use `python dispatch.py --mixed --data "$run041" "$run055" --backend "$backend"` to regenerate the catalog archive.
