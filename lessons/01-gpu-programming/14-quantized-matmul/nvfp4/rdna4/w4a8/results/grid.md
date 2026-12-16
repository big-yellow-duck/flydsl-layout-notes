# R9700 · Scheduling KV-A prefill

[Next comparison · M=64 row waves](rowwaves.md)

To replay this version from the next checkout, apply [rowwaves-control.patch](rowwaves-control.patch) in a copy of the `rdna4` directory.

[All projections](grid-tables.md) · [Per-shape CSV](gfx1201-vllm-grid.csv) · [All grid trials](grid-trials.md) · [Graph timings and ISA](gfx1201-vllm-grid.json.gz) · [Search and repeats](gfx1201-vllm-grid-search.json.gz)

The DeepSeek-V3 standalone KV-A projection has 576 outputs and 7168 inputs. At M=8192, scheduling shorter chunks reduced BF16 layer latency **2.17% on FlyDSL 0.4.1 and 1.94% on 0.5.5** relative to the [preceding selector](ba.md). Each layer now uses six graph nodes and 43.75% less temporary storage for FP8 activations and scales at this size.

| FlyDSL | M | N | K | Previous µs | New µs | Time change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 8192 | 576 | 7168 | 674.58 | 661.06 | -2.17% | 30.5% | 68.3% → 69.7% |
| 0.5.5 | 8192 | 576 | 7168 | 657.91 | 645.17 | -1.94% | 31.3% | 70.1% → 71.5% |

This is the only changed schedule in the original 399 cases. The other affected sequence lengths fall between or beyond the 21 catalog sizes. Times include BF16 activation conversion, NVFP4 projection, scaling and BF16 output. Changes use the median of paired ratios. Dividing the displayed medians can give a slightly different result.

## Where the time goes

Before retuning, we measured the [standalone operations](kv_cost.py) and the full pipelined layer separately on each compiler. The last column subtracts layer time from the sum of the two standalone measurements. This estimate includes differences in cache behavior and launch overhead.

| FlyDSL | GPU | M | Conversion µs | Prepared WMMA µs | Previous layer µs | Difference µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1 | 2048 | 74.42 | 130.40 | 182.05 | 22.77 |
| 0.4.1 | 1 | 4096 | 146.74 | 232.01 | 339.03 | 39.71 |
| 0.4.1 | 1 | 8192 | 290.07 | 462.61 | 667.79 | 84.89 |
| 0.5.5 | 0 | 2048 | 74.32 | 122.37 | 174.44 | 22.25 |
| 0.5.5 | 0 | 4096 | 146.72 | 226.32 | 331.49 | 41.55 |
| 0.5.5 | 0 | 8192 | 289.92 | 457.30 | 643.90 | 103.31 |

Each 128×64 WMMA tile covers 64 of 576 columns. Fourteen 128-row tiles give **126 projection workgroups**, close to four groups of 32. The mixed grid queues these projection workgroups first. The remaining workgroups convert the next chunk, one row each. Chunking changes the number of workgroups in each launch, the amount of conversion that can run during WMMA and the size of the temporary arrays.

At M=8192, the previous chunks held 1024, 3072 and 4096 rows. The new chunks hold 1024, 1792, 1792, 1792 and 1792 rows. The kernel still uses one stream and the same 128 threads per workgroup, WMMA tiles, reduction order, scales and repacked weights.

| Launch | Projection rows | Projection workgroups | Rows converted |
| ---: | --- | ---: | --- |
| 1 | — | 0 | 0–1023 |
| 2 | 0–1023 | 72 | 1024–2815 |
| 3 | 1024–2815 | 126 | 2816–4607 |
| 4 | 2816–4607 | 126 | 4608–6399 |
| 5 | 4608–6399 | 126 | 6400–8191 |
| 6 | 6400–8191 | 126 | — |

### How much time is left to save?

At M=8192 on GPU 0 the measured fused reference gives a budget of **542.38 µs** for 85%. The new 0.5.5 layer still needs to save **102.79 µs**. If the standalone conversion and WMMA timings stayed fixed, reaching that target would require hiding about 205 µs of their combined 747 µs. The ideal reference allows only 237.5 µs at 85%, well below the measured time for prepared WMMA alone. These estimates tell us how far a scheduling change can go with the current kernels.

## Selection rule

For this projection with BF16 inputs, overlap starts at M=1696 as before. Let T be the number of 128-row tiles, rounded up. Reserve the following intermediate chunks, then split the remaining tiles between the first and last launches.

| T | Intermediate chunks |
| --- | --- |
| Up to 32, or 36 | None |
| 39–41 | One chunk of 21 tiles |
| 46 or 53 | One chunk of 24 tiles |
| Other sizes | Repeat 14 tiles ⌊T / 14⌋ − 1 times |

The first chunk takes seven to ten full tiles. For the last chunk we target a multiple of 32 workgroups, rounding down to a whole number of nine-workgroup row tiles. Only the last chunk may end in a partial tile.

The [3,910 candidate comparisons](../../../../../../../experiments/nvfp4-rdna4/README.md) explain the exceptions. For example, M=4096 uses two chunks of 1024 and 3072 rows. Adding a 1792-row chunk there cost time on both compilers. At 46 or 53 tiles, one 24-tile middle chunk avoids a launch and leaves 14 or 21 tiles in the final grid.

## Full-rotation repeats

We alternated two BF16 inputs across 58 synthetic NVFP4 weights and scales. Each trial used three warmups and 11 randomized HIP graph rounds. At 13 sizes both GPUs repeated the comparison in both capture orders. The remaining sizes each ran once. The [per-size table](grid-trials.md) shows every measured change. Each size contributes its median trial ratio once to the geometric mean.

| FlyDSL | M range | Faster sizes | Mean change | Worst change |
| --- | --- | ---: | ---: | ---: |
| 0.4.1 | 1696–4096 | 11/11 | -2.81% | -1.58% |
| 0.4.1 | 4097–6784 | 25/25 | -3.15% | -0.54% |
| 0.4.1 | 6785–8191 | 12/12 | -3.09% | -1.45% |
| 0.4.1 | 8192 | 1/1 | -1.72% | -1.72% |
| 0.4.1 | 8193–16384 | 25/25 | -2.44% | -0.72% |
| 0.4.1 | 16385–32768 | 3/3 | -3.03% | -2.86% |
| 0.4.1 | All | 77/77 | -2.84% | -0.54% |
| 0.5.5 | 1696–4096 | 11/11 | -2.38% | -1.36% |
| 0.5.5 | 4097–6784 | 25/25 | -2.96% | -0.29% |
| 0.5.5 | 6785–8191 | 12/12 | -2.90% | -0.64% |
| 0.5.5 | 8192 | 1/1 | -2.03% | -2.03% |
| 0.5.5 | 8193–16384 | 25/25 | -2.84% | -1.08% |
| 0.5.5 | 16385–32768 | 3/3 | -3.33% | -3.22% |
| 0.5.5 | All | 77/77 | -2.83% | -0.29% |

All 232 trials improved. In the shorter 16-weight sweep on 0.4.1, M=9217 had regressed by 0.41%. All eight full-rotation checks across both compilers and both GPUs at that size improved. We kept the same rule for this partial tile.

| FlyDSL | M | Faster trials | Median change | Range |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 2049 | 4/4 | -2.65% | -2.99% to -1.53% |
| 0.4.1 | 2176 | 4/4 | -3.74% | -3.87% to -3.50% |
| 0.4.1 | 4224 | 4/4 | -5.05% | -5.43% to -4.86% |
| 0.4.1 | 5120 | 4/4 | -0.70% | -0.75% to -0.66% |
| 0.4.1 | 6144 | 4/4 | -2.43% | -2.89% to -2.27% |
| 0.4.1 | 6272 | 4/4 | -0.64% | -0.84% to -0.35% |
| 0.4.1 | 6785 | 4/4 | -3.11% | -3.26% to -3.08% |
| 0.4.1 | 8191 | 4/4 | -1.77% | -1.85% to -1.71% |
| 0.4.1 | 8192 | 4/4 | -1.72% | -1.76% to -1.62% |
| 0.4.1 | 8193 | 4/4 | -4.67% | -4.75% to -4.60% |
| 0.4.1 | 9217 | 4/4 | -1.75% | -1.97% to -0.70% |
| 0.4.1 | 12288 | 4/4 | -1.43% | -1.84% to -1.20% |
| 0.4.1 | 16384 | 4/4 | -2.36% | -2.48% to -2.16% |
| 0.5.5 | 2049 | 4/4 | -1.72% | -3.13% to -0.73% |
| 0.5.5 | 2176 | 4/4 | -3.43% | -3.61% to -3.08% |
| 0.5.5 | 4224 | 4/4 | -4.26% | -4.68% to -4.07% |
| 0.5.5 | 5120 | 4/4 | -0.41% | -0.57% to -0.24% |
| 0.5.5 | 6144 | 4/4 | -2.65% | -2.96% to -1.80% |
| 0.5.5 | 6272 | 4/4 | -0.29% | -0.49% to -0.10% |
| 0.5.5 | 6785 | 4/4 | -2.73% | -2.83% to -2.31% |
| 0.5.5 | 8191 | 4/4 | -2.05% | -2.09% to -1.95% |
| 0.5.5 | 8192 | 4/4 | -2.03% | -2.08% to -1.98% |
| 0.5.5 | 8193 | 4/4 | -4.90% | -5.01% to -4.74% |
| 0.5.5 | 9217 | 4/4 | -2.40% | -2.74% to -2.32% |
| 0.5.5 | 12288 | 4/4 | -2.68% | -3.00% to -2.64% |
| 0.5.5 | 16384 | 4/4 | -2.35% | -2.51% to -2.32% |

## Memory and launch count

These are median increases in peak allocated memory for one eager layer on 0.5.5. They include the output. The graph pool, weights and inputs are excluded.

| M | Previous launches | New launches | Previous MiB | New MiB |
| ---: | ---: | ---: | ---: | ---: |
| 2176 | 3 | 3 | 17.27 | 17.27 |
| 4224 | 3 | 4 | 33.53 | 33.53 |
| 5120 | 3 | 4 | 40.64 | 40.64 |
| 6144 | 4 | 5 | 48.77 | 40.02 |
| 8192 | 4 | 6 | 65.03 | 40.52 |
| 12288 | 6 | 8 | 62.53 | 48.52 |
| 16384 | 7 | 11 | 67.03 | 50.39 |
| 24576 | 10 | 15 | 76.03 | 60.27 |
| 32768 | 12 | 20 | 92.03 | 68.27 |

The first chunk has its own FP8 storage. Subsequent chunks alternate between two buffers, each sized for its largest use. At M=8192 the temporary arrays hold 4608 rows instead of 8192. Over all 299,593 positive row counts satisfying M × 7168 < 2³¹, we checked that the row counts sum to M and that every chunk before the last contains whole tiles. The maximum workspace fell from 8447 rows (57.78 MiB) to 6784 rows (46.40 MiB) before allocator rounding. Launch count grows with M. GPU timings cover up to 32768 rows.

## Eager execution

The [eager comparison](eager_grid.py) uses the same overlap function with each plan computed in advance. It includes Python submission, allocations and GPU work with one synchronization per 58-layer rotation. Eleven randomized wall-clock samples follow three warmups.

| FlyDSL | GPU | M | Previous µs | New µs | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1 | 2176 | 200.10 | 191.99 | -3.88% |
| 0.4.1 | 1 | 4224 | 368.92 | 351.14 | -4.97% |
| 0.4.1 | 1 | 6144 | 514.15 | 503.56 | -1.83% |
| 0.4.1 | 1 | 8192 | 677.35 | 664.95 | -1.82% |
| 0.4.1 | 1 | 12288 | 1005.78 | 977.21 | -2.70% |
| 0.4.1 | 1 | 16384 | 1321.05 | 1293.81 | -2.06% |
| 0.4.1 | 1 | 32768 | 2637.43 | 2560.21 | -2.91% |
| 0.5.5 | 0 | 2176 | 196.51 | 189.25 | -3.10% |
| 0.5.5 | 0 | 4224 | 364.74 | 351.44 | -4.00% |
| 0.5.5 | 0 | 6144 | 507.59 | 491.63 | -2.77% |
| 0.5.5 | 0 | 8192 | 671.09 | 657.82 | -2.02% |
| 0.5.5 | 0 | 12288 | 994.99 | 966.86 | -2.69% |
| 0.5.5 | 0 | 16384 | 1310.36 | 1278.98 | -2.40% |
| 0.5.5 | 0 | 32768 | 2613.77 | 2511.20 | -4.12% |

Latency fell in all 14 eager comparisons. At M=8192, despite two extra launches, eager latency fell 1.82% on 0.4.1 and 2.02% on 0.5.5. Each compiler used one GPU in this check, so the difference between those percentages also includes card variation.

## Roofline across 399 cases

The [ideal reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses the card’s measured streaming bandwidth and the NVFP4 decode, WMMA and scaling loop. Both count logical tensor sizes. The fixed column holds all 398 unchanged cases at a time ratio of one. KV-A at M=8192 remains below 85% of both references. Any change in coverage comes from timing variation on unchanged cases.

| FlyDSL | Time vs draft | Time vs previous | Time vs previous, fixed | Time on KV-A M=8192 | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -21.1% | -0.01% | -0.006% | -2.17% | 79.7% | 90.6% | 174 | 287 |
| 0.5.5 | -20.3% | -0.01% | -0.005% | -1.94% | 80.8% | 90.6% | 177 | 293 |

| FlyDSL | Cases | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 38.7% | 0/42 | 50.9% | 0/42 |
| 0.4.1 | M=1–16 | 90.2% | 162/204 | 91.2% | 169/204 |
| 0.4.1 | M=32 | 87.1% | 10/17 | 88.2% | 10/17 |
| 0.4.1 | M=64 | 77.3% | 2/17 | 78.2% | 2/17 |
| 0.4.1 | M=128 | 46.0% | 0/17 | 84.2% | 8/17 |
| 0.4.1 | M ≥ 256 | 35.5% | 0/102 | 94.2% | 98/102 |
| 0.5.5 | N ≤ 1024 | 39.2% | 1/42 | 51.0% | 1/42 |
| 0.5.5 | M=1–16 | 90.2% | 165/204 | 91.2% | 169/204 |
| 0.5.5 | M=32 | 86.9% | 10/17 | 87.9% | 10/17 |
| 0.5.5 | M=64 | 77.5% | 1/17 | 78.3% | 2/17 |
| 0.5.5 | M=128 | 48.4% | 0/17 | 87.0% | 11/17 |
| 0.5.5 | M ≥ 256 | 35.9% | 0/102 | 95.6% | 100/102 |

### Remaining gaps

The last column sums latency above the 85% fused budget assuming one call to each listed case. A serving workload has its own mix. Wide projections have N > 1024.

| FlyDSL | Cases | Count | Below 85% ideal | Below 85% fused | Total µs to save for 85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | KV-A | 21 | 21 | 21 | 337.3 |
| 0.4.1 | BA | 21 | 21 | 21 | 95.9 |
| 0.4.1 | Wide M ≤ 32 | 221 | 49 | 42 | 64.1 |
| 0.4.1 | Wide M=64 | 17 | 15 | 15 | 99.0 |
| 0.4.1 | Wide M=128–256 | 34 | 34 | 11 | 60.8 |
| 0.4.1 | Wide M ≥ 512 | 85 | 85 | 2 | 1.3 |
| 0.5.5 | KV-A | 21 | 21 | 21 | 301.1 |
| 0.5.5 | BA | 21 | 20 | 20 | 97.6 |
| 0.5.5 | Wide M ≤ 32 | 221 | 46 | 42 | 59.1 |
| 0.5.5 | Wide M=64 | 17 | 16 | 15 | 94.9 |
| 0.5.5 | Wide M=128–256 | 34 | 34 | 8 | 34.8 |
| 0.5.5 | Wide M ≥ 512 | 85 | 85 | 0 | 0.0 |

| FlyDSL | M | N | K | Layer µs | Ideal | Fused | µs to save for 85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 8192 | 576 | 7168 | 661.06 | 30.5% | 69.7% | 118.68 |
| 0.4.1 | 4096 | 576 | 7168 | 344.32 | 29.8% | 66.9% | 73.13 |
| 0.4.1 | 2048 | 576 | 7168 | 185.13 | 28.7% | 62.3% | 49.54 |
| 0.4.1 | 4096 | 96 | 5120 | 101.23 | 66.4% | 67.1% | 21.33 |
| 0.4.1 | 1024 | 576 | 7168 | 86.08 | 33.0% | 66.9% | 18.28 |
| 0.4.1 | 8192 | 96 | 5120 | 177.31 | 75.6% | 76.4% | 18.01 |
| 0.5.5 | 8192 | 576 | 7168 | 645.17 | 31.3% | 71.5% | 102.79 |
| 0.5.5 | 4096 | 576 | 7168 | 335.05 | 30.7% | 68.8% | 63.86 |
| 0.5.5 | 2048 | 576 | 7168 | 180.94 | 29.4% | 63.7% | 45.35 |
| 0.5.5 | 4096 | 96 | 5120 | 102.11 | 65.8% | 66.5% | 22.21 |
| 0.5.5 | 8192 | 96 | 5120 | 178.94 | 74.9% | 75.7% | 19.64 |
| 0.5.5 | 1024 | 576 | 7168 | 82.63 | 34.4% | 69.7% | 14.83 |

## Wide M=64 follow-up

The [separate timings](grid-trials.md#wide-m64-diagnostics) ran all 17 wide projections on both R9700s with both compilers. Prepared WMMA alone took longer than the entire 85% fused layer budget on **eight projections in all four runs**. Five of these standalone WMMA tests use a separate launch to initialize split-K counters. The corresponding BF16 layers fold that work into conversion.

Three projections exceeded the budget in all four runs without a separate counter clear. Those are the clearest cases for retuning the WMMA schedule directly.

| N | K | Prepared WMMA over budget | Full BF16 layer over budget |
| ---: | ---: | ---: | ---: |
| 7168 | 5120 | 8.5–11.4% | 16.6–19.9% |
| 6144 | 4096 | 6.5–8.2% | 16.1–18.7% |
| 8192 | 3840 | 2.2–6.1% | 11.6–14.3% |

The largest median gap in microseconds was 13.58 µs at N=8192, K=28672. Its prepared WMMA time ranged from 1.2% under budget to 3.2% over. Conversion alone took 9.38 µs. Both phases matter there.

## Validation

* Two R9700s split 19 projections × 21 token counts at TP=1. Six use checkpoint weights and thirteen use synthetic weights. Each main graph rotates at least 128 MiB of packed weights and scales. There are 13 randomized rounds after three warmups, with three graph replays through M=128 and one above.
* The [captured boundary checks](check_overlap.py) compared every output with separately converted FP8 and prepared WMMA at 52 sizes, with two input draws per size per compiler. All results matched bit for bit. Maximum sampled relative L2 error against FP32 across both catalogs was 0.002040. All catalog cases kept the previous numerical error.
* All 388 builds had zero VGPR and SGPR spills, scratch instructions and private bytes. The mixed kernel used 207 VGPRs per lane on 0.4.1 and 205 on 0.5.5, with 25,104 bytes of LDS on each.
* The backend passed 97 focused vLLM tests and 543 dynamic full-graph calls. The Qwen3-4B smoke test retained its previous negative log likelihood of 1.57762 for this backend and 1.57051 for emulation. The synthetic KV-A numerics are checked separately above.

## Reproduce

Run `python dispatch.py --grid` and `python grid_search.py` in this directory to rebuild the CSV and both tables. For GPU replay, follow the [checkpoint setup](README.md#reproduce), set `weights` to the checkpoint directory and `vllm` to the tuned checkout. Use a separate absolute `run` directory for each compiler. The [control patch](grid-control.patch) recovers the preceding selector. The eager timing used GPU 0 with 0.5.5 and GPU 1 with 0.4.1.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/grid-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in ba-control kva-control interleave-control reciprocal-control chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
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
    HIP_VISIBLE_DEVICES=$i python repeat_grid.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
HIP_VISIBLE_DEVICES=0 python eager_grid.py "$weights" "$run"
```

For the M=64 diagnostics, run `HIP_VISIBLE_DEVICES=0 python kv_cost.py "$weights" "$run/wide0.jsonl" --wide` on both compilers and repeat with GPU 1 and a separate filename. For standalone KV-A timing omit `--wide` and use a separate output path on the device in the timing table. The KV-A component measurements used the previous selector, so apply the control patch in a copy of the backend for that run.

With both runs complete, use `python dispatch.py --grid --data "$run041" "$run055" --backend "$backend"` to regenerate the main archive.
