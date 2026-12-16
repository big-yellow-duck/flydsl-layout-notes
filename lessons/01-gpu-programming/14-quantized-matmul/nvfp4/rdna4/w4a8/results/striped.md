# R9700 · Alternating K stages on 64-row tiles

[Next comparison · Narrow projection fusion](panels.md)

To replay this version from the next backend, apply [panels-control.patch](panels-control.patch) in a copy of its `rdna4` directory first.

[Batch and projection tables](striped-tables.md) · [399 cases per compiler](gfx1201-vllm-striped.csv) · [Paired graph samples and ISA](gfx1201-vllm-striped.json.gz) · [Search data and correctness](gfx1201-vllm-striped-search.json.gz)

The new traversal reduced full-layer latency on 5/5 changed catalog shapes on FlyDSL 0.4.1 and 5/5 on 0.5.5. The geometric mean changes were -1.41% and -1.56%. The largest gains came from removing two Qwen overrides at M=48 and M=96, measured separately because neither token count is in the catalog.

## Two workgroups on one output tile

The selector assigns 33–64 rows, 2048 < N ≤ 5120 and K ≥ 6144 to two global K partitions on the aligned path. This path requires a multiple of 32 columns and K divisible by 256. Both workgroups compute one 64 × 64 tile using four column waves and K128 stages.

For K=6144 there are 48 stages. The old partitions covered 0–23 and 24–47. The new partitions take even and odd stages, respectively. They read adjacent stages at each local step. LDS slots advance using the local step as before. FP8 decode, K16 group scaling, token and tensor scaling, and the FP32 partial output reduction are unchanged. Each pair uses the same scratch size, counter clear and WMMA launch as before.

The kernel derives the stride from the existing tile and split counts. Four global partitions and 128-row tiles retain consecutive stages. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) records the alternative counts, dispatch orders and scale layouts.

## M=64 in the full replay

Times are median microseconds for BF16 input and output, including per-token activation conversion. The change column uses paired latency ratios, so it may differ slightly from dividing the displayed medians.

| FlyDSL | N | K | Previous | New | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 14336 | 74.96 | 73.71 | -1.51% | 75.0% | 74.6% → 75.8% |
| 0.4.1 | 5120 | 6144 | 44.42 | 43.50 | -1.84% | 68.7% | 68.1% → 69.6% |
| 0.4.1 | 5120 | 14336 | 92.37 | 91.44 | -1.15% | 74.8% | 74.9% → 75.7% |
| 0.4.1 | 5120 | 17408 | 109.37 | 109.09 | -0.47% | 75.9% | 76.7% → 76.9% |
| 0.4.1 | 5120 | 32768 | 196.04 | 191.38 | -2.09% | 81.0% | 79.9% → 81.9% |
| 0.5.5 | 4096 | 14336 | 75.24 | 73.93 | -1.85% | 74.8% | 74.3% → 75.6% |
| 0.5.5 | 5120 | 6144 | 45.16 | 43.98 | -2.10% | 68.0% | 67.0% → 68.8% |
| 0.5.5 | 5120 | 14336 | 92.13 | 91.45 | -0.70% | 74.8% | 75.1% → 75.7% |
| 0.5.5 | 5120 | 17408 | 111.56 | 111.21 | -0.80% | 74.5% | 75.1% → 75.4% |
| 0.5.5 | 5120 | 32768 | 195.77 | 191.02 | -2.34% | 81.2% | 80.0% → 82.0% |

### Repeatability on both GPUs

We also rebuilt the three graphs three times per GPU for each changed case. Each run used the catalog seed and 13 randomized rounds. These checks leave the original catalog results intact. The archive records them under `repeat` followed by the compiler suffix and GPU index.

| FlyDSL | N | K | Faster runs | Median change | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 14336 | 6/6 | -1.35% | -1.80% to -1.08% |
| 0.4.1 | 5120 | 6144 | 6/6 | -1.55% | -2.07% to -1.20% |
| 0.4.1 | 5120 | 14336 | 6/6 | -0.84% | -1.25% to -0.52% |
| 0.4.1 | 5120 | 17408 | 6/6 | -0.56% | -0.96% to -0.37% |
| 0.4.1 | 5120 | 32768 | 6/6 | -2.21% | -2.45% to -1.30% |
| 0.5.5 | 4096 | 14336 | 6/6 | -1.39% | -1.86% to -0.97% |
| 0.5.5 | 5120 | 6144 | 6/6 | -1.74% | -1.98% to -1.25% |
| 0.5.5 | 5120 | 14336 | 6/6 | -0.74% | -1.28% to -0.40% |
| 0.5.5 | 5120 | 17408 | 6/6 | -0.74% | -1.18% to -0.45% |
| 0.5.5 | 5120 | 32768 | 6/6 | -1.34% | -1.89% to -0.23% |

## Removing the Qwen down exceptions

For N=5120 and K=17408, M=48 now uses the same 64-row schedule as M=47 and M=49. The old schedule read two 32-row tiles. M=96 now uses the same 128-row schedule as M=95 and M=97, with two consecutive K partitions. Previously M=96 used a dedicated 96-row tile with one partition.

Each row below uses 31 randomized rounds of three graph rotations on the indicated GPU. We compared the old selector, regular tile with consecutive stages, and regular tile with alternating stages. The new column uses the deployed policy for each tile. The archive includes the neighboring token counts.

| FlyDSL | GPU | M | Previous µs | New µs | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 0 | 48 | 113.69 | 102.72 | -9.80% |
| 0.4.1 | 0 | 96 | 177.47 | 164.79 | -7.66% |
| 0.4.1 | 1 | 48 | 115.12 | 102.72 | -10.63% |
| 0.4.1 | 1 | 96 | 185.06 | 171.39 | -7.44% |
| 0.5.5 | 0 | 48 | 115.85 | 103.54 | -10.50% |
| 0.5.5 | 0 | 96 | 179.53 | 162.84 | -9.50% |
| 0.5.5 | 1 | 48 | 121.41 | 105.45 | -13.61% |
| 0.5.5 | 1 | 96 | 185.48 | 170.63 | -9.17% |

## All 399 shapes

The [draft](README.md), [previous selector](narrow.md) and updated selector ran on the same GPU per projection, in shuffled order for 13 rounds after three warmups. Each graph rotates through at least 128 MiB of prepared weights and alternates two seeded BF16 inputs. Each sample averages three replays through M=128 and one above it. The time columns use geometric means of paired median ratios. Roofline percentages are medians across shapes.

| FlyDSL | Time vs draft | Time vs previous | Changed 5 vs previous | Ideal | Fused | ≥85% fused, previous → new | ≥85% ideal, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.1% | -0.05% | -1.4% | 80.0% | 90.4% | 291 → 292 | 176 → 178 |
| 0.5.5 | -19.4% | -0.02% | -1.6% | 79.6% | 90.8% | 296 → 296 | 180 → 179 |

The other 394 cases keep the same effective schedule. Timing variation on them can move the aggregate and the count above 85%. Holding those cases fixed gives estimated catalog latency changes of -0.018% and -0.020%.

| FlyDSL | Shapes | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 35.6% | 1/42 | 43.0% | 1/42 |
| 0.4.1 | M=1–16 | 90.3% | 165/204 | 91.3% | 170/204 |
| 0.4.1 | M=32 | 86.3% | 10/17 | 87.2% | 10/17 |
| 0.4.1 | M=64 | 75.9% | 2/17 | 76.9% | 2/17 |
| 0.4.1 | M=128 | 46.8% | 0/17 | 86.9% | 9/17 |
| 0.4.1 | M ≥ 256 | 36.1% | 0/102 | 95.5% | 100/102 |
| 0.5.5 | N ≤ 1024 | 36.7% | 1/42 | 44.4% | 1/42 |
| 0.5.5 | M=1–16 | 90.2% | 166/204 | 91.2% | 172/204 |
| 0.5.5 | M=32 | 87.0% | 10/17 | 88.0% | 11/17 |
| 0.5.5 | M=64 | 74.8% | 2/17 | 75.7% | 2/17 |
| 0.5.5 | M=128 | 48.0% | 0/17 | 86.6% | 10/17 |
| 0.5.5 | M ≥ 256 | 36.3% | 0/102 | 96.5% | 100/102 |

The first row per compiler covers all narrow outputs. The remaining rows cover the other 17 projections. The [ideal roofline](README.md#roofline-definitions) assumes 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses streaming bandwidth and register-only FP8 WMMA with NVFP4 decode and K16 scaling. For 125 cases, 85% of ideal requires beating 100% of that measured reference. This comparison describes the instruction mix. It is possible to exceed the measured reference. In another 14 cases the 85% ideal time budget is below the 2.18 µs median of the [single-wave launch probe](launch.json).

## Verification

* We audited 69 activation and fused kernels and 106 standalone WMMA binaries per compiler. All had zero VGPR spills, SGPR spills, private segment bytes and scratch operations. The five changed WMMA binaries use 210 VGPRs per lane on 0.4.1 and 220 on 0.5.5. These counts and the 16,896 bytes of LDS per workgroup match the previous kernel.
* The 394 unchanged cases require bitwise equality to the previous selector. Alternating K stages changes FP32 summation order. All 399 cases require finite output and sampled relative L2 error below 0.5% against FP32 products. The maximum sampled error for the updated layer was 0.2040%.
* The [all-column checks](check_columns.py) cover 84 cases per compiler including the changed projections, extra widths, and M=47–49 and M=95–97 on Qwen down. The maximum relative L2 error against FP32 products from the original packed bytes was 0.1678% on each compiler.
* The vLLM checkout passed 78 focused tests and 284 calls with dynamic full-graph compilation. A separate Qwen3-4B prefill smoke test used 16 sequences of 256 tokens. Its mean token negative log likelihood was 1.577625 with FlyDSL and 1.570515 with emulation. That model-level check does not isolate the changed schedules.

## Reading the search archive

Suffix 41 denotes FlyDSL 0.4.1 and 13 denotes 0.5.5. Link each timing row to its ISA record by candidate index `i` inside the sweep. The control has index −1. Pair measurements by GPU, M, N, K and round. Times are microseconds per full layer. All trials used three warmup rounds. The `cols` entries contain all-column relative errors.

| Sweep | Measured rounds | Variants |
| --- | ---: | --- |
| pitches | 13 | Transposed bytes (1), FP32 with natural, transposed and XOR layouts (2–4), transposed FP16 (5), transposed 32-bit slots with FP8 bits (7) |
| window | 21 | Variant 7 across nearby output widths and partial tiles |
| fence | 13 | Compiler scheduling barriers at intervals of two, four or one K16 steps (8–14) and after prefetch (15–17) |
| pair, try | 13, 21 | Two scales per 16-bit (18, 19) or 32-bit slot (20, 21). Odd variants transpose the slots |
| stride | 13 | Consecutive stages (26–30) and alternating stages (31–35). Within each set, group 1, 2, 4, 16 or all column tiles before advancing the split |
| conf | 31 | Alternating stages with groups of one or two column tiles |
| mix | 13 | Other global split counts with existing WMMA (0) and scale cache modifiers 0, 2, 4, 6 (36–39) |
| alternate | 23 | Alternating stages across widths for 64-row and 128-row tiles. At M=48 on Qwen down this also changes tile shape |
| edge | 31 | Regular tile with consecutive (0) and alternating stages (31) on both cards. At M=48 use 31, at M=96 use 0 |

## Replay

Run `python dispatch.py --striped` here to validate the archive and regenerate the tables and CSV on CPU. For fresh GPU measurements set `vllm` to the checkout containing this backend, `weights` to the [checkpoint directory](README.md) and `run` to a fresh absolute directory per compiler. The [control patch](striped-control.patch) restores the preceding version in a separate package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/striped-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/striped.jsonl" --striped
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --striped --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs use `python dispatch.py --striped --data "$run041" "$run055" --backend "$backend"`.
