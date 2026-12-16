# R9700 · Paired token scales on striped split-K tiles

[Next comparison · Pipelined KV-A prefill](chunks.md)

To replay this version from the next checkout, apply [chunks-control.patch](chunks-control.patch) in a copy of the `rdna4` directory.

[Batch and projection tables](vectors-tables.md) · [Per-shape CSV](gfx1201-vllm-vectors.csv) · [Graph samples and ISA metadata](gfx1201-vllm-vectors.json.gz) · [Tuning runs](gfx1201-vllm-vectors-search.json.gz)

The [previous selector](overlap.md) already assigns two workgroups to alternating K stages on six projections at M=64. Loading two FP32 token scales at a time before the final WMMA stage changed the geometric mean latency of those six BF16 layer calls by **+0.05% on FlyDSL 0.4.1 and -0.28% on 0.5.5**. None of the six reached 85% of the measured fused reference. The [balanced comparison](#how-much-does-capture-order-matter) reduced the effect of capture order. The updated kernel won 60 of 72 trials on 0.4.1 and 69 of 72 on 0.5.5, saving 0.29% and 0.73% in geometric mean time respectively. The largest repeatable savings came at K=2048 and 6144. The median of the 17 wide M=64 projections is still 78.6% and 79.2% of the measured fused reference, respectively.

## What each lane does

A lane owns eight consecutive rows per WMMA output fragment. With a 64×64 tile and four waves along N, it has 32 FP32 accumulators. Previously the last split to arrive loaded a token scale for each slot while writing the output.

The existing [striped traversal](striped.md) now requests 16 pairs of scales per lane and the tensor multiplier just before the final WMMA stage. This makes the reads independent of the split-K counter. Both partitions issue the reads. Only the last arrival uses the results. The same bounded buffer handles a final unpaired token when M is odd.

The scale arithmetic stays in the same order. Each K16 group uses its own weight scale during accumulation. After the two partial sums have been combined, the kernel multiplies by the tensor multiplier and then the token scale. There is no new tuning parameter, launch or allocation. Four-way splits, local K reductions and taller tiles keep their previous scalar reads.

## Catalog comparison

The **change** column is the median of 13 paired latency ratios. Dividing the displayed median times can give a slightly different value.

| FlyDSL | M | N | K | Previous µs | New µs | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 64 | 4096 | 14336 | 71.29 | 71.35 | -0.24% | 77.5% | 78.4% → 78.3% |
| 0.4.1 | 64 | 5120 | 14336 | 87.46 | 88.13 | +0.68% | 77.6% | 79.2% → 78.6% |
| 0.4.1 | 64 | 5120 | 2048 | 17.84 | 17.57 | -0.70% | 60.6% | 60.3% → 61.3% |
| 0.4.1 | 64 | 5120 | 32768 | 189.29 | 190.20 | +0.10% | 81.5% | 82.8% → 82.4% |
| 0.4.1 | 64 | 5120 | 17408 | 106.11 | 105.93 | -0.17% | 78.2% | 79.0% → 79.1% |
| 0.4.1 | 64 | 5120 | 6144 | 40.99 | 41.04 | +0.63% | 72.9% | 73.8% → 73.7% |
| 0.5.5 | 64 | 4096 | 14336 | 69.96 | 69.62 | -0.60% | 79.4% | 79.9% → 80.3% |
| 0.5.5 | 64 | 5120 | 14336 | 87.30 | 87.41 | +0.46% | 78.3% | 79.3% → 79.2% |
| 0.5.5 | 64 | 5120 | 2048 | 17.64 | 17.27 | -1.94% | 61.7% | 61.0% → 62.3% |
| 0.5.5 | 64 | 5120 | 32768 | 188.04 | 189.46 | +0.59% | 81.8% | 83.3% → 82.7% |
| 0.5.5 | 64 | 5120 | 17408 | 107.64 | 106.65 | -0.41% | 77.7% | 77.9% → 78.6% |
| 0.5.5 | 64 | 5120 | 6144 | 41.29 | 40.93 | +0.20% | 73.1% | 73.3% → 73.9% |

## Repeatability

A separate check used 19 measured rounds and three warmups, rotating at least 128 MiB of weights and scales. Each projection ran at M=33, 48 and 64 on both R9700s. The second GPU reversed graph capture order. Each row summarizes six paired comparisons.

| FlyDSL | N | K | Faster | Median change | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 14336 | 4/6 | -0.22% | -0.57% to +0.47% |
| 0.4.1 | 5120 | 2048 | 6/6 | -0.49% | -0.87% to -0.10% |
| 0.4.1 | 5120 | 6144 | 6/6 | -0.28% | -0.46% to -0.13% |
| 0.4.1 | 5120 | 14336 | 5/6 | -0.13% | -0.64% to +0.01% |
| 0.4.1 | 5120 | 17408 | 4/6 | -0.14% | -0.31% to +0.07% |
| 0.4.1 | 5120 | 32768 | 4/6 | -0.07% | -0.39% to +0.12% |
| 0.5.5 | 4096 | 14336 | 6/6 | -0.42% | -0.68% to -0.27% |
| 0.5.5 | 5120 | 2048 | 6/6 | -1.92% | -2.38% to -1.50% |
| 0.5.5 | 5120 | 6144 | 6/6 | -1.09% | -1.14% to -0.73% |
| 0.5.5 | 5120 | 14336 | 6/6 | -0.39% | -0.94% to -0.22% |
| 0.5.5 | 5120 | 17408 | 6/6 | -0.59% | -1.00% to -0.25% |
| 0.5.5 | 5120 | 32768 | 5/6 | -0.27% | -0.50% to +0.31% |

The two-way schedule won 29/36 comparisons on 0.4.1 and 35/36 on 0.5.5. The two shorter reductions won all 24 comparisons. For the four-way split at N=2048 and K=8192 the median changed by +0.33% and −0.45%, respectively. We left that schedule alone. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) records other read widths, publication order and store alternatives.

### Checking the deployed kernel

We [repeated the full three-graph comparison](repeat_vectors.py) at M=64 six times on each card, changing the activation seed each time. We captured the draft first and alternated the order of the two tuned graphs. The two columns in the middle give the median paired change for each capture order. A negative value means the new kernel took less time.

| FlyDSL | N | K | Faster runs | Previous captured first | New captured first | All runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 14336 | 8/12 | -0.18% | -0.19% | -0.18% |
| 0.4.1 | 5120 | 2048 | 12/12 | -0.87% | -0.92% | -0.87% |
| 0.4.1 | 5120 | 6144 | 11/12 | -0.46% | -0.81% | -0.60% |
| 0.4.1 | 5120 | 14336 | 8/12 | -0.01% | -0.47% | -0.12% |
| 0.4.1 | 5120 | 17408 | 6/12 | +0.43% | -0.48% | +0.17% |
| 0.4.1 | 5120 | 32768 | 6/12 | +0.23% | -0.29% | -0.03% |
| 0.5.5 | 4096 | 14336 | 7/12 | -0.03% | -0.56% | -0.28% |
| 0.5.5 | 5120 | 2048 | 12/12 | -2.00% | -2.66% | -2.46% |
| 0.5.5 | 5120 | 6144 | 12/12 | -1.12% | -1.20% | -1.12% |
| 0.5.5 | 5120 | 14336 | 9/12 | -0.11% | -0.90% | -0.77% |
| 0.5.5 | 5120 | 17408 | 10/12 | -0.26% | -0.49% | -0.45% |
| 0.5.5 | 5120 | 32768 | 9/12 | -0.35% | -0.63% | -0.37% |

Across the six projections the repeat results were 0.4.1 (51/72 faster, -0.31% geometric mean time change) and 0.5.5 (59/72 faster, -0.84% geometric mean time change). The catalog table above retains its original samples.

### How much does capture order matter?

At K=32768 the first repeats varied by capture order. To measure that variation we captured two copies of each kernel through the same layer wrapper on GPU 1. We ran K=32768 first, then the other five projections as a cross-check. Each of 12 trials per projection alternated between the previous, new, new, previous order and its reverse. Each round replayed the four graphs in randomized order. All four outputs matched.

We divided the sum of the two new times by the sum of the two previous times in each round and took the median across 25 rounds after three warmups. The last column gives the median absolute difference between separate captures of the same kernel, as a percentage. It indicates the scale of timing variation.

| FlyDSL | N | K | Faster trials | Median change | Range | Same kernel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 14336 | 10/12 | -0.12% | -0.70% to +0.26% | 0.18% |
| 0.4.1 | 5120 | 2048 | 12/12 | -0.69% | -0.82% to -0.61% | 0.08% |
| 0.4.1 | 5120 | 6144 | 12/12 | -0.41% | -0.67% to -0.29% | 0.14% |
| 0.4.1 | 5120 | 14336 | 8/12 | -0.07% | -0.30% to +0.36% | 0.09% |
| 0.4.1 | 5120 | 17408 | 12/12 | -0.27% | -0.64% to -0.15% | 0.20% |
| 0.4.1 | 5120 | 32768 | 6/12 | -0.00% | -0.20% to +0.24% | 0.23% |
| 0.5.5 | 4096 | 14336 | 12/12 | -0.34% | -0.64% to -0.01% | 0.11% |
| 0.5.5 | 5120 | 2048 | 12/12 | -2.27% | -2.40% to -2.05% | 0.05% |
| 0.5.5 | 5120 | 6144 | 12/12 | -0.84% | -0.95% to -0.74% | 0.14% |
| 0.5.5 | 5120 | 14336 | 12/12 | -0.46% | -0.62% to -0.14% | 0.11% |
| 0.5.5 | 5120 | 17408 | 12/12 | -0.32% | -0.58% to -0.09% | 0.14% |
| 0.5.5 | 5120 | 32768 | 9/12 | -0.17% | -0.51% to +0.10% | 0.13% |

For K=32768 the median change was close to the variation between copies. We count that result as effectively flat. The implementation keeps a single rule for all striped tiles. The search archive includes the two scripts under `balance_source` and `extra_source`. Both use `X` for the checkpoint directory and take the output JSONL path as their first argument.

## Full BF16 layer results

For every [catalog case](README.md) we replayed the draft, previous and updated selectors in randomized order on the same GPU. Timings include dynamic BF16 to FP8 conversion and BF16 output. The two R9700s divide the catalog by projection. All 21 batch sizes for a given projection use the same card. Each graph rotates at least 128 MiB of prepared weights and scales and alternates two activation buffers. After three warmups, each of the 13 samples covers three rotations through M=128 and one rotation above it.

| FlyDSL | Time vs draft | Time vs previous | Holding unchanged cases fixed | Six changed cases | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.6% | +0.01% | +0.001% | +0.05% | 79.3% | 90.4% | 180 | 292 |
| 0.5.5 | -19.9% | -0.01% | -0.004% | -0.28% | 80.2% | 90.7% | 178 | 297 |

Holding the other 393 ratios at one estimates how much of the catalog-wide timing shift comes from this change. Unchanged paths also fluctuate between captures. Every case has equal weight in the geometric mean.

| FlyDSL | Selector | Reference | Below 70% | 70 to <85% | 85 to <95% | ≥95% |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | Draft | ideal | 204 | 90 | 105 | 0 |
| 0.4.1 | Tuned | ideal | 163 | 56 | 150 | 30 |
| 0.4.1 | Draft | fused | 96 | 124 | 179 | 0 |
| 0.4.1 | Tuned | fused | 45 | 62 | 202 | 90 |
| 0.5.5 | Draft | ideal | 203 | 96 | 100 | 0 |
| 0.5.5 | Tuned | ideal | 162 | 59 | 144 | 34 |
| 0.5.5 | Draft | fused | 92 | 109 | 192 | 6 |
| 0.5.5 | Tuned | fused | 45 | 57 | 191 | 106 |

The [ideal roofline](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses each GPU's streaming bandwidth and a register loop with FP4 decode and group scaling. At 125 shapes, achieving 85% of ideal would require exceeding that measured reference. In 14 cases, 85% of ideal allows less time than the [2.18 µs launch probe](launch.json).

| FlyDSL | Cases | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 36.2% | 0/42 | 49.6% | 0/42 |
| 0.4.1 | M=1–16 | 90.3% | 168/204 | 91.3% | 171/204 |
| 0.4.1 | M=32 | 86.3% | 10/17 | 87.2% | 10/17 |
| 0.4.1 | M=64 | 77.6% | 2/17 | 78.6% | 2/17 |
| 0.4.1 | M=128 | 46.9% | 0/17 | 85.7% | 10/17 |
| 0.4.1 | M ≥ 256 | 35.7% | 0/102 | 94.1% | 99/102 |
| 0.5.5 | N ≤ 1024 | 37.2% | 0/42 | 50.0% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 167/204 | 91.1% | 172/204 |
| 0.5.5 | M=32 | 86.7% | 10/17 | 87.7% | 11/17 |
| 0.5.5 | M=64 | 78.3% | 1/17 | 79.2% | 2/17 |
| 0.5.5 | M=128 | 48.5% | 0/17 | 87.1% | 11/17 |
| 0.5.5 | M ≥ 256 | 36.2% | 0/102 | 96.2% | 100/102 |

The first row per version covers the two narrow projections. The remaining groups cover the 17 wider projections. On 0.5.5 the narrow projections account for 41 of the 102 results below 85% fused. At M=64 only two of the 17 wide projections reach 85% fused on either compiler.

## Remaining gap on FlyDSL 0.5.5

These six projections need the largest absolute time reduction per call to reach 85% of the measured fused reference.

| M | N | K | Current µs | Fused | Still to save, µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 576 | 7168 | 680.74 | 67.7% | 138.36 |
| 4096 | 576 | 7168 | 350.86 | 65.7% | 79.67 |
| 2048 | 576 | 7168 | 193.18 | 59.7% | 57.59 |
| 4096 | 96 | 5120 | 102.86 | 66.0% | 22.95 |
| 8192 | 96 | 5120 | 181.56 | 74.6% | 22.26 |
| 1024 | 576 | 7168 | 86.95 | 66.3% | 19.15 |

At M=64 the five lowest percentages among the wider projections are shown below.

| N | K | Current µs | Fused | Still to save for 85% fused, µs |
| ---: | ---: | ---: | ---: | ---: |
| 5120 | 2048 | 17.27 | 62.3% | 4.61 |
| 2048 | 8192 | 24.52 | 69.3% | 4.53 |
| 7168 | 5120 | 50.66 | 69.3% | 9.33 |
| 8192 | 3840 | 42.87 | 70.9% | 7.09 |
| 6144 | 4096 | 33.84 | 72.2% | 5.11 |

## Correctness and resource checks

* All 399 outputs on each compiler matched the previous selector. The maximum sampled relative L2 error of the tuned output was 0.002040 against FP32 using the same quantized activations.
* The [token check](check_vectors.py) compared all output bits for M=33 through 64 on the six projections. The inputs used zero and distinct nonzero scales with a nonzero last row. Each case ran with a base pointer and a one-float offset. All 384 checks per compiler matched the scalar kernel.
* The [ISA audit](audit.py) covered 106 WMMA kernels, 86 converters or fused kernels and [one mixed KV-A kernel](check_overlap.py) per version. All 386 binaries had zero VGPR spills, SGPR spills, scratch operations and private segment bytes. On the six affected projections the VGPR count per lane fell from 220 to 209 on 0.5.5 and stayed at 210 on 0.4.1. Resource counts for the other kernels stayed the same.
* The vLLM run passed 88 targeted tests and 418 dynamic full-graph calls. Qwen3-4B used 252 layers and 16 sequences of 256 tokens. Mean negative log likelihood was 1.577625 with FlyDSL and 1.570515 with emulation, unchanged from the previous run.

## Replay

Use `python dispatch.py --vectors` to regenerate the tables and CSV from the archive on CPU. For a GPU run, set `vllm` to the tuned checkout, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory per compiler. The [control patch](vectors-control.patch) restores the previous kernels in a separate package. The control retains the KV-A overlap schedule.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/vectors-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run"
HIP_VISIBLE_DEVICES=1 python check_vectors.py "$weights" "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --retile --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_vectors.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Once both runs finish, run `python dispatch.py --vectors --data "$run041" "$run055" --backend "$backend"`.
