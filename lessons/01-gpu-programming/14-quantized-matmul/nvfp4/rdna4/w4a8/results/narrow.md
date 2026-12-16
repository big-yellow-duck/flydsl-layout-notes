# R9700 · Short batches on narrow projections and streaming loads

[Next comparison with alternating K stages](striped.md) · [Batch and projection tables](narrow-tables.md) · [All 399 cases](gfx1201-vllm-narrow.csv) · [Paired graph samples and ISA](gfx1201-vllm-narrow.json.gz) · [Search and correctness checks](gfx1201-vllm-narrow-search.json.gz)

The updated selector reduced latency on 84 of 84 affected cases with FlyDSL 0.4.1 and 83 with 0.5.5. On DeepSeek KV-A at M=4–8 the geometric mean reductions were 14.6% and 14.1%. The largest remaining gaps are narrow outputs and medium batches. Percentages below refer to full layers with BF16 input and output, including per-token FP8 conversion.

## All 399 shapes

Each case ran three HIP graphs on the same R9700, with the [draft](README.md), [previous selector](prefill.md) and current implementation. We alternated two seeded input buffers, rotated at least 128 MiB of prepared weights and randomized graph order within each round. We discarded three warmup rounds and measured 13 rounds. Time changes use geometric means of paired median ratios. Roofline percentages are medians across shapes.

| FlyDSL | Time vs draft | Time vs previous | Changed 84 vs previous | Ideal | Fused | ≥85% fused, previous → new | ≥85% ideal, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.1% | -0.60% | -2.8% | 78.8% | 90.4% | 287 → 290 | 172 → 174 |
| 0.5.5 | -19.4% | -0.58% | -2.9% | 79.1% | 90.6% | 291 → 292 | 175 → 179 |

The [ideal reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses streaming bandwidth and a register-only loop with NVFP4 decode and group scaling. These references give different estimates of headroom, especially at high M.

## Changes attributable to the new schedules

The other 315 cases keep their schedules. Timing variation on those cases can move them across 85%. Holding them fixed gives an estimated full-catalog latency change of -0.60% on 0.4.1 and -0.61% on 0.5.5.

| FlyDSL | Change | Faster | Time | ≥85% fused | ≥85% ideal |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | DeepSeek KV-A | 5/5 | -14.61% | 0 → 0 | 0 → 0 |
| 0.4.1 | Qwen linear BA | 3/3 | -9.02% | 0 → 0 | 0 → 0 |
| 0.4.1 | Streaming loads | 76/76 | -1.75% | 67 → 69 | 64 → 66 |
| 0.4.1 | All changes | 84/84 | -2.84% | 67 → 69 | 64 → 66 |
| 0.5.5 | DeepSeek KV-A | 5/5 | -14.07% | 0 → 0 | 0 → 0 |
| 0.5.5 | Qwen linear BA | 3/3 | -9.53% | 0 → 0 | 0 → 0 |
| 0.5.5 | Streaming loads | 75/76 | -1.81% | 68 → 69 | 65 → 69 |
| 0.5.5 | All changes | 83/84 | -2.87% | 68 → 69 | 65 → 69 |

The only slower measurement was M=3, N=6144, K=4096 on 0.5.5, up 0.01%. Seven of its 13 paired rounds were slower. The middle half of the changes ranged from −0.09% to +0.22%. For context, the median absolute time change on unchanged schedules was 0.12% on each compiler.

At N=5120 and K=6144, M=8 moved above 85% of the measured fused reference on both compilers. M=7 also crossed on 0.4.1. Neither narrow projection crossed the threshold in its changed batches.

The 96-column rows below are Qwen linear BA at K=5120. The 576-column rows are DeepSeek KV-A at K=7168. Times are median microseconds. The change column uses paired samples.

| FlyDSL | N | M | Previous | New | Time | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 576 | 4 | 8.073 | 7.547 | -6.48% | 46.6% → 49.9% |
| 0.4.1 | 576 | 5 | 9.037 | 7.668 | -15.25% | 41.9% → 49.4% |
| 0.4.1 | 576 | 6 | 9.344 | 7.707 | -17.55% | 40.8% → 49.5% |
| 0.4.1 | 576 | 7 | 9.361 | 7.773 | -17.00% | 41.0% → 49.4% |
| 0.4.1 | 576 | 8 | 9.353 | 7.833 | -16.28% | 41.3% → 49.3% |
| 0.4.1 | 96 | 12 | 4.769 | 4.689 | -1.89% | 13.3% → 13.5% |
| 0.4.1 | 96 | 13 | 4.811 | 4.696 | -2.36% | 13.5% → 13.9% |
| 0.4.1 | 96 | 16 | 5.965 | 4.694 | -21.39% | 11.7% → 14.9% |
| 0.5.5 | 576 | 4 | 7.967 | 7.468 | -6.28% | 47.3% → 50.4% |
| 0.5.5 | 576 | 5 | 8.658 | 7.544 | -12.81% | 43.8% → 50.2% |
| 0.5.5 | 576 | 6 | 9.206 | 7.598 | -17.44% | 41.4% → 50.2% |
| 0.5.5 | 576 | 7 | 9.220 | 7.667 | -16.86% | 41.6% → 50.1% |
| 0.5.5 | 576 | 8 | 9.230 | 7.714 | -16.46% | 41.9% → 50.1% |
| 0.5.5 | 96 | 12 | 4.765 | 4.660 | -2.23% | 13.3% → 13.6% |
| 0.5.5 | 96 | 13 | 4.813 | 4.658 | -3.09% | 13.5% → 14.0% |
| 0.5.5 | 96 | 16 | 5.964 | 4.667 | -21.85% | 11.7% → 15.0% |

## Distance to the target

The first row contains all 42 narrow cases. Other rows cover the 17 wider projections per batch. The time gap is the median latency reduction in microseconds needed to reach 85% of the measured fused reference among cases that still miss it. The CSV also gives the gap against the ideal roofline.

| Shapes | ≥85%, 0.4.1 | Fused | µs to save | ≥85%, 0.5.5 | Fused | µs to save |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N ≤ 1024 | 0/42 | 42.9% | 3.94 | 1/42 | 44.2% | 3.91 |
| M=1–16 | 169/204 | 91.2% | 1.45 | 169/204 | 91.1% | 1.44 |
| M=32 | 10/17 | 87.1% | 2.69 | 10/17 | 88.1% | 2.54 |
| M=64 | 2/17 | 76.1% | 9.40 | 2/17 | 74.6% | 9.44 |
| M=128 | 10/17 | 85.5% | 4.83 | 10/17 | 86.4% | 3.38 |
| M ≥ 256 | 99/102 | 94.4% | 4.43 | 100/102 | 96.3% | 3.64 |

At M=64 only 2 of 17 wider projections reached the fused target on each compiler. On 0.5.5, the N=5120, K=2048 case took 18.50 µs and would need to save another 5.8 µs. The N=2048, K=8192 case took 26.65 µs and needs to save 6.7 µs. These projections are candidates for further kernel tuning.

A single-wave [launch probe](launch.json) measured 2.18 µs with a comparable graph length. At M=1, N=96, K=5120, the ideal 85% budget is just 0.53 µs. This limits what changing the selector alone can achieve. The [input reuse probe](retile.md#how-much-could-activation-reuse-save) separately quantifies how far M=64 remains from the target even when another projection has already converted its input.

## What the selector does

**DeepSeek KV-A and similar widths.** The previous selector used dot products through five tokens and a separate converter followed by WMMA for six through eight. The new selector keeps dot through three tokens. At M=4–8 each of 36 workgroups converts up to eight rows and computes 16 output columns. All 16 waves split K. In each wave, four lanes per row handle 112 BF16 values each, so the workgroup covers 16 × 4 × 112 = 7168 values per row. Each wave consumes 28 K16 groups and seven packed scale words per column. The reduction across waves stays inside LDS.

The eight-row path requires a multiple of 16 output columns. At N ≥ 1024 it handles M=3–8. For 256 ≤ N < 1024 it starts at M=4 and needs at least 1280 output elements. For instance, 256 columns need five tokens. The table gives BF16 values per lane within these ranges.

| K | N=256–1008 | N ≥ 1024 |
| ---: | ---: | ---: |
| 3072 | 96 | 96 |
| 3840 | 80 | 80 |
| 4096 | 128 | 128 |
| 5120 | 80 | 160 |
| 6144 | 128 | 96, or 128 at N ≥ 4096 and M ≤ 5 |
| 7168 | 112 | 112 |
| 8192 | Existing dot or separate conversion | 128 |

**Qwen BA.** At N=96 and K=5120, a single eight-row tile supplies only six workgroups. Two row tiles supply twelve workgroups in the same HIP launch. Each uses 16 waves, four lanes per row and 80 BF16 values per lane. The second tile limits its reads and writes to the remaining rows. The selector uses this schedule at M=11–16. At M=9–10 the extra work cost 10–12% in the paired screen, so dot remains selected.

**Streaming loads.** The fused WMMA path uses 32-bit buffer reads with cache modifier 6 for both packed weights and packed scales at N ≥ 4096 and K from 3072 through 6144. Each workgroup covers all M rows for its columns. The weight and scale buffers use physical N rounded up to 64 columns. This change leaves the K16 reduction order and FP32 accumulation intact. The separate WMMA kernel, repack and public configuration fields stay unchanged.

## Evidence behind the cutoffs

The screens below guided the selection. The counts include multiple comparisons of the same shape and exclude alternatives outside the chosen rule. The independent full catalog replay above is the measure of model coverage. Some screening graphs used a shorter weight rotation to evaluate more schedules.

| Screen | FlyDSL | Faster | Median change | Worst change |
| --- | --- | ---: | ---: | ---: |
| Eight-row conversion | 0.4.1 | 174/174 | −16.03% | −1.31% |
| Eight-row conversion | 0.5.5 | 174/174 | −15.67% | −1.50% |
| K=7168 at additional widths | 0.4.1 | 155/155 | −21.36% | −1.04% |
| K=7168 at additional widths | 0.5.5 | 155/155 | −20.99% | −1.16% |
| Additional narrow widths | 0.5.5 | 294/294 | −24.06% | −1.44% |
| Stream weights only | 0.4.1 | 40/76 | −0.04% | +0.60% |
| Stream weights only | 0.5.5 | 47/76 | −0.11% | +0.82% |
| Stream weights and scales | 0.4.1 | 75/76 | −1.53% | +0.15% |
| Stream weights and scales | 0.5.5 | 76/76 | −1.58% | −0.11% |

The 0.4.1 streaming exception occurred at M=12, N=6144, K=4096. At N=2048, K=8192 the measured effect was mixed on both compilers. Narrowing the eight-row cutoff for K=8192 also regressed at N=640. The rule leaves those paths alone.

At N=96 the shorter graph suggested a large win from two row blocks. Repeating the measurements with the full rotation of 486 weights showed considerable variation between cards. At M=11–16, all 24 comparisons improved. The median reductions were 2.85% and 8.49% across the two GPUs on 0.4.1, and 2.94% and 8.54% on 0.5.5. These are the six consecutive token counts per GPU, including M=11, 14 and 15 outside the catalog. At N=576, K=7168 the same two-block idea increased time by at least 10% at each tested M above eight.

## Reading the search archive

The [search archive](gfx1201-vllm-narrow-search.json.gz) uses 41 for FlyDSL 0.4.1 and 13 for 0.5.5. In the sweeps, match candidate index `i` in `rows` to the build in `isa`. Index −1 is the preceding selector. Samples are microseconds per layer. Pair only within a sweep at the same M, N and K. Two of the 74 preliminary WMMA candidates failed the spill checks and were excluded before timing.

* `narrow`, `edge` and `more` compare conversion widths with 13, 17 and 15 measured rounds. In the first screen the rotation uses up to 58 weights at N=576 and 24 elsewhere. The second uses up to 64 at N=576 and 32 elsewhere. The third uses up to 32. The final three digits of `fan` give the input width.
* `early` tests direct weight reads before or after activation reduction. `dot` moves the weight reads of fused dot. `multi` tests two eight-row tiles in a single grid. `ba` repeats the BA measurements with all weights and 17 rounds on each GPU, identified by the suffix −0 or −1. Key `two` is the two-tile candidate.
* `cache` tests the streaming modifier on activations, weights and scales. The thousands digit of `fan` is a bit mask with values 1, 2 and 4 respectively. `mode` confirms 2 and 6 on both compilers with the full rotation and 23 rounds. The latter requires bitwise agreement.
* `fused`, `cols` and `extra` store all-column relative errors for the fused catalog, narrow boundary and additional shape tests.

## Verification

The ISA audit rebuilt all 69 converter and fused variants and all 106 standalone WMMA variants per compiler. None used VGPR or SGPR spills, scratch instructions or private segment bytes. The new DeepSeek path uses 150 VGPRs per lane on 0.4.1 and 149 on 0.5.5. Both compilers use 104 on Qwen BA. Both new narrow kernels reserve 16960 bytes of LDS per workgroup.

Per compiler, [all-column checks](check_columns.py) covered 140 fused catalog cases, 841 narrow boundary cases and 520 additional shapes. These sets overlap. Against FP32 products from the original packed weights and the same quantized inputs, the maximum relative L2 error was 0.00182. The [identity check](check_identity.py) produced exact values at every K position with distinct adjacent scale bytes. The catalog replay checks all 399 cases against the same 0.005 sampled error limit, and requires identical BF16 outputs to the preceding selector for the 391 cases with unchanged activation dispatch.

The local vLLM checkout passed 75 focused tests and 258 calls through dynamic full-graph compilation. A Qwen3-4B smoke test at 16 sequences of 256 tokens gave mean token negative log likelihood of 1.577625 for the RDNA 4 backend and 1.570515 for emulation. The model check uses a larger batch than the new paths.

### Repeated graphs

We retested N=6144 and K=4096 at the two token counts where the screen or catalog gave a small slowdown, and N=96 and K=5120 at all three affected catalog batches. The latter showed card-to-card variation in the screen. Each repeat rebuilt all three graphs, using the same seed, rotation and 13 randomized rounds as the main measurement. Each compiler has three repeats on each GPU, stored in the search archive under `repeat` with compiler and GPU suffixes. The table reports paired latency changes across the six repeats. The full comparison retains the original catalog run.

| FlyDSL | N | M | Faster | Median change | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 6144 | 3 | 6/6 | -0.21% | -0.61% to -0.07% |
| 0.4.1 | 6144 | 12 | 6/6 | -1.40% | -2.24% to -0.13% |
| 0.4.1 | 96 | 12 | 6/6 | -2.75% | -15.35% to -2.49% |
| 0.4.1 | 96 | 13 | 6/6 | -11.83% | -20.93% to -3.03% |
| 0.4.1 | 96 | 16 | 6/6 | -21.77% | -21.91% to -16.71% |
| 0.5.5 | 6144 | 3 | 5/6 | -0.10% | -0.24% to +0.02% |
| 0.5.5 | 6144 | 12 | 6/6 | -1.00% | -2.90% to -0.20% |
| 0.5.5 | 96 | 12 | 6/6 | -1.88% | -11.18% to -1.44% |
| 0.5.5 | 96 | 13 | 6/6 | -6.91% | -20.94% to -2.23% |
| 0.5.5 | 96 | 16 | 6/6 | -21.45% | -21.83% to -21.34% |

## Reproduce

Run `python dispatch.py --narrow` here to check the two archives used for the control and regenerate the CSV and batch tables on CPU. The preceding [prefill run](prefill.md) only reran BA. Its schedules replace the corresponding BA schedules from [geometry](geometry.md) for classification. All latency ratios come from the new paired graphs.

To reconstruct this version from the following pass, apply [striped-control.patch](striped-control.patch) inside a copy of the backend’s `rdna4` directory. For GPU replay use one absolute `run` directory per compiler. Set `vllm` to the checkout with this selector and `weights` to the [checkpoint directory](README.md). The [control patch](narrow-control.patch) creates the preceding implementation in a separate package. The `--scales` comparison mode measures three graphs and requires bitwise equality whenever the activation dispatch is unchanged, including the new streaming loads.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/narrow-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/narrow.jsonl" --narrow
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/fused.jsonl"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/extra.jsonl" --extra
HIP_VISIBLE_DEVICES=0 python check_identity.py --tiles --narrow
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --scales --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs use `python dispatch.py --narrow --data "$run041" "$run055" --backend "$backend"`.
