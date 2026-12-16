# R9700 · Four column waves and full-panel fusion

[Short batches and streaming loads](narrow.md) · [Narrow prefill and shared inputs](prefill.md) · [Batch and projection tables](geometry-tables.md) · [Per-shape CSV](gfx1201-vllm-geometry.csv) · [Graph samples and ISA](gfx1201-vllm-geometry.json.gz) · [Search and verification](gfx1201-vllm-geometry-search.json.gz)

Two selector rules changed 12 of 399 cases in the full BF16 layer. Qwen3.8-27B linear QKVZ at M=64 used 1.8% and 0.7% less time on FlyDSL 0.4.1 and 0.5.5. The short Qwen3 30B-A3B QKV batches saved 2.5% and 2.8% across M=3–16. The [previous selector](tiles.md) is the control for these comparisons.

## Full layer

We ran the [draft](README.md), previous and current selectors in three HIP graphs on the same R9700 per projection. We rotated through identical prepared weights covering at least 128 MiB and used seeded BF16 activations. The order of the graphs was randomized in each of 13 measured rounds. Time changes are geometric means of the median paired latency ratios. Percentages of the two rooflines are medians over shapes.

| FlyDSL | Time vs draft | Time vs previous | Changed 12 vs previous | Ideal | Fused | ≥85% fused, previous → new | ≥85% ideal, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -19.6% | -0.05% | -2.4% | 78.9% | 90.2% | 287 → 287 | 171 → 172 |
| 0.5.5 | -18.9% | -0.09% | -2.7% | 79.0% | 90.5% | 290 → 291 | 176 → 174 |

All 12 changed cases improved on both compilers. None reached 85% of either reference. Holding the 387 unchanged cases fixed gives a catalog time change of -0.07% and -0.08%. Threshold crossings on unchanged schedules are sensitive to measurement noise.

| N | K | Time, 0.4.1 | Fused, previous → new | Ideal | Time, 0.5.5 | Fused, previous → new | Ideal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16384 | 5120 | -1.8% | 75.9% → 78.0% | 77.1% | -0.7% | 75.7% → 76.8% | 75.9% |
| 16384 | 3072 | -2.6% | 76.2% → 78.8% | 77.9% | -3.5% | 77.3% → 79.9% | 79.0% |
| 5120 | 2048 | -2.5% | 72.4% → 74.1% | 73.3% | -2.8% | 72.2% → 74.0% | 73.2% |

The first two rows are Qwen linear QKVZ and Phi-3.5 Mini gate/up at M=64. The last row combines ten Qwen QKV batches.

### Changed shapes on 0.5.5

Times are median microseconds. Changes use paired samples, so they can differ slightly from the ratio of displayed medians.

| M | N | K | Previous | New | Time | Fused, previous → new | Ideal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 5120 | 2048 | 13.58 | 12.73 | -5.9% | 69.1% → 73.7% | 72.9% |
| 4 | 5120 | 2048 | 13.01 | 12.67 | -2.8% | 72.3% → 74.3% | 73.5% |
| 5 | 5120 | 2048 | 13.14 | 12.74 | -3.2% | 71.8% → 74.0% | 73.2% |
| 6 | 5120 | 2048 | 13.09 | 12.71 | -3.0% | 72.2% → 74.3% | 73.6% |
| 7 | 5120 | 2048 | 13.06 | 12.70 | -2.7% | 72.6% → 74.6% | 73.8% |
| 8 | 5120 | 2048 | 13.08 | 12.74 | -2.6% | 72.6% → 74.5% | 73.8% |
| 9 | 5120 | 2048 | 13.03 | 12.89 | -1.1% | 73.1% → 73.9% | 73.1% |
| 12 | 5120 | 2048 | 13.18 | 12.95 | -1.7% | 72.8% → 74.0% | 73.2% |
| 13 | 5120 | 2048 | 13.32 | 13.07 | -1.9% | 72.1% → 73.5% | 72.7% |
| 16 | 5120 | 2048 | 13.62 | 13.18 | -3.0% | 71.1% → 73.4% | 72.6% |
| 64 | 16384 | 3072 | 62.91 | 60.89 | -3.5% | 77.3% → 79.9% | 79.0% |
| 64 | 16384 | 5120 | 104.32 | 102.82 | -0.7% | 75.7% → 76.8% | 75.9% |

## Remaining gap

The [ideal roofline](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The fused reference uses measured bandwidth and a register loop that includes NVFP4 decode and group scaling. At least 95% of the fused reference was reached in 78 and 93 cases. Among the cases below 85%, 18 and 16 were within one microsecond of the target.

The first row below contains both narrow projections at every M. All other rows cover N ≥ 2048. Medians use the whole row for fused performance and only the misses for time to save. The CSV gives both `us_to_85_fused` and `us_to_85_ideal` for every case. Each equals measured latency minus the reference time divided by 0.85, with a minimum of zero.

| Shapes | ≥85%, 0.4.1 | Fused | µs to save | ≥85%, 0.5.5 | Fused | µs to save |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N ≤ 1024 | 0/42 | 41.6% | 4.53 | 1/42 | 42.6% | 4.48 |
| M=1–16 | 167/204 | 90.6% | 1.43 | 167/204 | 90.6% | 1.49 |
| M=32 | 10/17 | 87.2% | 2.68 | 11/17 | 87.7% | 2.57 |
| M=64 | 2/17 | 76.1% | 8.28 | 2/17 | 74.8% | 9.61 |
| M=128 | 9/17 | 85.1% | 4.74 | 10/17 | 86.3% | 3.57 |
| M ≥ 256 | 99/102 | 94.4% | 3.94 | 100/102 | 95.9% | 3.84 |

At M=1, N=96 and K=5120 the ideal 85% budget is about 0.53 µs. A [single-wave graph replay](launch.json) took 2.18 µs at the corresponding graph length. A selector change alone is unlikely to close that gap. At M=64 the [prepared-input results](retile.md#how-much-could-activation-reuse-save) also show where conversion reuse alone would leave the core over budget.

## What changed

**33–64 tokens.** For N divisible by 64 in 14848–16896 and aligned K in 3072–8192, a workgroup still owns a 64 × 64 output tile. Four waves now cover all 64 rows and 16 columns each. The preceding 2 × 2 arrangement gave each wave 32 rows and 32 columns. Both assign 32 FP32 accumulators per lane. Using K64 stages with two steps per loop keeps each stage small and preserves the K16 summation order. This is a change to the configuration selector only.

**3–16 tokens.** For K=2048 and N divisible by 64, the fused path handles a complete 64-column panel when N is 2048–6144. At M=3 the lower limit is 2560. The eight waves share each converted activation fragment across four 16-column WMMA operations. A lane keeps 32 FP32 accumulators and fetches four group scales per word before the activation maximum reduction. The other K=2048 WMMA schedules keep their original 16 columns and byte loads. At M=3 we switch from dot, which has a different reduction order.

Neither rule introduces a configuration field. Both reuse the existing 64 × 64 repack and apply the E4M3 group scale to each K16 contribution. The epilogue still applies tensor and token scales.

### Resource use

Values give VGPRs per lane on 0.4.1 and 0.5.5 respectively. LDS is bytes per workgroup. The table compares the preceding and current schedules on the same hardware. At M=3 the old schedule was dot, so the first row covers M=4–16.

| M | N × K | Previous VGPRs | Current VGPRs | LDS bytes, previous → current |
| ---: | ---: | ---: | ---: | ---: |
| 4–16 | 5120 × 2048 | 158 / 158 | 184 / 184 | 8768 → 33344 |
| 64 | 16384 × 3072 | 97 / 100 | 128 / 130 | 8448 → 8448 |
| 64 | 16384 × 5120 | 141 / 141 | 128 / 130 | 16896 → 8448 |

## Selecting the ranges

Both R9700s ran the same tests for the affected catalog projections. Additional tests varied one or both dimensions beyond the catalog. The counts below include repeats on each card. They use the sweeps that informed the rules, so the independent 399-case replay above is the better estimate of the catalog gain.

| Sweep within the selected range | FlyDSL | Faster | Median time change | Smallest reduction |
| --- | --- | ---: | ---: | ---: |
| Standalone WMMA | 0.4.1 | 185/185 | −8.91% | 0.85% |
| Standalone WMMA | 0.5.5 | 185/185 | −7.85% | 0.32% |
| Fused WMMA | 0.4.1 | 194/194 | −3.29% | 0.27% |
| Fused WMMA | 0.5.5 | 194/194 | −3.49% | 0.99% |

At N=14336, K=5120 the shorter WMMA stage slowed all four confirmation comparisons on 0.4.1. At M=3, N=2112, K=2048, using the full fused panel raised time by 1.33% and 0.78% on the two compilers. The selector retains dot there. The neighboring-width tests do not cover every possible shape.

### Search archive

The [archive](gfx1201-vllm-geometry-search.json.gz) stores final ISA metadata in `isa` and paired full-layer graph times in `rows`. Match candidate index `i` against the same GPU, M, N and K with index −1 for the control. Each sample is in microseconds per layer. Suffix 13 denotes 0.5.5 and 41 denotes 0.4.1. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) describes the alternatives we dropped.

| Series | Rounds | Comparison |
| --- | ---: | --- |
| word | 13 | Direct packed scales with shifts (1–3) or FP8 byte selection (4–6), before or after weight loads and with the default cache modifier |
| reg | 13 | Register staging, original (7), packed scales (8, 10), wider weight reads with lane exchange (9, 11). Variants 10–11 decode during computation |
| stag | 13 | Staggered first K stage with up to 2, 4, 8, 16 or 32 offsets for variants 13–17 |
| wide | 21 | Direct scale reads on both GPUs across N |
| geo | 21 | WMMA configurations on both GPUs, including the original kernel (0) and variants 4 and 10 |
| check, bounds | 27, 21 | Confirmation of existing WMMA configurations and additional widths |
| multi | 15 | Fused 16-row blocks repeated across M |
| quad, qedge | 23, 19 | Four WMMA tiles per workgroup and additional width checks |

In the three fused series, the last three digits of `fan` give BF16 values per lane. The prefix selects byte loads (0), packed loads before or after finding each row maximum (1 or 2), or the four-tile candidate with one block along M (3). Entries `cols`, `fused` and `extra` store all-column errors for changed standalone schedules, fused catalog cases and extra cases respectively.

## Verification

The audit rebuilt 66 activation and fused variants and 106 standalone WMMA variants per compiler. It found zero VGPR spills, SGPR spills, scratch operations or private segment bytes. The full replay requires identical BF16 results to the previous schedule for 398 cases. The one exception is M=3, N=5120, K=2048, where moving from dot to WMMA changes FP32 summation order.

Per compiler, the [all-column checks](check_columns.py) compared two changed standalone WMMA cases, 137 fused catalog cases and 517 additional cases against FP32 products from the original weights. The maximum relative L2 error was 0.00182 against the 0.005 limit. The independent catalog check sampled rows and columns in all 399 cases. The worst sampled error was 0.00204.

The vLLM checkout passed 69 focused tests and 204 calls through dynamic full-graph compilation. A Qwen3-4B prefill smoke test with 16 sequences of 256 tokens measured mean token negative log likelihood of 1.577625 for the RDNA 4 backend versus 1.570515 for emulation. This separate prefill run does not exercise the changed batch sizes.

### Repeatability at M=64

The three-graph replay showed a smaller QKVZ gain on 0.5.5 than the multi-candidate sweep. We therefore repeated the three-graph comparison five times per GPU and compiler for both changed M=64 cases. Each comparison rebuilt the graphs, reused the catalog seed and measured 13 randomized rounds. The [search archive](gfx1201-vllm-geometry-search.json.gz) stores the results under `repeat` with the compiler suffix and GPU number. The catalog uses the original replay for every case.

| FlyDSL | GPU | K at N=16384 | Faster runs | Median time change | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 0 | 3072 | 5/5 | -2.72% | -2.94% to -2.00% |
| 0.4.1 | 0 | 5120 | 5/5 | -13.63% | -15.26% to -8.55% |
| 0.4.1 | 1 | 3072 | 5/5 | -2.79% | -3.39% to -1.95% |
| 0.4.1 | 1 | 5120 | 5/5 | -12.03% | -13.71% to -2.25% |
| 0.5.5 | 0 | 3072 | 5/5 | -2.60% | -4.16% to -2.05% |
| 0.5.5 | 0 | 5120 | 5/5 | -11.85% | -12.45% to -10.08% |
| 0.5.5 | 1 | 3072 | 5/5 | -2.71% | -4.31% to -2.63% |
| 0.5.5 | 1 | 5120 | 5/5 | -10.11% | -11.32% to -4.81% |

## Replay

Run `python dispatch.py --geometry` here to verify the full comparison and regenerate the CSV and tables on CPU.

To reproduce this pass with the current checkout, first apply the [short-batch](narrow-control.patch) and [prefill](prefill-control.patch) control patches in that order inside a disposable copy of the backend’s `rdna4` directory. For fresh measurements set `vllm` to the checkout with the updated geometry selector, `weights` to the [checkpoint directory](README.md) and `run` to a new absolute directory per compiler. The [control patch](geometry-control.patch) restores the preceding selector in a separate package. Earlier patches restore the draft.

```bash
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/geometry-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
control="$PWD/tiles-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/scales-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/retile-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/eight-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/decode-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/previous.patch"
(cd "$run/draft" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/columns.jsonl" --retile
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/fused.jsonl"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/extra.jsonl" --extra
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --geometry --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs, use `python dispatch.py --geometry --data "$run041" "$run055" --backend "$backend"`.
