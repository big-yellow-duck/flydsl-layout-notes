# R9700 · Fused WMMA for three to eight tokens

[Next pass on WMMA tile selection](retile.md)

[All batches](eight-tables.md) · [Per-shape CSV](gfx1201-vllm-eight.csv) · [Graph samples and ISA](gfx1201-vllm-eight.json.gz) · [Search and correctness checks](gfx1201-vllm-eight-search.json.gz)

The selector now converts up to eight BF16 rows and multiplies them by 16 columns of repacked NVFP4 weights in one launch. The change covers **60 of 399 cases** in the [RDNA 3 model catalog](README.md). Previously these shapes used a separate FP8 conversion followed by WMMA or, at M=3 for some projections, a fused dot kernel. The repack format, per-group scaling and standalone WMMA schedules are unchanged.

## Full BF16-input layer

We replayed the draft, the [previous selector](decode.md) and the updated backend together. The times below use the geometric mean of paired latency ratios. Coverage counts are out of 399. Both percentages are medians over individual cases. The [ideal roofline](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses each card’s streaming bandwidth and a register benchmark including FP4 decode and K16 scaling.

| FlyDSL | Time vs draft | Time vs previous | Changed 60 vs previous | Ideal | Fused | ≥85% fused, previous → new | ≥85% ideal, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -19.1% | -0.5% | -3.1% | 78.3% | 89.9% | 268 → 282 | 152 → 163 |
| 0.5.5 | -18.4% | -0.5% | -3.2% | 78.8% | 90.2% | 273 → 286 | 156 → 168 |

All 60 changed cases were faster on both compilers. Within these 60 cases, the count reaching 85% of the measured fused reference rose from 40 to 54 on 0.4.1 and from 41 to 54 on 0.5.5. The unchanged cases provide a check on run-to-run variation. A small movement near the cutoff can change the count.

### Changed projections

Each row combines M=3, 4, 5, 6, 7 and 8. The count shows how many of those six met 85% of the measured fused reference. Latency changes use the previous selector as the control.

| N | K | Time, 0.4.1 | Count | Fused median | Time, 0.5.5 | Count | Fused median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5120 | 6144 | -3.2% | 0 → 6 | 85.8% | -3.1% | 0 → 6 | 85.9% |
| 6144 | 4096 | -5.8% | 0 → 0 | 84.1% | -5.6% | 0 → 0 | 84.1% |
| 7168 | 5120 | -2.7% | 4 → 6 | 87.6% | -2.2% | 5 → 6 | 87.6% |
| 8192 | 3840 | -3.8% | 0 → 6 | 86.1% | -4.0% | 0 → 6 | 86.3% |
| 14336 | 5120 | -2.3% | 6 → 6 | 91.9% | -2.3% | 6 → 6 | 91.7% |
| 16384 | 3072 | -3.1% | 6 → 6 | 90.3% | -3.8% | 6 → 6 | 90.4% |
| 16384 | 5120 | -1.5% | 6 → 6 | 92.7% | -2.1% | 6 → 6 | 92.7% |
| 28672 | 4096 | -5.1% | 6 → 6 | 94.5% | -5.1% | 6 → 6 | 94.5% |
| 34816 | 5120 | -2.1% | 6 → 6 | 95.2% | -2.0% | 6 → 6 | 95.3% |
| 51200 | 5120 | -1.4% | 6 → 6 | 96.7% | -1.3% | 6 → 6 | 96.7% |

### Attention examples on 0.5.5

Times are median microseconds. The percentage change uses the median of 13 paired ratios, so it can differ from the ratio of the two medians.

| M | N | K | Previous | New | Time | Fused, previous → new | Ideal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 8192 | 3840 | 34.23 | 32.40 | -5.3% | 82.1% → 86.7% | 85.7% |
| 4 | 8192 | 3840 | 34.16 | 32.54 | -4.7% | 82.4% → 86.4% | 85.4% |
| 8 | 8192 | 3840 | 33.91 | 33.00 | -2.6% | 83.4% → 85.7% | 84.7% |
| 3 | 5120 | 6144 | 34.10 | 32.99 | -3.2% | 82.4% → 85.1% | 84.1% |
| 4 | 5120 | 6144 | 33.73 | 32.75 | -2.9% | 83.4% → 85.9% | 84.8% |
| 8 | 5120 | 6144 | 33.91 | 32.88 | -3.1% | 83.4% → 86.0% | 84.9% |
| 3 | 6144 | 4096 | 28.14 | 26.72 | -5.1% | 79.8% → 84.0% | 83.1% |
| 4 | 6144 | 4096 | 28.81 | 26.82 | -6.8% | 78.0% → 83.8% | 82.9% |
| 8 | 6144 | 4096 | 28.36 | 27.17 | -4.2% | 79.7% → 83.2% | 82.3% |

## Why four lanes per row help

The K=2048 kernel assigns two lanes to each of 16 rows. Even when only eight rows are valid, wave instructions still execute the conversion loop for a full tile. For longer reductions the new layout uses four lanes for each of eight rows. Each lane converts half as many inputs for a given K slice.

For row 2, lanes 2 and 18 load the two K8 halves of even K16 groups. Lanes 10 and 26 load the halves of odd groups. The four lanes reduce the peak with XOR distances 8 and 16. Each wave publishes its maximum for this row to LDS. All waves then compute the same token scale and pack their own values. On odd groups an XOR shuffle with distance 8 sends the two packed FP8 words to the lanes WMMA expects for row 2. The hardware still produces a 16 × 16 tile. Only valid rows reach the output.

One workgroup spans K. Each wave accumulates a different K slice, applying the FP8 group scale to each WMMA result. The final reduction sums the FP32 partials, multiplies by the tensor and token scales and rounds to BF16. This saves a launch and avoids writing and reading the FP8 activation matrix. It repeats conversion across output tiles, which limits the useful range.

The rule requires 3 ≤ M ≤ 8, N ≥ 1024 and N divisible by 16. K selects an existing conversion width. There is no additional tuning parameter.

| K | BF16 values per lane | K per wave | Waves | VGPRs, 0.4.1 / 0.5.5 | LDS bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3072 | 96 | 384 | 8 | 121 / 123 | 8512 |
| 3840 | 80 | 320 | 12 | 102 / 102 | 12736 |
| 4096 | 128 | 512 | 8 | 165 / 163 | 8512 |
| 5120 | 160 | 640 | 8 | 202 / 200 | 8512 |
| 6144, N ≥ 4096 and M=3–5 | 128 | 512 | 12 | 164 / 163 | 12736 |
| 6144, other eligible cases | 96 | 384 | 16 | 121 / 123 | 16960 |

## What remains below 85%

For N ≥ 2048 the median measured fused percentages are 91.0% and 91.1% on 0.4.1 and 0.5.5. At M=64 the medians are 74.9% and 74.3%. The two narrowest projections account for 42 and 41 misses out of 42. For M=1, N=96, K=5120 the 85% ideal target allows about 0.53 µs. The [single-wave launch measurement](launch.json) alone took 2.18 µs at the corresponding graph size. Absolute latency matters for these shapes.

## Search and verification

The initial targeted sweep evaluated 88 configurations at 55 projections per compiler. At M=3, 4 and 8 the first set of widths beat the control in all 165 comparisons on each compiler. Geometric mean time fell 6.6% on 0.4.1 and 6.4% on 0.5.5. These results include synthetic widths beyond the catalog. The tables above use a separate 399-case replay per compiler.

The K=6144 follow-up tested 128 and 192 BF16 values per lane against 96 at 11 output widths and five token counts. This sweep used 21 measured rounds and five graph replays per sample. At M=3–5 and N ≥ 4096, 128 won all 27 comparisons per compiler. The median improvement was 0.91% on 0.4.1 and 1.09% on 0.5.5. The 192-value option used 242 and 240 VGPRs and improved the respective medians by 0.25% and 2.06%. We chose the more consistent 128-value option. The smaller grids showed regressions, and the original 96-value path at M=6–8 already took about 32.8 µs in the full Qwen replay.

The final comparison replaces just the three changed Qwen cases with fresh three-way replays on the same GPU using the same seeds, weight rotation and controls. The search archive retains the first complete runs under `before_deep`, the width sweep under `deep`, a preliminary single-projection run under `q` and the full 21-batch recheck under `replay`. The preliminary runs used different GPUs for the two compilers. Only the recheck on the original GPU supplies the replacement rows.

The search archive uses suffix 41 for FlyDSL 0.4.1 and 13 for 0.5.5. Negative indices are controls. The two configuration entries are output columns and a code for the variant. In `deep`, `wide` and `slim` the code gives BF16 values per lane. In `loads`, `vectors` and `fold` the last three digits give K per wave divided by two. In `loads` the thousands digit enables prefetch. In `vectors` it selects an aligned load after the input load, after reduction or before the input load. In `fold` the thousands digit counts rows and the ten-thousands digit selects plain reads, prefetch or aligned reads. [Discarded trials](../../../../../../../experiments/nvfp4-rdna4/README.md#small-batch-activation-conversion-in-vllm) include the failed attempt to shrink accumulator storage.

Each projection ran on one of two R9700s under Python 3.13.18, PyTorch 2.13 and ROCm 10.1. The three HIP graphs used the same inputs and rotated through at least 128 MiB of prepared weights. Replay order was randomized each round. We discarded three warmups and measured 13 rounds. These timings exclude repacking, W4A4 input rounding and serving.

* The ISA audit covers 59 activation and fused variants per compiler and reuses 105 standalone WMMA audits after checking the source hash and schedules. No selected kernel had VGPR or SGPR spills, scratch instructions or private segment bytes.
* The [all-column check](check_columns.py) compared 115 fused cases and 441 additional cases per compiler to FP32 projections from the original checkpoint bytes. Maximum relative L2 errors were 0.1783% and 0.1818%.
* The [identity test](check_identity.py) moves the peak among all four lanes in the last wave and covers all K positions, a zero row and the scaling floor. It requires exact BF16 outputs at every M from 3 to 8. The [rounding check](rounding.py) compares FP8 bytes and FP32 scales to vLLM across 144,703,488 BF16 samples at each of three conversion widths.
* Both compilers passed the identity and rounding checks. The vLLM checkout passed 53 focused tests and 87 dynamic full-graph calls. A small Qwen3-4B run at 256 tokens per sequence gave mean token negative log likelihood of 1.577625 versus 1.570515 with emulation. This prefill check does not exercise the new small-batch dispatch.

## Replay

Run `python dispatch.py --eight` in this directory to validate the archive and regenerate the CSV and tables on CPU.

To replay this historical pass from the packed scale checkout, copy the backend and apply [scales-control.patch](scales-control.patch) followed by [retile-control.patch](retile-control.patch) inside the copy’s `rdna4` directory.

For fresh measurements set `vllm` to the checkout containing the eight-row kernel, `weights` to the [checkpoint directory](README.md) and `run` to a new absolute output directory per compiler. The [first patch](eight-control.patch) restores the previous selector in a separate package. Two older patches restore the draft for the third graph. The benchmark takes the draft schedules from the initial archive.

```bash
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/eight-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
control="$PWD/decode-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/previous.patch"
(cd "$run/draft" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python check_identity.py --eight
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/columns.jsonl"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/extra.jsonl" --extra
for width in 16 32 64; do
    HIP_VISIBLE_DEVICES=0 python rounding.py --width "$width"
done
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --decode --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs, use `python dispatch.py --eight --data "$run041" "$run055" --backend "$backend"`.
