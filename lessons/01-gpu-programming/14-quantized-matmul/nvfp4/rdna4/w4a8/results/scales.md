# R9700 · Prefetching four FP8 group scales

[Next pass on sharing conversions across tiles](tiles.md)

[All batches](scales-tables.md) · [Per-shape CSV](gfx1201-vllm-scales.csv) · [HIP graph samples and ISA](gfx1201-vllm-scales.json.gz) · [Search and verification](gfx1201-vllm-scales-search.json.gz)

The updated kernel and selector cut BF16 layer time in **66 of 399 cases**. Nine more cases reached 85% of the measured fused reference on each compiler. Those gains came from Llama 3.1 8B QKV and Qwen3.8-27B attention output at M=3–8.

The 60 cases already using the eight-row kernel now fetch four FP8 group scales together. This cut time by 1.1% on FlyDSL 0.4.1 and 1.2% on 0.5.5. The other six cases use SmolLM2 MLP down at K=8192. Combining packed scale loads with fused activation conversion cut their time by 7.2% and 7.1%.

## Full BF16 layer

All three HIP graphs used the same inputs and rotated through the same prepared weights. We replayed the [draft](README.md), [previous selector](retile.md) and updated kernel together. Time changes are geometric means of paired latency ratios. The [ideal roofline](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses streaming bandwidth and a register loop including NVFP4 decode and K16 scaling. Roofline percentages are medians over individual cases.

| FlyDSL | Time vs draft | Time vs previous | Changed 66 vs previous | Ideal | Fused | ≥85% fused, previous → new | ≥85% ideal, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -19.4% | -0.27% | -1.6% | 78.5% | 90.2% | 277 → 286 | 160 → 170 |
| 0.5.5 | -18.7% | -0.35% | -1.8% | 78.9% | 90.3% | 281 → 290 | 161 → 174 |

Of the 66 changed cases, 57 reached 85% of the measured fused reference on 0.4.1, up from 48. On 0.5.5 the count rose from 49 to 58. Holding the 333 unchanged cases fixed gives a catalog time reduction of 0.27% and 0.30%. The full replay also includes timing variation on unchanged schedules. Small changes near the cutoff can move the count.

### Projection results at three to eight tokens

Each count is out of six. The percentages compare with the previous selector in the same replay. A few tenths of a percent on wide projections are within the variation observed across runs.

| N | K | Time, 0.4.1 | ≥85% | Fused median | Time, 0.5.5 | ≥85% | Fused median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 8192 | -7.2% | 0 → 0 | 78.9% | -7.1% | 0 → 0 | 79.2% |
| 5120 | 6144 | -1.9% | 0 → 4 | 86.2% | -2.4% | 1 → 4 | 86.6% |
| 6144 | 4096 | -2.2% | 0 → 5 | 86.0% | -2.6% | 0 → 6 | 86.3% |
| 7168 | 5120 | -1.4% | 6 → 6 | 88.8% | -1.5% | 6 → 6 | 89.1% |
| 8192 | 3840 | -1.6% | 6 → 6 | 87.2% | -1.8% | 6 → 6 | 87.6% |
| 14336 | 5120 | -0.8% | 6 → 6 | 92.6% | -1.0% | 6 → 6 | 92.6% |
| 16384 | 3072 | -0.7% | 6 → 6 | 90.8% | -0.8% | 6 → 6 | 91.2% |
| 16384 | 5120 | -0.9% | 6 → 6 | 93.5% | -1.1% | 6 → 6 | 93.7% |
| 28672 | 4096 | -0.5% | 6 → 6 | 94.9% | -0.4% | 6 → 6 | 94.9% |
| 34816 | 5120 | -0.3% | 6 → 6 | 95.5% | -0.5% | 6 → 6 | 95.7% |
| 51200 | 5120 | -0.2% | 6 → 6 | 96.8% | -0.2% | 6 → 6 | 96.9% |

### Examples on 0.5.5

Times are median microseconds. Changes use the median of 13 paired ratios, so they can differ slightly from ratios of the two medians.

| M | N | K | Previous | New | Time | Fused, previous → new | Ideal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2048 | 8192 | 20.63 | 18.68 | -9.1% | 72.8% → 80.4% | 79.5% |
| 4 | 2048 | 8192 | 20.55 | 18.89 | -8.1% | 73.2% → 79.7% | 78.7% |
| 8 | 2048 | 8192 | 20.63 | 19.52 | -5.4% | 73.6% → 77.8% | 76.9% |
| 3 | 6144 | 4096 | 26.70 | 26.10 | -2.3% | 84.1% → 86.0% | 85.1% |
| 4 | 6144 | 4096 | 26.61 | 25.98 | -2.4% | 84.5% → 86.6% | 85.6% |
| 8 | 6144 | 4096 | 27.26 | 26.40 | -3.2% | 83.0% → 85.7% | 84.8% |
| 3 | 5120 | 6144 | 32.96 | 31.99 | -3.0% | 85.2% → 87.8% | 86.8% |
| 4 | 5120 | 6144 | 33.18 | 32.30 | -2.7% | 84.8% → 87.1% | 86.0% |
| 8 | 5120 | 6144 | 33.95 | 33.40 | -1.7% | 83.3% → 84.6% | 83.6% |

### Remaining limits

At M=64 the median full layer reached 75.1% and 74.5% of the measured fused reference. Of the 42 cases from the two narrowest projections, 42 and 41 fell below 85%. Neither group changes dispatch in this pass. The [prepared-input comparison](retile.md#how-much-could-activation-reuse-save) estimates how much time activation reuse could save. The [single-wave measurement](launch.json) by itself exceeds the ideal time budget for some narrow shapes.

For four projections near the dispatch transition, these are the microseconds still needed to reach 85% of the measured fused reference on 0.5.5. Each entry is the measured median minus the allowed time, floored at zero. The increase at M=9 includes the separate activation launch and a different multiplication schedule.

| N × K | M=8 | M=9 | M=12 | M=16 | M=32 | M=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 8192 | 1.66 | 2.79 | 2.84 | 2.71 | 2.50 | 6.60 |
| 5120 × 6144 | 0.15 | 0.92 | 0.80 | 0.84 | 2.64 | 9.60 |
| 6144 × 4096 | 0.00 | 2.29 | 1.73 | 1.74 | 2.49 | 5.16 |
| 8192 × 3840 | 0.00 | 1.00 | 0.71 | 0.40 | 0.92 | 6.39 |

## Where the four bytes go

Each 64 × 64 weight panel already has four consecutive E4M3 scale bytes per output column. A workgroup handles 16 columns. Within a wave the two lanes for column 5 read different K8 weight halves and use the same group scale. They fetch the four scale bytes as one 32-bit word before reducing the maximum BF16 activation for each row. This puts independent scale reads ahead of the barrier.

The first four K16 contributions use bits 0–7, 8–15, 16–23 and 24–31 of that word. Each FP8 WMMA still produces a separate FP32 partial. Its scale multiplies that partial before accumulation. The epilogue applies the tensor and token scales. The packed weight layout, activation rounding and summation order stay unchanged on existing fused schedules.

For K=8192 the selector now assigns 128 BF16 inputs per lane across 16 waves. Four lanes per row in each wave cover 512 K values. The workgroup covers the entire reduction, avoiding a separate activation launch. The rule requires N ≥ 1024, N divisible by 16 and M=3–8. It uses the existing selector fields. K=2048 retains its 16-row kernel and byte loads.

## Search and validation

We measured seven output widths from 1024 through 16384 for each of seven K sizes, including widths outside the model catalog. The general sweep used 15 rounds with three replays per sample. Among the 210 comparisons per compiler matching the selected eight-row rules, the new kernel won 209 on 0.4.1 and 210 on 0.5.5. The exception was M=8, N=2048, K=5120 on 0.4.1, up 0.47%.

We repeated K=5120 on both cards independently, using 31 measured rounds per shape. Each cell shows the median and worst paired latency change over M=3–8. Negative means lower latency. These checks are separate from the full comparison.

| N | 0.4.1 GPU 0 | 0.4.1 GPU 1 | 0.5.5 GPU 0 | 0.5.5 GPU 1 |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | -4.28% / -0.918% | -4.08% / -0.004% | -5.84% / -1.929% | -6.00% / -2.040% |
| 7168 | -1.77% / -0.441% | -1.90% / -0.690% | -1.81% / -0.648% | -1.95% / -0.798% |
| 14336 | -1.08% / -0.497% | -1.03% / -0.520% | -1.26% / -0.592% | -1.29% / -0.721% |
| 16384 | -0.89% / -0.361% | -1.03% / -0.469% | -1.17% / -0.568% | -1.24% / -0.660% |
| 34816 | -0.39% / -0.095% | -0.44% / -0.170% | -0.53% / -0.256% | -0.45% / -0.166% |
| 51200 | -0.27% / -0.036% | -0.22% / -0.038% | -0.30% / -0.115% | -0.28% / -0.139% |

For the M=8, N=2048 exception on 0.4.1, the 31-round repeats measured a 1.45% improvement on GPU 0 and a 0.004% improvement on GPU 1. The second result is effectively a tie. At N=51200 the savings were small on both cards, so the advantage is clearest on smaller widths.

* Python 3.13.18, PyTorch 2.13 and ROCm 10.1. Each model projection ran on the same R9700 across compilers. The full benchmark uses three warmups and 13 measured rounds in randomized order with at least 128 MiB of prepared weights. There are three replays per sample through M=128 and one for larger batches. The timings exclude weight preparation, serving and W4A4 input rounding.
* Each compiler passed an ISA audit of 60 activation and fused variants. The report reuses the 106 standalone WMMA audits after checking the kernel hash and every selected schedule. Zero VGPR or SGPR spills, private segment bytes or scratch instructions were present.
* The replay requires bitwise output agreement with the previous selector for all 393 cases with the same activation dispatch. K=8192 changes the K reduction order in six cases. All 399 were checked against FP32 projections at sampled coordinates. The [all-column check](check_columns.py) covers all 121 fused catalog cases and 473 additional shapes per compiler, using the original packed weight bytes. Maximum relative L2 errors were 0.1818% and 0.1818% against a 0.5% limit.
* A [diagonally scaled identity projection](check_identity.py) gives the four bytes distinct powers of two. Both compilers returned exact BF16 results at all K positions for each supported eight-row K size, M=3–8, four peak placements, a zero row and the scale floor.
* The vLLM checkout passed 60 focused tests and 147 dynamic full-graph calls. A Qwen3-4B prefill smoke test on 16 sequences of 256 tokens gave mean token negative log likelihood of 1.577625 with FlyDSL versus 1.570515 in emulation. This prefill run does not exercise the M=3–8 schedules.

The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md#loading-fp8-group-scales-in-vllm) covers the discarded standalone WMMA instructions, vector weight loads, K=2048 and the 9–16 token trial.

### Search archive

Names ending in 41 use FlyDSL 0.4.1 and 13 use 0.5.5. A final −0 or −1 identifies the GPU for the repeated K=5120 checks. The `isa` array records each build and its register metadata. The `rows` array records microseconds per layer. Index −1 in the timing rows denotes the control. Match samples at the same M, N and K in a sweep.

* `packed`, `compat` and `pair` test standalone WMMA. Variant 1 selects a byte directly, 2 failed assembly, 3 selects the high half of a word and 4 requests the 64-bit encoding. The search excludes failed builds and candidates with spills.
* `wmma` compares fused alternatives. The last three digits of `fan` are BF16 values per lane. The thousands digit selects baseline byte reads, aligned weight loads before or after reduction, exchanging the weight halves before reduction, or prefetching just the scales.
* `general` tests the packed scale loads across widths. `tall` tests 16 active rows and `repeat` repeats the K=5120 checks. For these sweeps `fan` is the BF16 count per lane. The `cols` and `extra` arrays contain full-output relative L2 errors.

## Replay

Run `python dispatch.py --scales` here to verify the full comparison and regenerate the CSV and tables on CPU.

For fresh measurements set `vllm` to the checkout with the packed scale loads, `weights` to the [checkpoint directory](README.md) and `run` to a new absolute directory per compiler. The [control patch](scales-control.patch) restores the preceding selector in a separate package. Earlier patches restore the draft.

```bash
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/scales-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
control="$PWD/retile-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/eight-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/decode-control.patch"
(cd "$run/draft" && git apply --no-index "$control")
control="$PWD/previous.patch"
(cd "$run/draft" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python check_identity.py
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/columns.jsonl"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/extra.jsonl" --extra
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --scales --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs, use `python dispatch.py --scales --data "$run041" "$run055" --backend "$backend"`.
