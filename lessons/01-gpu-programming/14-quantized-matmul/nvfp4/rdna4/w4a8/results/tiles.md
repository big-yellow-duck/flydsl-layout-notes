# R9700 · Sharing FP8 activations across two WMMA tiles

[Next pass on column waves and full-panel fusion](geometry.md)

[All batches](tiles-tables.md) · [Per-shape CSV](gfx1201-vllm-tiles.csv) · [HIP graph samples and ISA](gfx1201-vllm-tiles.json.gz) · [Search and verification](gfx1201-vllm-tiles-search.json.gz)

The selector changed **18 of 399 cases**. At 9–16 tokens, four projections now convert activations and compute 32 output columns in a single launch. This cut time by 3.3% and 3.6% on FlyDSL 0.4.1 and 0.5.5 respectively. Two more cases use wider standalone activation conversion. All 18 changed cases were faster on both compilers.

## Full BF16 layer

We replayed the [draft](README.md), [previous selector](scales.md) and current selector as three HIP graphs in randomized order on the same GPU for each shape. Each graph used identical seeded BF16 inputs and rotated through the same prepared weights. Time changes use geometric means of median paired latency ratios from 13 rounds. Roofline percentages are medians across shapes. The [ideal reference](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses streaming bandwidth and a register loop with NVFP4 decode and K16 scaling.

| FlyDSL | Time vs draft | Time vs previous | Changed 18 vs previous | Ideal | Fused | ≥85% fused, previous → new | ≥85% ideal, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -19.6% | -0.14% | -3.1% | 79.0% | 90.3% | 285 → 287 | 172 → 171 |
| 0.5.5 | -18.8% | -0.16% | -3.4% | 79.0% | 90.3% | 290 → 291 | 174 → 176 |

In the 18 changed cases the counts reaching 85% of the measured fused reference were 8 → 10 and 9 → 10 in compiler order. Holding all unchanged cases fixed gives a catalog time reduction of 0.14% and 0.16%. The count at 85% of ideal stayed at eight for the changed cases on both compilers. The shifts in that column came from timing variation on unchanged schedules.

### Results by projection

Each of the first four rows covers M=9, 12, 13 and 16. The last two cover M=128 and M=512 respectively. Counts refer to 85% of the measured fused reference.

| N | K | Time, 0.4.1 | ≥85% | Fused median | Time, 0.5.5 | ≥85% | Fused median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6144 | 4096 | -5.0% | 0 → 0 | 83.3% | -4.7% | 0 → 0 | 83.2% |
| 28672 | 4096 | -5.0% | 4 → 4 | 92.8% | -4.8% | 4 → 4 | 92.7% |
| 8192 | 3840 | -1.5% | 0 → 1 | 84.5% | -1.9% | 0 → 1 | 84.7% |
| 16384 | 3072 | -1.8% | 4 → 4 | 88.3% | -3.1% | 4 → 4 | 89.3% |
| 5120 | 32768 | -1.3% | 0 → 1 | 85.8% | -1.4% | 1 → 1 | 87.5% |
| 576 | 7168 | -1.9% | 0 → 0 | 58.5% | -2.4% | 0 → 0 | 61.8% |

### Examples on 0.5.5

Times are median microseconds. The percentage change comes from paired samples and can differ from the ratio of the two displayed times.

| M | N | K | Previous | New | Time | Fused, previous → new | Ideal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 6144 | 4096 | 28.91 | 27.40 | -5.1% | 78.3% → 82.7% | 81.8% |
| 16 | 6144 | 4096 | 28.65 | 27.43 | -4.3% | 79.8% → 83.4% | 82.5% |
| 9 | 28672 | 4096 | 119.19 | 112.84 | -5.3% | 88.4% → 93.4% | 92.3% |
| 16 | 28672 | 4096 | 120.13 | 115.24 | -4.1% | 88.3% → 92.1% | 91.0% |
| 9 | 8192 | 3840 | 34.28 | 33.18 | -3.2% | 82.6% → 85.4% | 84.3% |
| 16 | 8192 | 3840 | 34.19 | 33.78 | -1.2% | 83.6% → 84.6% | 83.6% |
| 9 | 16384 | 3072 | 52.44 | 50.62 | -3.5% | 86.3% → 89.4% | 88.5% |
| 16 | 16384 | 3072 | 52.68 | 51.26 | -2.7% | 86.7% → 89.2% | 88.2% |
| 128 | 5120 | 32768 | 335.22 | 334.58 | -1.4% | 87.3% → 87.5% | 48.6% |
| 512 | 576 | 7168 | 47.83 | 46.64 | -2.4% | 60.2% → 61.8% | 34.3% |

### Where the target still falls short

M=64 reached 74.5% on both compilers against the measured fused reference. The [prepared-input experiment](retile.md#how-much-could-activation-reuse-save) found that most of those cases still need a faster multiplication kernel even if activation conversion is free. At N=96 and 576, 42 and 41 of the 42 cases were below 85%. For M=1, N=96, K=5120, 85% of the ideal reference allows 0.53 µs. The [single-wave graph measurement](launch.json) took 2.18 µs at that graph length. The catalog keeps those cases in every aggregate.

## How the tile changes

For 9–16 tokens the old path launched a BF16-to-E4M3 converter and then the regular FP8 WMMA kernel. A fused workgroup can instead reduce each row’s peak, convert the input once, and reuse each K16 fragment for **two adjacent 16-column WMMA operations**. Each lane keeps eight FP32 accumulators per tile. One 32-column block stays inside a 64-column panel of the existing repack. It reads four packed group scales per word before the token reduction, multiplies each WMMA partial by its K16 scale, and sums contributions across waves in LDS. Tensor and token scaling still happen at the end.

The selector uses its existing width and column fields. It requires N ≥ 1024 and a multiple of 32. Other geometries keep the preceding schedules. At K=3072 a second store pass handles rows 12–15, with a bound check against the actual token count.

| K | BF16 values per lane | Waves per workgroup | VGPRs 0.4.1 / 0.5.5 | LDS bytes |
| ---: | ---: | ---: | ---: | ---: |
| 3072 | 128 | 12 | 168 / 170 | 25408 |
| 3840 | 96 | 20 | 128 / 128 | 42304 |
| 4096 | 128 | 16 | 168 / 170 | 33856 |

We also kept two changes to standalone conversion. They retain contiguous loads and the same multiplication schedule.

* At K=32768 and M=125–128, 128 values per lane halve the number of threads per row from 512 to 256. This avoids the slowdown as the total thread count approaches 65,536. The gain dropped away at M=129.
* At K=7168 and M=448–576, 32 values per lane reduce the thread count from 448 to 224. The best consistent gains were near M=512. The benefit faded by M=640.

## Search and verification

The [search archive](gfx1201-vllm-tiles-search.json.gz) uses suffix 41 for FlyDSL 0.4.1 and 13 for 0.5.5. Index −1 is the control. Each timing array contains microseconds per operation. Compare samples at matching indices for the same shape.

* `stripe` records ISA for 158 converter builds and 13-sample conversion timings. The `v` field selects contiguous loads (0), eight values per step across the block (1) or wave (2), or 16 per step across the block (3). `layer` and `near` refer to those builds by index, with 15 and 21 samples per full layer respectively. Some interleaved loads won in isolation. The contiguous variant captured the repeatable layer savings near the two slowdowns.
* `two` records 52 builds per compiler. The last three digits of `fan` encode values per lane. The thousands digit selects byte loads (0) or packed scale loads before reduction (1), before FP8 packing (2) or after packing (3). On 0.5.5 the best median two-tile candidates at K=5120 and 6144 were 11.9% and 9.0% slower than separate conversion. We kept the existing dispatch there.
* `wide` varies N from 1024 to 28672 with early packed scale loads. Each shape has 15 measured rounds of three HIP graph replays. For the chosen widths the new path won 90 of 90 comparisons on 0.4.1 and 96 of 96 on 0.5.5. We excluded six 0.4.1 comparisons at K=3840, N=10240 and 16384 because the ISA audit started near the end of that sweep. The full catalog replay ran separately after the audit.

Both versions passed the ISA checks for **66 activation and fused variants and 106 standalone WMMA variants**, with zero VGPR or SGPR spills, private scratch bytes or scratch instructions. We rebuilt the activation and fused variants and reused the preceding standalone ISA records after checking identical kernel source, schedules and shape coverage. The largest sampled relative L2 error against FP32 was 0.002041. The 381 unchanged schedules and both conversion-only cases also matched the preceding BF16 output bit for bit.

The vLLM checkout passed 65 focused tests and 171 dynamic full-graph calls. At each of the two selected conversion widths, both compilers matched vLLM for 144,703,488 FP8 output bytes and all token scales. The [diagonal projection](check_identity.py) matched exactly across all K positions, including the 12-wave final store at K=3072. The [full-column check](check_columns.py) covers the 137 fused cases and 517 additional cases per compiler.

### Short-prefix model check

The [Qwen3-4B comparison](check_prefixes.py) uses vLLM’s online NVFP4 weight quantizer on 252 linear layers. It switches only the 36 attention output projections (N=2560, K=4096) between the preceding and updated schedules. We took prefixes of 16 separate 256-token chunks of GSM8K test text and compared next-token logits. This small sample checks numerical behavior. It does not establish model accuracy.

| M | Scored positions | Mean token NLL, previous → new | Top-1 agreement | Relative L2 of logits |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 128 | 4.93683 → 4.94548 | 98.44% | 0.02162 |
| 16 | 240 | 4.19411 → 4.19168 | 97.50% | 0.03078 |

The fused reduction changes the order of FP32 addition. BF16 rounding can change the logits after many layers. These comparisons use the previous selector as the control. The layer error checks above use the FP32 reference.

To repeat the comparison after creating the control package below, run `python check_prefixes.py "$model" "$test_parquet"` with the pinned [model directory](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) and [test split](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet).

## Replay

Run `python dispatch.py --tiles` here to verify the full comparison and regenerate the CSV and tables on CPU.

For fresh measurements set `vllm` to the checkout with two-tile WMMA, `weights` to the [checkpoint directory](README.md) and `run` to a new absolute directory per compiler. The [control patch](tiles-control.patch) restores the preceding selector in a separate package. Earlier patches restore the draft.

```bash
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/tiles-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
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
HIP_VISIBLE_DEVICES=0 python rounding.py --width 32
HIP_VISIBLE_DEVICES=0 python rounding.py --width 128
HIP_VISIBLE_DEVICES=0 python check_identity.py --tiles
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/columns.jsonl"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/extra.jsonl" --extra
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --tiles --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs, use `python dispatch.py --tiles --data "$run041" "$run055" --backend "$backend"`.
