# R9700 · Fusing activation conversion on narrow projections

[Next comparison · Streaming reads](streaming.md)

To restore this version from the next checkout, apply [streaming-control.patch](streaming-control.patch) in a copy of its `rdna4` directory first.

[Batch and projection tables](panels-tables.md) · [399 cases per compiler](gfx1201-vllm-panels.csv) · [Paired graph samples and ISA](gfx1201-vllm-panels.json.gz) · [Search, repeats and validation](gfx1201-vllm-panels-search.json.gz)

The selector changes ten shapes from the [RDNA 3 catalog](../../../rdna3/w4a16/results/gfx1151-vllm-model-shapes.md). All ten were faster on both compilers. The geometric mean reduction in full-layer time was 15.3% and 15.6% on FlyDSL 0.4.1 and 0.5.5 respectively. These shapes still fall short of the 85% ideal target.

## How much work to share

On the Qwen BA projection, a standalone WMMA sweep at M=8192 measured 79.85 µs with prepared FP8 input and 268.80 µs for the full BF16 layer. These short screening runs used eight layers. Changing the WMMA tile, split count or traversal saved at most 1.1% at that size. The separate conversion, extra traffic and launch were worth investigating together.

The new paths reuse the existing per-token FP8 converter inside a 16-row WMMA workgroup. Each thread converts 128 BF16 values. The packed activation stays in registers, and each wave computes a partial sum over K. FP8 WMMA, group scaling every 16 elements, FP32 reduction and final scaling keep their existing arithmetic. The selected column count controls how many workgroups repeat the conversion. There is no new configuration field.

| Projection | M | Columns per workgroup | Workgroups per 16 rows | Waves | VGPRs per lane | LDS bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| N=96, K=5120 | 33–160 | 32 | 3 | 20 | 168 | 42,304 |
| N=96, K=5120 | 161–256 | 48 | 2 | 20 | 179 | 62,784 |
| N=96, K=5120 | 480–512 or ≥2816 | 96 | 1 | 20 | 156 / 158 | 42,304 |
| N=576, K=7168 | 9–16 | 32 | 18 | 28 | 168 | 59,200 |

VGPR counts are the same for both compilers except where given in 0.4.1 / 0.5.5 order.

* At 48 columns the second block starts at column 48. Its first WMMA tile uses packed columns 48–63 in panel zero. The next two use columns 64–95 in panel one. We compute both weight and scale offsets per 16-column tile. A linear thread index covers 768 outputs with 640 threads. The second pass starts at row 13, column 16.
* A 96-column block computes three 32-column bands in sequence. It keeps the converted row live, then reuses LDS after a barrier between bands. Holding all six tiles live spilled registers. The new path replaces the reverse-order standalone converter for long BA inputs.
* DeepSeek KV-A uses the same 32-column rule as any multiple of 32 from N=320 through 1024 at K=7168 and M=9–16. The next row block would leave 15 rows idle at M=17. The selector switches back to separate conversion there.

## Full-layer results

The [previous selector](striped.md) and the [draft PR](README.md) ran alongside this version on two R9700s. Each projection stays on one GPU. Each graph cycles through at least 128 MiB of distinct weights and two activation buffers. The N=96 and N=576 cases use 486 and 58 layers respectively. Six projections use checkpoint weights and the others use seeded inputs. Each measurement follows three warmup rounds and takes 13 randomized rounds, with three graph replays per round through M=128 and one above. Times are median µs per layer. Changes use medians of paired ratios. Aggregate time changes are geometric means with equal weight per shape.

| FlyDSL | M | N | K | Previous | New | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 64 | 96 | 5120 | 6.78 | 6.08 | -10.68% | 24.3% | 22.0% → 24.5% |
| 0.4.1 | 128 | 96 | 5120 | 7.93 | 6.54 | -17.53% | 38.5% | 32.1% → 38.9% |
| 0.4.1 | 256 | 96 | 5120 | 9.81 | 8.69 | -11.23% | 53.0% | 47.4% → 53.6% |
| 0.4.1 | 512 | 96 | 5120 | 14.78 | 13.70 | -6.55% | 64.1% | 60.0% → 64.8% |
| 0.4.1 | 4096 | 96 | 5120 | 132.16 | 115.54 | -12.58% | 58.2% | 51.4% → 58.8% |
| 0.4.1 | 8192 | 96 | 5120 | 268.15 | 207.83 | -22.49% | 64.5% | 50.5% → 65.1% |
| 0.4.1 | 9 | 576 | 7168 | 9.30 | 7.57 | -18.66% | 50.8% | 41.8% → 51.4% |
| 0.4.1 | 12 | 576 | 7168 | 9.33 | 7.64 | -17.83% | 51.3% | 42.5% → 51.8% |
| 0.4.1 | 13 | 576 | 7168 | 9.34 | 7.68 | -17.80% | 51.4% | 42.7% → 51.9% |
| 0.4.1 | 16 | 576 | 7168 | 9.35 | 7.83 | -16.30% | 51.3% | 43.4% → 51.8% |
| 0.5.5 | 64 | 96 | 5120 | 6.71 | 6.15 | -8.11% | 24.0% | 22.2% → 24.2% |
| 0.5.5 | 128 | 96 | 5120 | 7.91 | 6.56 | -16.62% | 38.4% | 32.2% → 38.8% |
| 0.5.5 | 256 | 96 | 5120 | 9.83 | 8.44 | -14.22% | 54.6% | 47.3% → 55.2% |
| 0.5.5 | 512 | 96 | 5120 | 14.67 | 13.49 | -7.80% | 65.1% | 60.5% → 65.8% |
| 0.5.5 | 4096 | 96 | 5120 | 131.66 | 114.00 | -13.38% | 58.9% | 51.6% → 59.6% |
| 0.5.5 | 8192 | 96 | 5120 | 265.92 | 205.49 | -22.71% | 65.2% | 50.9% → 65.9% |
| 0.5.5 | 9 | 576 | 7168 | 9.18 | 7.42 | -19.20% | 51.8% | 42.3% → 52.4% |
| 0.5.5 | 12 | 576 | 7168 | 9.25 | 7.55 | -18.46% | 51.9% | 42.8% → 52.5% |
| 0.5.5 | 13 | 576 | 7168 | 9.26 | 7.61 | -17.97% | 51.8% | 43.0% → 52.4% |
| 0.5.5 | 16 | 576 | 7168 | 9.30 | 7.75 | -16.70% | 51.8% | 43.6% → 52.4% |

| FlyDSL | Time vs draft | Time vs previous | Changed 10 vs previous | Median ideal | Median fused | ≥85% fused, previous → new | ≥85% ideal, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.4% | -0.43% | -15.3% | 79.4% | 90.3% | 291 → 292 | 179 → 180 |
| 0.5.5 | -19.8% | -0.42% | -15.6% | 79.5% | 90.6% | 294 → 295 | 180 → 178 |

Starting from the draft, median ideal utilization rose from 61.7% to 79.4% on 0.4.1 and from 62.0% to 79.5% on 0.5.5. On the measured fused reference, the draft reached 85% on 176 and 196 cases, respectively.

Holding the other 389 shapes fixed gives a full-catalog time change of -0.41% and -0.43%. Small timing variations on unchanged schedules can move them across the 85% threshold.

| FlyDSL | Shapes | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 36.4% | 0/42 | 49.6% | 0/42 |
| 0.4.1 | M=1–16 | 90.2% | 168/204 | 91.2% | 172/204 |
| 0.4.1 | M=32 | 86.3% | 10/17 | 87.3% | 10/17 |
| 0.4.1 | M=64 | 75.5% | 2/17 | 76.4% | 2/17 |
| 0.4.1 | M=128 | 46.8% | 0/17 | 85.6% | 9/17 |
| 0.4.1 | M ≥ 256 | 35.5% | 0/102 | 93.6% | 99/102 |
| 0.5.5 | N ≤ 1024 | 37.6% | 1/42 | 50.0% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 166/204 | 91.1% | 171/204 |
| 0.5.5 | M=32 | 86.7% | 10/17 | 87.7% | 11/17 |
| 0.5.5 | M=64 | 74.6% | 1/17 | 75.4% | 2/17 |
| 0.5.5 | M=128 | 47.6% | 0/17 | 86.5% | 10/17 |
| 0.5.5 | M ≥ 256 | 36.1% | 0/102 | 96.1% | 100/102 |

The first row per compiler covers the two narrow projections. The other rows cover the 17 wider projections. The [ideal roofline](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The fused reference uses measured streaming bandwidth and a register loop including LUT decode and K16 group scaling. Achieving 85% of ideal on 125 cases requires exceeding the measured loop reference. That reference can be exceeded. On 14 small cases the 85% ideal budget is shorter than the [2.18 µs single-wave launch probe](launch.json).

Among the 17 wider projections, M=64 still has 15 cases below 85% of the measured fused reference on each compiler. This is the largest remaining aggregate gap among the wide batch groups. At M≥256 the medians are 93.6% and 96.1% of the fused reference, while the ideal median is around 36%. Improving the latter would require substantial changes to the decode and scaling work.

## Repeatability

Each GPU independently recaptured the graphs three times per case. The new schedules won 119 of 120 comparisons. The one loss was 0.07% at M=512 on 0.5.5. The archive keys begin with `repeat` followed by the compiler suffix and GPU index. These additional checks are separate from the full replay.

| FlyDSL | N | K | M | Faster runs | Median change | Range |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 0.4.1 | 96 | 5120 | 64 | 6/6 | -9.39% | -16.01% to -8.39% |
| 0.4.1 | 96 | 5120 | 128 | 6/6 | -19.79% | -23.87% to -16.93% |
| 0.4.1 | 96 | 5120 | 256 | 6/6 | -4.88% | -11.79% to -3.79% |
| 0.4.1 | 96 | 5120 | 512 | 6/6 | -7.14% | -7.79% to -2.34% |
| 0.4.1 | 96 | 5120 | 4096 | 6/6 | -13.76% | -14.31% to -13.04% |
| 0.4.1 | 96 | 5120 | 8192 | 6/6 | -23.51% | -24.15% to -22.94% |
| 0.4.1 | 576 | 7168 | 9 | 6/6 | -18.43% | -18.78% to -17.96% |
| 0.4.1 | 576 | 7168 | 12 | 6/6 | -17.90% | -18.41% to -17.40% |
| 0.4.1 | 576 | 7168 | 13 | 6/6 | -17.70% | -18.54% to -17.24% |
| 0.4.1 | 576 | 7168 | 16 | 6/6 | -16.35% | -16.61% to -15.45% |
| 0.5.5 | 96 | 5120 | 64 | 6/6 | -7.58% | -14.23% to -6.84% |
| 0.5.5 | 96 | 5120 | 128 | 6/6 | -18.46% | -22.16% to -15.98% |
| 0.5.5 | 96 | 5120 | 256 | 6/6 | -8.46% | -14.47% to -5.19% |
| 0.5.5 | 96 | 5120 | 512 | 5/6 | -4.90% | -8.60% to +0.07% |
| 0.5.5 | 96 | 5120 | 4096 | 6/6 | -12.95% | -13.26% to -12.29% |
| 0.5.5 | 96 | 5120 | 8192 | 6/6 | -22.64% | -23.70% to -22.04% |
| 0.5.5 | 576 | 7168 | 9 | 6/6 | -19.03% | -19.70% to -18.42% |
| 0.5.5 | 576 | 7168 | 12 | 6/6 | -18.31% | -18.82% to -17.98% |
| 0.5.5 | 576 | 7168 | 13 | 6/6 | -18.24% | -19.09% to -17.89% |
| 0.5.5 | 576 | 7168 | 16 | 6/6 | -16.92% | -17.47% to -16.51% |

We also repeated five unchanged wide schedules. In an earlier build, finding the N64 scale panel for each 16-column fragment raised the VGPR count from 168 to 169 on FlyDSL 0.4.1 at N=16384, K=3072. That build lost all 24 measurements there, with a median slowdown of 1.55%. Reusing the panel address for aligned blocks reduced the median difference to +0.07% in the diagnostic run. This also gave up an isolated 1.67% gain at N=8192, K=3840 on 0.5.5. Only the 48-column case needs to check for panel crossings. The following table uses the final implementation.

| FlyDSL | N | K | M | Faster runs | Median change | Range |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 0.4.1 | 5120 | 2048 | 3,8,16 | 8/18 | +0.02% | -0.30% to +0.29% |
| 0.4.1 | 6144 | 4096 | 9,12,13,16 | 4/24 | +0.10% | -0.18% to +0.26% |
| 0.4.1 | 8192 | 3840 | 9,12,13,16 | 3/24 | +0.06% | -0.08% to +0.25% |
| 0.4.1 | 16384 | 3072 | 9,12,13,16 | 6/24 | +0.05% | -0.12% to +0.30% |
| 0.4.1 | 28672 | 4096 | 9,12,13,16 | 16/24 | -0.03% | -0.32% to +0.16% |
| 0.5.5 | 5120 | 2048 | 3,8,16 | 8/18 | +0.01% | -0.32% to +0.51% |
| 0.5.5 | 6144 | 4096 | 9,12,13,16 | 0/24 | +0.15% | +0.00% to +0.27% |
| 0.5.5 | 8192 | 3840 | 9,12,13,16 | 21/24 | -0.15% | -0.49% to +0.29% |
| 0.5.5 | 16384 | 3072 | 9,12,13,16 | 8/24 | +0.02% | -0.12% to +0.14% |
| 0.5.5 | 28672 | 4096 | 9,12,13,16 | 16/24 | -0.04% | -0.31% to +0.09% |


## Checks and search data

Outside the catalog replay, all 60 sampled BA cases within the selected ranges ran faster on each compiler. At K=7168, all 184 combinations of the selected widths and row counts won on each compiler. The geometric mean latency reductions were 15.3% and 14.7% respectively.

* Each compiler passed 399 finite-output and sampled reference checks. All 389 unchanged schedules produced bitwise identical outputs to the previous selector. [All-column validation](check_columns.py) covered 150 catalog cases using fusion, 525 narrow cases and 520 additional cases per version. The sets overlap. The largest relative L2 error among those checks was below 0.182%.
* [Shifted diagonal checks](check_identity.py) hit every K position and compared every output exactly with varying group scales, including N=96 at M=33, 161 and 481, and N=576 at M=9 and 16.
* [ISA audit](audit.py) covered 72 activation and 106 standalone WMMA binaries per compiler. All 356 had zero VGPR and SGPR spills, private bytes and scratch instructions. The vLLM checkout passed 81 focused tests and 342 dynamic full-graph calls. The Qwen3-4B prefill smoke test on 16 sequences of length 256 gave mean token negative log likelihood of 1.577625 with FlyDSL and 1.570515 with emulation. It does not isolate these narrow projections.

The `per_tile` and `initial_isa` entries preserve the first indexing trial. The `align` entries isolate the change back to aligned panel addresses. `endguard` and `endexact` repeat the corresponding sweeps with the final implementation.

The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) includes the losing paths. In the search archive `13` means FlyDSL 0.5.5 and `41` means 0.4.1. Pair samples by GPU, M, N, K and round. `i=-1` is the previous selector and `i=-2` is the prepared FP8 core. Nonnegative indices reference ISA records. The `panels` sweep records the WMMA configuration. The other sweeps encode columns and `160000 + 1000*v + values_per_thread`. In the first fusion trials through `near`, `v // 4` chooses simultaneous accumulation or bands of 16, 32 or 48. Odd values use streaming loads. `v % 4 < 2` preloads scales. Later sweeps use the selected kernel with the variant field set to zero.

| Sweep | Rounds after warmup | Scope |
| --- | ---: | --- |
| panels13 | 7 | Eight layers, prepared core and separate conversion with 105 WMMA candidates |
| fuse13, phases13 | 9 | Twelve layers, 50 fusion candidates and 24 banded variants |
| near | 13 | Up to 32 BA layers and all 58 KV-A layers near the transitions |
| widths | 16 | Full weight rotations at M=9, 12, 13, 16 over 22 widths |
| guard | 13 | 64 BA layers and full rotations for adjacent KV-A widths |
| exact | 19 | Three replays of a full rotation for every selected width and token count at K=7168 |

## Replay

Run `python dispatch.py --panels` in this directory to validate the archive and regenerate the CSV and tables on CPU. For a fresh run set `vllm` to the checkout with this backend, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory per compiler. The [control patch](panels-control.patch) restores the preceding backend in a separate package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/panels-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/panels.jsonl" --panels
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/fused.jsonl"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/extra.jsonl" --extra
HIP_VISIBLE_DEVICES=0 python check_identity.py --narrow --tiles
HIP_VISIBLE_DEVICES=0 python check_identity.py --panels
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --scales --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs use `python dispatch.py --panels --data "$run041" "$run055" --backend "$backend"`.
