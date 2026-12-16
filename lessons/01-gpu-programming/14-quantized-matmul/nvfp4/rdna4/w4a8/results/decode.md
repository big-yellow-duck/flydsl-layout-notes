# R9700 · Decode and activation tuning

[Next pass with eight-row activation conversion](eight.md)

[Batch and projection tables](decode-tables.md) · [All cases in CSV](gfx1201-vllm-decode.csv) · [Timings and ISA audits](gfx1201-vllm-decode.json.gz) · [Search results](gfx1201-vllm-decode-search.json.gz)

Across 399 layer shapes, the revised selector fuses dynamic per-token FP8 conversion with dot products in 49 cases and with WMMA in nine. The [split-K pass](refined.md) used fused dot in 15 cases. The other 341 shapes retain separate FP8 conversion and WMMA launches. This pass keeps the same repacked weight layout and the same standalone WMMA schedules.

We timed all 399 shapes again on each compiler. The controls are the [draft backend](README.md) and the previous split-K selector. The changed subset contains 62 shapes. Counts use the [measured fused reference](README.md#roofline-definitions), which includes NVFP4 decode and K16 scaling in the register loop. The ideal uses 640 GB/s and 383 dense FP8 TFLOP/s. Neither model includes a fixed dispatch cost.

| FlyDSL | Time vs draft | Time vs previous | Changed vs previous | Median / ideal | Median / fused | ≥85% fused, draft → previous → final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -18.7% | -1.3% | -8.2% | 78.8% | 89.2% | 179 → 260 → 269 |
| 0.5.5 | -18.0% | -1.3% | -8.3% | 78.9% | 89.6% | 198 → 264 → 274 |

At M=1 the full layer reaches 92.3% and 92.4% of the measured fused reference at the median on 0.4.1 and 0.5.5. M=2 reaches 91.5% and 92.1%. At M=64 the medians remain 75.1% and 74.4%. Across all batches 156 and 159 shapes reach 85% of ideal.

For N ≥ 2048 the median reaches 90.2% and 90.4% of the measured fused reference. The two narrowest projections account for 42 and 41 misses across their 42 cases. At M=1, N=96, K=5120 the 85% ideal target would allow 0.53 µs. The [single-wave graph control](launch.json) alone took 2.18 µs per node at the corresponding graph size. For these projections absolute time saved is also useful. The measured fused reference can be exceeded because the model uses a separate register-loop benchmark.

## Remaining gaps

On 0.5.5 the 8192 × 3840 and 5120 × 6144 projections account for 23 cases between 80% and 85% of the measured fused reference. At M=64, 17 of 19 projections are still below 85% on each compiler. The last column shows how many microseconds the median miss would need to save to reach 85%. For each missed case the time budget is the measured fused reference time divided by 0.85.

| N | K | Below 85% on 0.5.5 | From 80% to below 85% | Median saving needed, µs |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 3840 | 13 | 12 | 0.64 |
| 5120 | 6144 | 13 | 11 | 0.67 |
| 6144 | 4096 | 13 | 2 | 1.73 |
| 2048 | 8192 | 16 | 3 | 2.81 |
| 5120 | 2048 | 16 | 1 | 1.99 |
| 576 | 7168 | 21 | 0 | 4.65 |
| 96 | 5120 | 20 | 0 | 3.75 |

## Changes by projection

Times in µs on FlyDSL 0.5.5 include dynamic FP8 conversion and BF16 output. The change uses the median paired ratio. A ratio of the two separately reported medians can differ.

| M | N | K | Draft | Previous | Final | Change | Fused, previous → final |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6144 | 4096 | 30.56 | 28.72 | 25.95 | -9.6% | 78.0% → 86.3% |
| 1 | 8192 | 3840 | 35.05 | 34.21 | 31.52 | -7.9% | 81.9% → 88.9% |
| 2 | 8192 | 3840 | 35.17 | 34.27 | 31.89 | -6.8% | 81.9% → 88.0% |
| 2 | 5120 | 6144 | 36.96 | 34.05 | 32.10 | -5.8% | 82.4% → 87.4% |
| 2 | 4096 | 14336 | 62.52 | 58.82 | 56.73 | -3.5% | 88.9% → 92.2% |
| 3 | 5120 | 2048 | 16.04 | 14.66 | 12.86 | -12.5% | 64.0% → 73.0% |
| 4 | 5120 | 2048 | 16.03 | 14.64 | 13.03 | -10.7% | 64.2% → 72.2% |
| 8 | 5120 | 2048 | 16.01 | 14.66 | 13.16 | -10.3% | 64.8% → 72.2% |
| 16 | 5120 | 2048 | 16.19 | 14.83 | 13.68 | -7.8% | 65.3% → 70.7% |
| 3 | 576 | 7168 | 23.45 | 9.17 | 7.31 | -20.2% | 40.8% → 51.1% |
| 8 | 96 | 5120 | 18.40 | 4.38 | 3.71 | -15.2% | 13.0% → 15.3% |
| 12 | 96 | 5120 | 18.40 | 5.32 | 4.78 | -10.2% | 11.9% → 13.3% |
| 256 | 2048 | 8192 | 90.51 | 85.98 | 76.66 | -10.9% | 71.4% → 80.1% |
| 256 | 5120 | 2048 | 60.15 | 56.27 | 44.90 | -19.8% | 65.0% → 81.5% |
| 256 | 6144 | 4096 | 118.63 | 108.94 | 98.32 | -9.8% | 80.6% → 89.3% |
| 256 | 28672 | 4096 | 494.96 | 453.53 | 444.92 | -1.5% | 94.7% → 96.6% |

## How the dot kernel shares a wave

Each lane starts with 16 consecutive BF16 values. One workgroup reduces the maximum magnitude for a row and converts the row to FP8. Each wave then owns 32 groups of 16 K values. Previously the entire wave worked on one output column at a time. Its lanes jumped between K panels while reading that column.

For full waves with up to 96 outputs the selector keeps one column per workgroup. On larger grids the new layout usually assigns four or eight neighboring lanes to adjacent output columns of one K group. A lane reads the packed FP8 activation words from the lane that originally converted that group. The weights and group scale for adjacent columns now come from the same 64 × 64 panel. Four FP8 dot instructions produce a K16 partial, then the lane applies that group's scale. An XOR reduction combines only lanes that own the same column. One lane per column publishes its result to LDS. One workgroup barrier suffices for the final sum across waves.

For example, an eight-column tile uses eight lanes per group. Lanes 0, 8, 16 and 24 all own column zero. On the first iteration they read activations from lanes 0, 1, 2 and 3. On the next they read lanes 4 through 7. After eight iterations those four lanes cover all 32 K groups. Their XOR distances are 8 and 16. The epilogue applies the tensor multiplier and token scale once.

At N=96, K=5120 the selector uses four columns for M=2–4, eight for M=5–8 and sixteen for M=9–16. At M=12 the 31-round check gave 4.66–4.91 µs with sixteen columns versus 5.23–5.25 µs for the previous selector. A dispatch with exactly 65,536 threads can be unusually slow. In that case the selector doubles the columns per workgroup or falls back to WMMA if the result exceeds sixteen.

Each output tile quantizes its input row. The selector limits repeated work using M, N and K. It requires N divisible by 16 and K divisible by 256. For K divisible by 512, a row fits exactly into whole waves up to K=16384. Larger K would exceed 1024 threads.

### Partial waves

At K=3840 only 240 lanes own K16 groups. Launching them as seven full waves and a partial wave gave incorrect results in the first experiment. The final kernel launches 256 threads. The last sixteen lanes skip the input load and contribute zeros to the maximum and to the dot products. Their weight and scale loads use the first valid group. The shuffle and reduction still execute in complete waves. The selector accounts for all 256 threads when checking the grid size.

For partial waves this path covers K up to 8192. Above N=1024 it runs only at M=1 or 2. At M=3, N=8192, K=3840 a sixteen-column variant saved 1.3% on 0.5.5 but cost 0.5% on 0.4.1. That shape stays on separate conversion and WMMA. The `tail_half13` experiment compared eight BF16 values per lane against two ways of guarding the input. In `tail_cross13` and `tail_cross41` we timed three guarded configurations at 31 different widths and depths. For these trials the second configuration entry encodes both the guard and lane count. Values below ten use eight BF16 inputs per lane. The tens digit 1 means redirect then clear, and 2 means skip invalid loads. The units digit gives the lane count.

## Fused WMMA for K=2048

For M=4–16 and N divisible by 16 starting at 1024, each 256-thread workgroup owns a 16-column tile and all input rows. Its eight waves divide the K axis into K256 slices. A pair of lanes supplies the two K8 halves for one row. Together they compute a local maximum and share it through LDS with the other seven waves. After quantization the lanes hold the FP8 values in the layout needed by WMMA. Each wave decodes sixteen K16 groups. The output lanes sum eight FP32 partials, then apply the token scale and tensor multiplier before BF16 rounding.

The nine catalog cases use the Qwen3 30B-A3B QKV shape. Their geometric mean time fell by 11.5% and 10.0% relative to the split-K selector. Their median measured fused roofline is 72.4% and 72.2%. The [per-path table](decode-tables.md) shows how far this leaves them from the fused reference.

The `wmma_single13` search tested 31 tile and input-width choices. The `wmma_large13` and `wmma_large41` sweeps measured five batch sizes for 46 projections each. In these records the configuration pair gives output columns and BF16 inputs per lane. K=2048 improved at all 12 widths tested from 1024 through 28672 for M=4, 8, 12 and 16 on both compilers. At greater K the extra conversion work on each output tile often outweighed the launch savings. The `tail_compact13` search also tested 213 register schedules across five projections at M=4, 8 and 16. Changes to cache controls and unrolling gave at most about 1% improvement in that screen.

## A repeatable conversion slowdown

For K=2048, 4096 and 8192 the previous quantizer used 256 threads per row. In a sweep around M=256 its isolated graph time jumped to roughly 14–15 µs at M=253 through 256 on both compilers. Doubling the values per thread halves the workgroup size. The 128-thread launch has a similar slowdown at M=509 through 512, so the change is confined to the measured window. These are measured dispatch sizes on gfx1201. The experiments do not establish a hardware cause.

The `fine13` and `fine41` samples cover the boundary. The `widths` runs audit 44 converters per compiler and the `fullwidth` runs compare conversion widths in the layer. The `grid13` sweep varies column groups and K workers over 247 WMMA schedules. Its best gains were around 1%. The `dot` and `ext` runs compare lane layouts. The two entries in each dot configuration give the columns per tile and the number of neighboring lanes processing the same group. In `multi13` the tens digit of the second entry gives the number of rows sharing each weight load. This increased register work with limited gains outside a few four-row cases. The `cross13` sweep adds intermediate output widths and deeper reductions. The suffix 13 means FlyDSL 0.5.5 and 41 means 0.4.1. Negative candidate indices identify the control.

## M=64 with weights in registers

The `right13` sweep tried 180 configurations across eight projections, varying the number of column waves, K depth, unrolling, split-K and weight cache policy. Each wave decoded its weights in registers. The best time on seven projections still favored the current LDS path. At N=16384, K=5120 the first pass gave 98.36 µs with weight registers versus 112.45 µs with LDS.

We checked seven widths and depths in `longer13` and `longer41`, with eight register configurations per projection, 31 measured rounds and eight graph replays per sample. At N=16384, K=5120 the best register candidate on 0.5.5 reduced the median paired time by just 0.70%. The best on 0.4.1 saved 0.26%. At K=3072 on that width, four column waves with K64 stages and two-way unrolling saved 1.60% on 0.5.5 but cost 0.71% on 0.4.1. LDS won at the other five shapes on both compilers. We retained the existing WMMA choices.

## Checks and limitations

Timing used two R9700s with Python 3.13.18, PyTorch 2.13 and ROCm 10.1. Each comparison used three randomized HIP graphs on the same R9700 with identical inputs and a rotation of at least 128 MiB of packed weights. We discarded three rounds and measured 13. Time changes across shapes use geometric means of the per-shape paired ratios. These are per-projection latency measurements. They exclude repacking, W4A4 input rounding and serving. The [catalog](README.md) includes six projections from a pinned checkpoint and 13 synthetic projections.

Outputs were checked on sampled rows and columns against independently unpacked weights and FP32 accumulation using the same FP8 input. The largest relative L2 error was 0.204%. When both paths used standalone WMMA, their outputs matched bit for bit, including the conversion-width changes. Fused dot and fused WMMA can change BF16 rounding through the K reduction order.

Every shape improved over the draft on both compilers. Of the 62 affected shapes, 60 improved over the previous selector on 0.4.1 and all 62 improved on 0.5.5. At M=3, N=16384, K=3072 and M=1, N=96, K=5120 the paired time increased by 0.07% and 0.15% on 0.4.1. One case on 0.4.1 and six on 0.5.5 ran more than 1% slower than the previous selector, all with unchanged schedules and conversion widths. The largest change was 1.44%. In the 62 affected cases on each compiler the count reaching 85% fused rose from 19 to 28. The totals across all 399 are sensitive to timing variation in the remaining 337 shapes.

The main sweep favored sixteen columns for M=5, N=576, K=7168 on both compilers. A separate 31-round check was mixed, at 9.07 versus 9.30 µs on 0.4.1 and 9.62 versus 9.26 µs on 0.5.5. The archive keeps the longer checks under `recheck41` and `recheck13`. The `before_inline` entries preserve the earlier sweep before adding fused WMMA. We reran all 399 shapes per compiler for the final comparison.

An [all-column comparison](check_columns.py) checked all 58 fused shapes on both compilers, with a maximum relative L2 error of 0.1783%. Weight preparation can reuse the original tensor storage, so this check retains a separate copy of the checkpoint weights and scales. The [rounding test](rounding.py) matched the vLLM FP8 bytes and FP32 scales exactly over 144,703,488 BF16 samples per compiler at each of 16, 32 and 64 values per thread.

The vLLM worktree passed 48 focused tests. Another 70 calls checked dynamic full-graph execution, including the two M=8196 row splits. A small Qwen3-4B check used 252 quantized transformer projections and 16 sequences of 256 tokens. Mean token negative log likelihood was 1.577625 with the RDNA 4 backend and 1.570515 with emulation. Next-token accuracy was 68.16% and 68.01% respectively. This sample is too small to establish model-wide quality.

The `--extra` comparison checked 251 further cases per compiler across partial waves and K2048 widths, including N=1040 with a partial final N64 panel. The maximum relative L2 error was 0.182%. An earlier set of 67 dot cases on each compiler covered widths from 16 through 1280 and K up to 16384, including the two-column fallback for 65,536 threads. Maximum relative L2 error was 0.238%.

The ISA checks cover 105 standalone WMMA variants, 34 fused dot variants, one fused WMMA variant and 15 standalone quantizers per compiler. The fused WMMA kernel uses 158 VGPRs and 8768 bytes of LDS. The unchanged standalone WMMA variants reuse the previous audits after verification of source hashes and schedules. All checks showed zero VGPR and SGPR spills, zero private segment bytes and no scratch instructions.

## Reproduce the measurements

For this historical backend, apply [eight-control.patch](eight-control.patch) to a copy of the current `nvfp4/rdna4` directory before running GPU checks. The extra column check now includes additional boundary shapes.

Use `python dispatch.py --decode` in this directory to validate the archived runs and rebuild the tables on CPU. This checks both compilers against the same schedules and verifies the WMMA schedules against the [previous archive](gfx1201-vllm-refined.json.gz).

For new GPU timings, follow the [initial setup](README.md#reproduce). Set `vllm` to the checkout with the current backend, `weights` to the checkpoint directory, and `run` to a fresh absolute output directory. Repeat the following for each FlyDSL version. The first patch restores the split-K selector. The second patch supplies the original WMMA implementation. The draft schedules come from the initial archive.

```bash
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/decode-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
control="$PWD/previous.patch"
(cd "$run/draft" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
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

After both runs, use `python dispatch.py --decode --data "$run041" "$run055" --backend "$backend"`.
