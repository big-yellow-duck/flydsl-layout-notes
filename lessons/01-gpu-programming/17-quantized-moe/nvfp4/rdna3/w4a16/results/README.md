# NVFP4 MoE performance on Radeon 8060S

These measurements predate the schedule merge. See [the current dispatch table](../12-tuned-dispatch/README.md#choose-a-schedule) for the final lesson.

With recorded Qwen4-35B-A3B routes, the [six-way selector](../../../../../../../experiments/nvfp4-moe-rdna3/replay.py) beat the default packed vLLM kernel on **125 of 125 entries**. The median speedup was **3.32×**. Searching vLLM launch settings reduced the gap. Against the fastest tested setting for each of nine inputs, FlyDSL won **9 of 9** with a median **1.59×** speedup.

These results cover one routed layer on `gfx1151`, a 40-CU RDNA 3.5 GPU with 32-lane waves. The shape is `H = 2048`, `I = 512`, 256 experts and eight routes per token. The [recordings](../../../../../../../experiments/qwen4-bf16-comparison/routing/README.md) supply real expert IDs and FP32 coefficients from coding, GSM8K and general requests to an INT4 model. The NVFP4 weights and BF16 hidden states are seeded tensors. This experiment measures compute for the recorded routes. It cannot predict model quality or serving throughput.

[Run the benchmark](../../../../../../../experiments/nvfp4-moe-rdna3/README.md) · [Every replay](../../../../../../../experiments/nvfp4-moe-rdna3/results/replays.csv) · [Lesson comparisons](../../../../../../../experiments/nvfp4-moe-rdna3/results/promotions.csv) · [Profiler counters](../../../../../../../experiments/nvfp4-moe-rdna3/results/counters.csv)

## Prefill update after integrated dispatch

The original version of lesson 12 kept the six selection ranges and changed how MEDIUM and LONG divide work. In [a separate comparison against lesson 11](../../../../../../../experiments/nvfp4-moe-workgroups/README.md), it reduced latency on all 42 recorded prefill and mixed inputs above 512 tokens and five synthetic inputs. The median per-case saving was 6.74%. The earlier tables below still refer to the original branch lessons and replay policy.

## What is timed?

Start with the checkpoint bytes, scales, BF16 hidden states and router outputs already on the GPU. Time complete graph replays through the BF16 output. That includes grouping where used, palette construction, both projections, SiLU and multiply, weighting and slot reduction. The weights stay packed until the kernel needs them. Capture, warmup, allocation, input updates, validation and router scoring are outside the interval.

The matched W4A16 baseline calls vLLM's Triton NVFP4 emulation projection kernel twice and includes alignment, activation and reduction. The adapter keeps the activations in BF16. The full emulation class also simulates activation quantization. A second baseline runs vLLM's BF16 `TritonExperts` with pre-expanded weights. The BF16 path uses more weight storage and pays no unpacking cost in the measurement.

All three ran together in the same native ROCm environment with FlyDSL 0.5.5, Triton 3.8.0 and [vLLM 591087e9](https://github.com/big-yellow-duck/vllm/tree/591087e9addd6ab73c4d4f2caf384af4c21b3f33). Default means the fallback tile configuration returned for this shape on this GPU. Each number below is a median over 12 interleaved rounds. For small inputs the graph cycles across copies at distinct addresses to visit at least 64 MiB of packed weights and block scales. Times are per call.

![Graph time in milliseconds for all 125 recorded calls, by token count and backend](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/results/latency.svg)

## Which lesson runs?

The [integrated launcher](../11-integrated-dispatch/README.md) uses these schedules for the recorded Qwen4 shape. See the [other measured shapes](../11-integrated-dispatch/README.md#shape-specific-limits-on-gfx1151) for different cutoffs. The numbers below come from the original specialist runs. [Separate paired replays](../../../../../../../experiments/moe-integrated-dispatch/README.md) check for changes introduced by integration.

`T` counts tokens before top-k expansion. Choose a shape once before capture. Inside a graph, the GPU reads each invocation's IDs. The two tiny paths work directly from slots. Sorted paths construct workgroups from live counts. In [common down](../decode/batched/09-common-down/README.md), an expert with one to four routes gets a four-row dot product for gate/up. Five or more routes use 16-row WMMA tiles. Workgroups keep their own fixed wave layout.

| T | Selected lesson | Entries | Min speedup | Median | Max |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1–3 | [decode/small/07 · Direct routes](../../../../../../../experiments/nvfp4-moe-rdna3/archive/direct.py) | 10 | 3.33× | 3.49× | 3.83× |
| 4–12 | [decode/small/08 · Column strips](../decode/small/08-column-strips/README.md) | 23 | 2.99× | 3.12× | 3.26× |
| 13–128 | [decode/batched/07 · Buffer down](../decode/batched/07-buffer-down/README.md) | 44 | 2.13× | 2.74× | 5.15× |
| 129–512 | [decode/batched/09 · Common down](../decode/batched/09-common-down/README.md) | 6 | 4.11× | 4.23× | 4.57× |
| 513–1,536 | [prefil/medium/06 · Buffer loads](../../../../../../../experiments/nvfp4-moe-rdna3/archive/medium.py) | 9 | 4.18× | 4.80× | 5.21× |
| 1,537+ | [prefil/10 · Down tails](../prefil/10-down-tails/README.md) | 33 | 2.95× | 3.39× | 3.92× |

The table uses the packed vLLM time divided by the selected FlyDSL time for each entry. The 45 `queue1`, 27 `small` and 53 `int4` examples count equally. They span 1–8,044 tokens. Two `int4` entries at two tokens have the same fixture hash, leaving 124 distinct files. Some recordings also guided tuning. These ratios describe this sample with equal weighting, independent of production request frequencies.

The boundaries interpolate between measured cases. For instance, in the archived `p10fbridge` comparison, medium prefill took 5,786 µs against 6,176 µs at 1,324 tokens. At 1,827 tokens the longer path won at 7,097 µs against 7,358 µs. The transition also depends on routing. For two five-token inputs in `s8cross`, column strips won one and direct routes won the other. The selector deliberately has no CPU readback to decide between them.

### Examples from the first queue

Each active expert receives at least one route. Peak is the largest route count for any one expert. All times are in µs. The last column compares the packed paths.

| Recording | T | Active | Peak | FlyDSL | vLLM packed | vLLM BF16 | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode-m1-p50` | 1 | 8 | 1 | 76.8 | 287.5 | 925.2 | 3.74× |
| `decode-m4-p95` | 4 | 28 | 3 | 239.3 | 761.5 | 1,992.5 | 3.18× |
| `decode-m16-p50` | 16 | 77 | 5 | 659.9 | 1,834.0 | 3,652.9 | 2.78× |
| `decode-m32-p95` | 32 | 129 | 10 | 1,106.1 | 2,813.9 | 5,624.0 | 2.54× |
| `decode-m64-p50` | 64 | 170 | 14 | 1,583.9 | 6,233.6 | 7,264.4 | 3.94× |
| `decode-m64-initial-p95` | 64 | 163 | 28 | 1,533.3 | 5,966.8 | 6,994.2 | 3.89× |
| `mixed-129-512-p50` | 316 | 203 | 130 | 2,731.1 | 11,497.2 | 10,504.8 | 4.21× |
| `mixed-513-1023-p95` | 632 | 222 | 517 | 4,155.2 | 21,654.4 | 12,397.8 | 5.21× |
| `mixed-1024-2048-p50` | 1,224 | 232 | 743 | 5,297.0 | 23,689.5 | 13,415.1 | 4.47× |
| `prefill-4097-8192-p50` | 8,027 | 251 | 2,884 | 22,215.8 | 65,467.5 | 29,266.5 | 2.95× |
| `prefill-4097-8192-p95` | 8,027 | 243 | 5,294 | 20,486.6 | 61,488.4 | 28,237.1 | 3.00× |

The closest packed comparison across all three manifests was `int4/prefill-1-128-p95` with 31 tokens and 60 active experts. It took 669.0 µs against 1,423.4 µs (2.13×). Against the expanded BF16 path the range across 125 entries was 1.32–12.04× with a median of 4.68×. FlyDSL won all 12 paired rounds against each baseline on every entry.

### Change the routes without recapturing

A separate [changing-input test](../../../../../../../experiments/nvfp4-moe-rdna3/changing.py) captured one graph per implementation at 64 tokens. Across 372 recordings, between 21 and 208 experts received work and the hottest expert saw 7–64 routes. Each pass shuffled the recordings. The three implementations ran in all six orders twice per recording. Every output was checked after the timed replay.

The median time for a complete pass was **583.1 ms** for FlyDSL, **2,167.4 ms** for packed vLLM and **2,696.0 ms** for dense BF16. The ratio of the packed pass medians was **3.72×**. Individual recording ratios ranged from 1.47× to 4.02×. FlyDSL won all 372 comparisons.

### Does skew justify another schedule at 64 tokens?

The [three-schedule comparison](../../../../../../../experiments/nvfp4-moe-rdna3/results/choices.csv) repeats these 372 calls in the course environment with FlyDSL 0.4.1. It keeps the original routing and changes which standalone kernel handles it. The selected four-row gate had the fastest median on **368 of 372** recordings. The four exceptions all came from step 1, with just 21, 35, 36 or 52 experts receiving the 512 routes.

![Graph time by number of active experts for three schedules at 64 tokens](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/results/choices.svg)

| Schedule | Median time per 372 calls | Median on the 21-expert case |
| --- | ---: | ---: |
| [Four-row gate, 16-row down](../decode/batched/07-buffer-down/README.md) | 574.8 ms | 642.3 µs |
| [Counted gate, common down](../decode/batched/09-common-down/README.md) | 657.2 ms | 540.3 µs |
| [32-row WMMA](../../../../../../../experiments/nvfp4-moe-rdna3/archive/medium.py) | 792.2 ms | 539.7 µs |

The counted gate beat the selected kernel in all 12 paired rounds on each of the four exceptions. On the 21-expert call, the two alternatives split their head-to-head rounds 6–6. For the other 368 calls the four-row gate already had the lowest median.

Adding up each call's median gives 574,528.2 µs for the selected path. Even picking the lowest median separately for every recording would save only 223.8 µs in total, or **0.039%**. A switch that added 0.61 µs per call would consume the entire saving. The selector therefore keeps one schedule for this shape. A workload dominated by heavily repeated first steps could justify a different choice.

## How much does tuning vLLM change the result?

The [tile sweep](../../../../../../../experiments/nvfp4-moe-rdna3/tiles.py) reruns both packed paths. It varies the exposed M, N and K tile sizes, number of warps, scale loads and M grouping for the same vLLM source. Both projections share a configuration. Each row gives the best median over the tested settings including the default. `w` counts warps, `c1` enables compact scale loads and `g` is M grouping, which defaults to 1. Both timing columns for vLLM and the FlyDSL time come from this sweep, in µs.

| T | Timed settings | Fastest vLLM | Default | Best vLLM | FlyDSL | Best / FlyDSL | Wins |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 43 | `16x16x128w1c1g1` | 289.0 | 219.6 | 78.0 | 2.81× | 12/12 |
| 4 | 43 | `16x16x128w1c1g1` | 746.2 | 559.6 | 237.3 | 2.36× | 12/12 |
| 16 | 43 | `16x16x128w1c1g1` | 1,693.3 | 1,252.9 | 658.8 | 1.90× | 12/12 |
| 64 | 43 | `16x16x128w1c1g1` | 6,154.7 | 2,652.0 | 1,566.2 | 1.69× | 12/12 |
| 316 | 61 | `16x32x128w2c1g1` | 11,420.5 | 4,472.4 | 2,816.8 | 1.59× | 12/12 |
| 632 | 61 | `32x64x128w4c1` | 21,087.8 | 6,127.7 | 3,942.8 | 1.55× | 12/12 |
| 1,224 | 56 | `64x64x64w4c1` | 22,020.8 | 8,161.0 | 5,291.6 | 1.54× | 12/12 |
| 4,379 | 56 | `64x64x64w4c1` | 37,770.0 | 17,598.6 | 11,627.3 | 1.51× | 12/12 |
| 8,027 | 56 | `64x64x64w4c1` | 57,600.8 | 29,422.2 | 19,241.3 | 1.53× | 12/12 |

The advantage was 1.51–2.81×. This is a bounded search on nine inputs. Other tile choices, separately tuned projections and different GPUs can change the comparison. The [raw sweep](../../../../../../../experiments/nvfp4-moe-rdna3/results/tiles.json.gz) records launch parameters, resource rejections and paired samples.

## How close is this to the hardware?

![Unique weight bytes and useful projection work relative to measured streaming and BF16 controls](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/results/throughput.svg)

The [controls](../../../../../../../experiments/nvfp4-moe-rdna3/results/controls.json) measure a 256 MiB streaming read and dense BF16 matrix multiplication on the same device. Compare useful work over **the entire routed graph** with each control.

| Useful work | Best observed call | Control | Ratio |
| --- | --- | ---: | ---: |
| One packed copy per active expert | 217.53 GB/s at 9 tokens and 66 active experts | 248.96 GB/s | 87.4% |
| Gate, up and down matmuls | 21.29 TFLOP/s at 7,856 tokens and 230 active experts | 32.60 TFLOP/s | 65.3% |

An active expert contributes `3 × 2048 × 512 × 9/16 = 1,769,472` unique packed weight and block-scale bytes. For `T` tokens, the useful projection work is `6 × T × 8 × 2048 × 512` floating-point operations. The two peaks occur on different inputs. This accounting excludes repeated reads, padding, activation traffic and unpacking instructions. It cannot measure physical DRAM traffic or establish an architectural limit.

Small batches have few rows over which to reuse a weight. Their strongest rates approach the streaming reference. Long prompts reuse weights, but also need scale lookups, synchronization, partly occupied tiles and reduction. The gap to dense BF16 throughput leaves room for further optimization.

### How much of a tile does real routing use?

The [row calculation](../../../../../../../experiments/nvfp4-moe-rdna3/audit.py) replays the tile rules on the actual expert counts. A row slot counts a row of dot products or matrix instructions, even when the store is masked. Let `R = 8T` be the number of routes and let `G` and `D` be the gate/up and down row slots. The fraction of useful matmul work is `3R / (2G + D)` because gate and up each multiply the same number of elements as down.

| First queue, p50 | Routes | Gate/up slots | Down slots | Useful fraction | Panel visits per active expert |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 tokens | 512 | 852 | 2,720 | 34.7% | 1.17 |
| 316 tokens | 2,528 | 3,500 | 4,640 | 65.2% | 1.43 |
| 1,224 tokens | 9,792 | 14,784 | 14,784 | 66.2% | 1.99 |
| 8,027 tokens | 64,216 | 70,464 | 68,256 | 92.1% | 3.63 |

For 64 tokens, 170 experts own 512 routes. The largest receives only 14. The gate uses 213 four-row tiles, while down uses 170 full 16-row instruction tiles. Even with only 34.7% useful rows, the full call processes 189.9 GB/s of unique weights. A smaller tile must save enough arithmetic to pay for any extra weight visits.

For 8,027 tokens the gate reads a weight panel once per 96 rows and can skip the arithmetic for an empty 48-row half. Down reads once per 64 rows and can shrink the final tile to 32. The 800 gate tiles and 1,133 down tiles amount to `(2 × 800 + 1,133) / (3 × 251) = 3.63` visits per active expert, averaged over the three matrices. These are logical panel visits. Caching can make the GPU fetch count quite different.

## What the profiler changed

These are medians from separate `rocprofv3` passes over warmed dispatches. The run names in [counters.csv](../../../../../../../experiments/nvfp4-moe-rdna3/results/counters.csv) identify the source of each observation. Summed wave cycles add the cycles of concurrent waves. Only the uninstrumented paired graph timings determine whether a lesson stays.

* **Remove duplicate packed reads.** In the [original versions of 01–03](../../../../../../../experiments/nvfp4-moe-rdna3/results/palette-trials.tar.xz) and unchanged 04, 64-token gate/up `FETCH_SIZE` in `mainpro` fell from 4,958 to 2,033 to 1,268 to 340 MiB across lessons 01–04. The wider load in 02 came with 256 VGPRs and a scratch field of 224. Building expert palettes dropped those to 128 and zero in 03. [Half-wave loads](../04-half-wave-loads/README.md) then gave paired lanes disjoint reads.
* **Give different experts different work.** On 316 tokens in `m8pro`, gate/up dropped from 468.79 million instructions to 85.13 million for WMMA plus 57.31 million for the short dot grids. The split increased fetches. The separate down grids still needed 85.33 million instructions. [Combining down](../decode/batched/09-common-down/README.md) in `m9pro` cut that to 76.43 million and removed a dispatch.
* **Share decoded weights.** On 8,027 tokens in `p6lds`, sharing the decoded tile in LDS reduced gate/up vector ALU instructions from 918.55 to 325.02 million. Later, 96-row gate tiles in `p8pro` brought total instructions from 469.78 to 384.71 million while fetches rose from 1,075 to 1,211 MiB. Skipping private work on empty wave rows in `p9pro` lowered summed gate wave cycles from 7.33 to 6.99 billion.
* **Keep cooperation on short tails.** In `p10finalpro`, the [short down tile](../prefil/10-down-tails/README.md) needed 152 VGPRs and 13,824 bytes of LDS versus 208 and 18,432 for the main tile. Down went from 412.21 million instructions to 376.35 million plus 31.26 million, with more fetches. A single-wave alternative had lost on the second 8,027-token trace. The retained four-wave version improved all five declared long prompts.

## What did the palette change?

The [paired comparison](../../../../../../../experiments/nvfp4-moe-rdna3/results/palette.csv) times each revised lesson against its previous implementation on the same 12 traces. Each trace contributes one latency reduction, computed as `100 × (1 − new median / old median)`. All three revisions won 144 of 144 paired rounds each. Times in the last two columns are µs for `d64`, with 170 active experts.

| Lesson | Change | Median saving | Range | Before | After |
| --- | --- | ---: | ---: | ---: | ---: |
| 01 | Expert palettes and K32 loads | **45.29%** | 36.30–48.45% | 13,665.1 | 7,569.3 |
| 02 | Expert palettes, K64 gate/up and K32 down | **15.91%** | 10.41–55.83% | 5,162.9 | 4,391.5 |
| 03 | Share gate/up bytes between lanes, keep the palette | **17.69%** | 5.96–51.02% | 3,999.4 | 3,423.1 |

To hold load widths fixed, compare `old02` and `old03` in the [same run](../../../../../../../experiments/nvfp4-moe-rdna3/results/lessonsA.json). Switching from register lookup to the prepared palette saved a median **22.22%** across traces. At 632 tokens it was 0.56% slower with six wins in 12 rounds. The revised load widths matter. Both revised lessons beat their old versions there.

[Format 06](../../format/06-route-palettes/README.md) prepares one bank per route for a projection. The common lessons use two banks per expert across the two projections, costing 2 MiB at E = 256. Every timed call rebuilds them. Lesson 04, the specialist paths and integrated dispatch already used this lookup. Their code is unchanged.

The [40-round check](../../../../../../../experiments/nvfp4-moe-rdna3/results/long-windows.json) compares 02, 03 (trial name `hw82`) and 04. On the two 8,027-token traces, 04 beat 03 by only 0.93% and 0.49% in latency, with 24 and 31 wins. Treat that small difference as sensitive to clocks and routing. The specialist below gives a much larger gain on those prompts.

## How much did the whole progression gain?

The [direct comparison](../../../../../../../experiments/nvfp4-moe-rdna3/results/progression.csv) runs [01 · Routed WMMA](../01-routed-wmma/README.md), [04 · Half-wave loads](../04-half-wave-loads/README.md) and the selected specialist together. On the 12 original inputs, the specialist beat both predecessors in every paired round. The median speedup was **4.59× over 01** and **1.37× over 04**. The examples below cover all six paths. Times are in µs using the course environment.

| Case | Tokens | 01 | 04 | Selected | 01 / selected | 04 / selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `d1` | 1 | 431.4 | 211.3 | 76.3 | 5.66× | 2.77× |
| `d4` | 4 | 1,621.3 | 547.8 | 243.0 | 6.67× | 2.25× |
| `d64` | 64 | 7,369.0 | 1,983.2 | 1,518.3 | 4.85× | 1.31× |
| `m316` | 316 | 9,071.6 | 2,922.7 | 2,694.4 | 3.37× | 1.08× |
| `m1224` | 1,224 | 12,181.2 | 5,401.4 | 4,848.6 | 2.51× | 1.11× |
| `p8k` | 8,027 | 40,961.9 | 27,027.5 | 16,562.8 | 2.47× | 1.63× |

## Which steps earned a lesson?

The [course environment](../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23) pins FlyDSL 0.4.1. Each row compares the candidate against its predecessor in that environment, on the same inputs, after correctness checks. A win requires a lower median and a strict majority of paired rounds on **each** declared case. The closest column gives the fewest wins on any one case. Compare ratios within each run. Absolute times from the native vLLM environment above come from a separate build and measurement.

| Lesson | Compared with | Cases | Speedup range | Closest |
| --- | --- | ---: | ---: | ---: |
| [02 · Wide loads](../02-wide-loads/README.md) | `01` | 12 | 1.346–1.724× | 12/12 |
| [03 · Expert palettes](../03-expert-palettes/README.md) | `02` | 12 | 1.058–1.345× | 12/12 |
| [04 · Half wave loads](../04-half-wave-loads/README.md) | `03` | 12 | 1.025–1.716× | 10/12 |
| [decode/05 · Packed dots](../decode/05-packed-dots/README.md) | `04` | 7 | 1.030–2.207× | 20/20 |
| [decode/small/06 · Live palettes](../decode/small/06-live-palettes/README.md) | `decode/05` | 5 | 1.024–1.118× | 18/20 |
| [decode/small/07 · Direct routes](../../../../../../../experiments/nvfp4-moe-rdna3/archive/direct.py) | `decode/small/06` | 6 | 1.023–1.102× | 24/24 |
| [decode/small/08 · Column strips](../decode/small/08-column-strips/README.md) | `decode/small/07` | 7 | 1.014–1.219× | 28/28 |
| [decode/batched/06 · Projection tiles](../decode/batched/06-projection-tiles/README.md) | `decode/05` | 4 | 1.040–1.118× | 20/20 |
| [decode/batched/07 · Buffer down](../decode/batched/07-buffer-down/README.md) | `decode/batched/06` | 5 | 1.021–1.024× | 30/32 |
| [decode/batched/08 · Counted experts](../decode/batched/08-counted-experts/README.md) | `decode/batched/07` | 6 | 1.062–1.247× | 24/24 |
| [decode/batched/09 · Common down](../decode/batched/09-common-down/README.md) | `decode/batched/08` | 6 | 1.020–1.057× | 21/24 |
| [prefil/05 · Row reuse](../prefil/05-row-reuse/README.md) | `04` | 4 | 1.021–1.313× | 11/14 |
| [prefil/medium/06 · Buffer loads](../../../../../../../experiments/nvfp4-moe-rdna3/archive/medium.py) | `prefil/05` | 6 | 1.030–1.051× | 23/24 |
| [prefil/06 · Shared stage](../prefil/06-shared-stage/README.md) | `prefil/05` | 5 | 1.104–1.204× | 14/14 |
| [prefil/07 · Buffer stage](../prefil/07-buffer-stage/README.md) | `prefil/06` | 5 | 1.005–1.019× | 29/40 |
| [prefil/08 · Gate rows](../prefil/08-gate-rows/README.md) | `prefil/07` | 5 | 1.034–1.065× | 27/28 |
| [prefil/09 · Active waves](../prefil/09-active-waves/README.md) | `prefil/08` | 5 | 1.003–1.023× | 23/32 |
| [prefil/10 · Down tails](../prefil/10-down-tails/README.md) | `prefil/09` | 5 | 1.015–1.029× | 30/40 |

The narrowest gains are small enough to be sensitive to compiler versions and clocks. The [117 paired cases](../../../../../../../experiments/nvfp4-moe-rdna3/results/promotions.csv) include the token counts, expert counts, medians and win counts. The [experiment archive](../../../../../../../experiments/nvfp4-moe-rdna3/README.md#inspect-the-evidence) retains failed attempts, individual samples and alternative schedules.

## Verify a change

The [correctness checks](../../../../../../../experiments/nvfp4-moe-rdna3/check.py) exercised the original 19 optimization-track solutions and the integrated solution, their unfinished starters and their temporarily completed practices as isolated files. The [saved validation](../../../../../../../experiments/nvfp4-moe-rdna3/results/validation.json) covers six shapes per original lesson and nine for integrated dispatch, with five input states per graph. These include all-invalid IDs, duplicate expert choices, severe skew, changing weights, nonzero storage offsets, short K tiles and both signs of every finite E4M3FN scale. The checker verifies tile coverage, intermediate activations, weighted contributions and the final result against independent PyTorch calculations.

For the full-size replays, each element must satisfy `abs(error) ≤ 0.008 + 0.018 × abs(reference)`. The largest absolute deviation for the selected kernels over the three fixed manifests was 0.015625. The small worked example in each lesson is checked exactly.

[First lesson](../01-routed-wmma/README.md) · [Decode](../decode/README.md) · [Prefill](../prefil/README.md) · [W4A16](../README.md) · [Reproduce and audit](../../../../../../../experiments/nvfp4-moe-rdna3/README.md)
