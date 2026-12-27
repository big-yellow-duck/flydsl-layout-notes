# Scheduling recorded Qwen4 expert batches on gfx1151

[Lesson 08](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/README.md) takes the router's top-8 choices as given. It balances work at the **workgroup** level. A worker can serve several experts in a single launch. All waves of a worker stay together, so they keep the same shared activation and WMMA layout as [lesson 07](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/README.md).

**At M = 64 the new schedule won all 24 rounds with [routing changed before every replay](#one-capture-with-changing-inputs).** On the AMD Radeon 8060S, a pass over 372 recorded inputs took 2.131 s for 08, 2.185 s for 07 and 2.663 s for vLLM Triton. The speedups were **1.025×** and **1.250×**, respectively. These timings cover the routed BF16 expert computation with recorded expert IDs and coefficients and seeded BF16 matrices.

In a separate comparison on FlyDSL 0.5.5 with one recorded call per layer at M = 64, the new schedule won 40/40 calls against each baseline. Median graph times across those calls were 5.855 ms for 08, 6.012 ms for 07 and 7.350 ms for Triton. Geometric mean speedups were 1.025× and 1.248×, respectively.

The final test used 80 new steps selected without looking at their routing or latency. It covered every available token count through 128 once. The schedule won **80/80** against 07 and **80/80** against Triton, with geometric means of 1.029× and 1.388×. The [interactive explorer](#reproduce) shows the 40 M = 64 calls, their 256 expert counts and the assignments for any selected expert.

[Assignment explorer](../../qwen4-bf16-comparison/counted-decode.html) · [Routing study](../../qwen4-bf16-comparison/routing/README.md) · [Per-call results](results/comparisons.csv) · [Raw graph timings](results/routes.json.gz) · [40-call graphs](results/steps.json.gz) · [Profiler counters](results/counters.csv) · [Earlier experiments](results/screens.tar.xz)

## Which experts get a worker?

For example, take a 64-token invocation. It has 512 routed rows across 256 experts. If one expert gets 21 rows, it contributes two batches of sizes 16 and 5. A second expert with four rows contributes one batch. An empty expert contributes none. The GPU builds this list anew on every graph replay. The task numbers are ordered by expert and batch. Atomic increments can change the order of rows within an expert. Each output goes to its original token and slot before reduction.

At this size, 170 batches give `ceil(170 / 2) + 6 = 91` participating workgroups. Workers 0–78 take two tasks each. Workers 79–90 take one. Worker 2 takes tasks 2 and 93, potentially from different experts. The rest of the 320 launched groups skip the projections. Each worker has two wave32s. One computes gate and up. Both read the shared activation for down. The policy uses no category labels, host decisions on expert counts, or dedicated scheduler wave.

For 141–184 batches the GPU uses the two-pass rule above. Other counts use one worker per batch with the default cap. The kernel also staggers the start of the first task for large matrices. This is an empirical schedule for this GPU. Its additional preparation and any waits are included in the timings. The [lesson](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/README.md) shows the exact code and the separate local specialization for small expert sets.

![Distribution of live 16-row batches for the 44,520 M = 64 calls. The 141–184 range covers 90% of calls.](../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/distribution.svg)

The [full histogram](results/histogram.csv) covers 463,640 layer calls with M ≤ 128 from the first queue. At M = 64 the median was 171 batches, with a 5th–95th percentile range of 155–188. Exactly 40,053 of 44,520 calls would use two passes. Across all eligible M this fraction is 11.2% by call count and 58.1% by input rows. The many one-token steps account for much of that difference. These are counts from the trace, independent of timing.

**How much imbalance is there to fix?** At M = 64 the busiest expert needed one batch on 34,547 calls (77.6%), two on 9,807, three on 118 and four on 48. Each token selects distinct experts, so no expert can receive more than 64 rows. Lesson 07 already assigns up to eight different stripes to each expert. No stripe needed a second batch on these inputs.

The main opportunity is the cost of finding work and how the GPU starts it. On average only 170.7 of 2,048 workgroups in 07 have a projection to compute. The other 91.7% still scan the routing IDs. Lesson 08 builds the list once and starts the same 170.7 batches across 100.3 participating groups on average. The other groups in the 320-group grid read the total and skip the projections. These counts describe task assignment. They do not measure simultaneous residency or time spent idle.

### Did both waves take the assigned batch?

A separate [instrumented replay](worker_probe.py) checked all 372 M = 64 fixtures in one captured graph that reads new IDs and coefficients on each replay. Lane 0 in each wave recorded its workgroup ID and incremented its visit count for each task. We checked 62,404 tasks, 124,808 wave visits and every unused entry in the buffer. Both waves always reported the predicted worker, with one visit per wave. All outputs matched the original kernel bit for bit.

The [observations](results/workers.json.gz) drive the interactive view. The extra columns, stores and atomic counters exist only in this correctness probe. The timed kernels and the original three-field work list do not contain them.

## What ran

- AMD Radeon 8060S, native `gfx1151`, PyTorch `2.13.0+rocm10.1.0`, HIP `7.16.26385`. The course environment has FlyDSL 0.4.1. The vLLM environment has FlyDSL 0.5.5, vLLM `0.35.0+rocm101` and Triton `3.8.0+git669b31ac.rocm10.1.0`. Both load the same two FlyDSL sources.
- Each trace row holds one layer's chosen Int32 IDs and FP32 coefficients. Qwen4-35B-A3B selected 8 of 256 experts per token. The primary queue mixed 59 HumanEval coding prompts, 58 GSM8K math problems and 59 Dolly instructions, with up to 64 requests active. The smaller batches come from separate runs. The trace spans reasoning and final answers. No prompts, generated text or model matrices are in the fixtures.
- The trace used the [original BF16 router](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and [Intel INT4 routed weights](https://huggingface.co/intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound/blob/98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d/README.md) expanded to BF16. Quantization can affect later layers' routing. We replay the saved IDs and coefficients exactly with **seeded BF16** hidden states and BF16 matrices of shape `[256, 1024, 2048]` and `[256, 2048, 512]`. These are kernel benchmarks with real routing.
- Each graph starts with those same five tensors and ends with the reduced BF16 output. List preparation, start delays, both projections, activation, route weighting, scatter and reduction all count. Allocation, warmup, compilation, capture, profiler collection and reference checks are outside timing. A synchronized host clock includes graph submission and completion. The fixed-input runs alternate seeded permutations with their reverse. The router, shared expert, communication, attention and remaining model work are outside this comparison.
- A case passes with a lower median **and** more than half the paired rounds faster. Every call is checked against a PyTorch reference with `atol=0.008, rtol=0.018`. The harness overwrites routing storage after capture and verifies both the changed and restored result. The direct vLLM comparison calls [`TritonExperts.apply`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/experts/triton_moe.py) with its own preallocated workspaces. vLLM selected its default BF16 settings on this device.

## Single-call graph timings

Each row uses its own interleaved baseline. Ratios are geometric means of per-case baseline median divided by candidate median. Averages weight each tested call equally. They should not be read as request-weighted latency.

| Recorded fixtures | FlyDSL | Baseline | Cases won | Paired rounds won | Replays per round | Speedup |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| First queue, M ≤ 128 | 0.4.1 | 07 | 37/37 | 983/999 | 5 | 1.0316× |
| Small batches | 0.4.1 | 07 | 23/23 | 614/621 | 5 | 1.0332× |
| Early tuning | 0.4.1 | 07 | 40/40 | 1,320/1,320 | 5 | 1.0262× |
| Earlier test reused in tuning | 0.4.1 | 07 | 40/40 | 1,320/1,320 | 5 | 1.0260× |
| Sweep of 45–208 live batches | 0.4.1 | 07 | 42/42 | 1,025/1,050 | 4 | 1.0265× |
| M = 64 validation | 0.4.1 | 07 | 120/120 | 3,956/3,960 | 5 | 1.0254× |
| M = 64 replication | 0.4.1 | 07 | 80/80 | 2,637/2,640 | 5 | 1.0257× |
| First queue, M ≤ 128 | 0.5.5 | 07 | 37/37 | 836/851 | 4 | 1.0318× |
| First queue, M ≤ 128 | 0.5.5 | Triton | 37/37 | 851/851 | 4 | 1.4870× |
| Small batches | 0.5.5 | 07 | 23/23 | 509/529 | 4 | 1.0307× |
| Small batches | 0.5.5 | Triton | 23/23 | 529/529 | 4 | 1.5745× |
| M = 64, one per layer | 0.5.5 | 07 | 40/40 | 991/1,000 | 4 | 1.0249× |
| M = 64, one per layer | 0.5.5 | Triton | 40/40 | 1,000/1,000 | 4 | 1.2481× |
| New steps across M | 0.5.5 | 07 | 80/80 | 2,466/2,480 | 5 | 1.0294× |
| New steps across M | 0.5.5 | Triton | 80/80 | 2,480/2,480 | 5 | 1.3875× |

There are 502 distinct layer calls. The two compiler environments share 60 inputs. On `decode-m64-p50` the 512 routes touched 170 experts, the busiest with 14 rows. Graph medians were 5.768 ms for 08, 5.979 ms for 07 and 7.301 ms for Triton.

| Software | Baseline | Cases won | Paired rounds won | Geometric mean | Smallest speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| FlyDSL 0.4.1 | 07 | 382/382 | 11,855/11,910 | 1.0268× | 1.0064× |
| FlyDSL 0.5.5 | 07 | 180/180 | 4,802/4,860 | 1.0291× | 1.0051× |
| FlyDSL 0.5.5 | Triton | 180/180 | 4,860/4,860 | 1.3971× | 1.2269× |

The closest of the 180 direct comparisons with 07 was a 32-token call, with 17 wins in 23 rounds. The smallest gains are close enough that they may vary with power limits or other activity on the GPU.

The 200 validation and replication calls cover each layer five times. They gave 1.0255× versus 07 with 6,593/6,600 rounds won. We reused those inputs during tuning, including the trace that exposed a loss at 179 batches. The 40 M = 64 comparisons use another set of steps. Each uses the actual routing of one layer in a different step. All three implementations agreed bit for bit on the 180 calls timed together.

Only the 80-call `audit` set was reserved until the final stride was chosen. It draws one unused step at each M from 1–64 and at 16 mixed sizes from 91–128, with two calls per layer. It samples the same request population, so the result does not establish performance on different weights, hardware or workloads.

## One capture with changing inputs

The [changing-input benchmark](changing.py) captured each implementation once at M = 64. It reused the 372 recorded calls at this shape in a fixed shuffled order. It copied fresh seeded activations and the recorded IDs and coefficients into the same buffers, then ran one replay of each graph. A synchronized host clock measured each replay individually. Copies, output poisoning and correctness checks were outside the timer.

All three graphs read the same data. Their order rotated after every input. Every six rounds each input saw all six permutations. One paired measurement is the sum of 372 individual graph times per implementation. Each pass includes 315 calls using the two-pass rule and 57 using one pass, spanning 45–208 live batches. This is a stress test of graph reuse on the recorded fixtures. The sequence differs from the order and frequency of the original queue.

| Routed experts at M = 64 | Median total over 372 calls | Total / 372 | Speedup of 08 | Faster rounds for 08 |
| --- | ---: | ---: | ---: | ---: |
| 07 | 2,184.547 ms | 5.872 ms | 1.0251× | 24/24 |
| 08 | 2,131.103 ms | 5.729 ms | 1.0000× | — |
| vLLM Triton | 2,663.123 ms | 7.159 ms | 1.2496× | 24/24 |

The schedule switched between one and two passes 99 times within the sequence. [Every input](results/changing.csv) also passed individually against both baselines. Lesson 08 won 8,683/8,928 paired replays against 07 and 8,928/8,928 against Triton. The smallest speedup over 07 was 1.0049× on layer 20, step 476, with 183 batches and 18/24 wins.

Across all 24 rounds the total speedup over 07 ranged from 1.0237× to 1.0265×. Summing the 315 two-pass calls separately within each round gave 1.0265× over 07 by the ratio of median totals. The other 57 calls gave 1.0157×. Those two groups have different routing. The [controlled comparisons](#what-earned-the-improvement) below vary the schedule for the same inputs.

Before timing, each implementation matched the PyTorch reference to within 0.0078125 absolute error on every input. All 26,784 timed outputs matched the common BF16 result bit for bit after replay. The [raw nanosecond samples](results/changing.json.gz) include the fixture order, source hashes and six execution orders. `verify.py` reconstructs the per-call comparisons and each round's total.

## When routing changes from layer to layer

[The step benchmark](step_graph.py) captures **40 independent expert calls in one graph** in layer order. The nine steps are disjoint from every single-call benchmark. Each layer uses its own routes, seeded inputs, scratch and output, with one shared pair of weight matrices to fit on this device. Outputs do not feed into the next call. Each time is the median number of milliseconds for all 40 calls, excluding the rest of the model.

| Queue step | M | Selection | 07 ms | 08 ms | Triton ms | vs 07 | vs Triton |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 9088 | 1 | Median | 18.013 | 16.712 | 36.962 | 1.078× | 2.212× |
| 2809 | 8 | Median | 73.122 | 71.117 | 130.751 | 1.028× | 1.839× |
| 2204 | 16 | Median | 107.809 | 105.752 | 146.760 | 1.020× | 1.388× |
| 1651 | 32 | Median | 174.460 | 170.585 | 222.809 | 1.023× | 1.306× |
| 4 | 64 | Initial, fewest batches | 163.351 | 159.007 | 207.412 | 1.027× | 1.304× |
| 948 | 64 | Rolling p5 | 234.633 | 228.158 | 285.435 | 1.028× | 1.251× |
| 331 | 64 | Rolling p50 | 240.159 | 234.585 | 292.215 | 1.024× | 1.246× |
| 393 | 64 | Rolling p95 | 245.023 | 240.135 | 299.175 | 1.020× | 1.246× |
| 426 | 103 | Mixed, median | 269.339 | 264.648 | 386.092 | 1.018× | 1.459× |

Selection ranks eligible steps by total batch count across the 40 layers. On the median rolling step, layers ranged from 154 to 197 batches. The schedule chose two passes on 37 of 40 layers. All 360 outputs agreed bit for bit across implementations. The candidate won 189/189 paired rounds against 07 and 189/189 against Triton. The geometric mean speedups over nine steps were 1.0294× and 1.4436× respectively.

## What earned the improvement

The [controls](controls.py) change worker assignment, worker start time or grouping. Every entry below uses the same nine M = 64 calls from `queue1` on FlyDSL 0.4.1. The last column is the graph median on just `decode-m64-p50`. [All samples](results/controls.json.gz) include five other calls at smaller and mixed sizes.

| Schedule | Workgroup rule | Wins vs 07 | Speedup vs 07 | Example ms |
| --- | --- | ---: | ---: | ---: |
| `07` | Eight fixed stripes per expert | — | 1.0000× | 5.994 |
| `grid` | Four preparation launches and a work list | 0/9 | 0.9679× | 6.199 |
| `plain` | One preparation launch, all workers start together | 0/9 | 0.9695× | 6.184 |
| `unpaced` | Chosen worker count, all workers start together | 6/9 | 1.0037× | 5.905 |
| `paced07` | Start offsets added to 07 | 0/9 | 0.9931× | 6.030 |
| `full` | One worker per batch with staggered starts | 9/9 | 1.0087× | 5.936 |
| `halved` | Half the batch count, rounded up, with staggered starts | 9/9 | 1.0236× | 5.834 |
| `solution:waves=1` | Chosen schedule with one wave per workgroup | 4/9 | 0.9975× | 5.908 |
| `solution` | Chosen schedule with two waves per workgroup | 9/9 | 1.0250× | 5.770 |

These nine calls contain 164–174 batches. With the same preparation, the selected schedule measured 1.0212× versus simultaneous starts and 1.0161× versus a single pass. Its ratio versus an even split was 1.0013×. The latter comparison varies with the distribution. The extra six workers address the small margins near 179 batches. At M = 1, forcing two passes for just eight tasks costs 744.2 µs versus 426.4 µs with the count-dependent rule.

Start offsets use `rocdl.s_sleep(15)` once per iteration of a short initial loop per worker. Its iteration count is `8 * (worker % period)` with a period of 48 for 100–140 tasks and 64 otherwise. The wait applies only when H ≥ 2048 and I ≥ 512. All waves of a worker observe the same rule. The constants were selected on gfx1151 and need retesting elsewhere.

The separate `ranges` sweep selects M = 64 calls by live batch count. All three columns use the same start offsets. The counts in parentheses give wins against 07. Some rare inputs share a step but use different layers.

| Live batches | One pass | Even split | Selected schedule |
| ---: | ---: | ---: | ---: |
| 45–140 | 1.028× (19/19) | 0.891× (2/19) | 1.028× (19/19) |
| 141–184 | 1.000× (6/14) | 1.035× (14/14) | 1.036× (14/14) |
| 185–208 | 1.010× (9/9) | 1.016× (9/9) | 1.010× (9/9) |

At 45 batches the even split took 2.203 ms and a single pass took 1.331 ms. At 144 batches one pass took 5.410 ms and the selected split took 5.030 ms. The router can produce either count for the same captured tensor shape. An input token count or a workload category alone cannot choose between them.

### What the counters show

rocprofv3 records warmed launches separately from graph timing. The table uses three invocations of `decode-m64-p50` per variant. Sum the dispatch counters within each invocation, then take the median of each column. Wave cycles are accumulated across waves and include stalls and sleep. They cannot be used as wall time.

| Schedule | Launches | Waves | Instructions | Wave cycles | FETCH_SIZE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 07 | 2 | 5,120 | 22,240,166 | 3,972,474,612 | 1,086,316 |
| Earlier grid stride | 6 | 1,904 | 21,287,407 | 4,200,036,563 | 1,084,037 |
| Live list | 3 | 1,680 | 21,270,286 | 4,276,803,835 | 1,083,921 |
| Chosen count, simultaneous starts | 3 | 1,680 | 21,267,814 | 2,876,962,764 | 1,084,098 |
| One pass | 3 | 1,680 | 21,402,812 | 3,965,765,841 | 1,084,614 |
| Even split | 3 | 1,680 | 21,333,056 | 2,785,553,250 | 1,084,975 |
| Lesson 08 | 3 | 1,680 | 21,334,188 | 2,828,705,888 | 1,085,132 |

At M = 64 the projection grid shrinks from 2,048 to 320 workgroups, with two wave32s each. The new list builder launches 16 waves for 512 routes. The reduction adds 1,024 waves to either schedule. Across the entire operation the measured wave count fell by 67.2%, instructions fell by 4.1% and fetch volume changed by 0.11%. The `plain` control also launches fewer waves than 07. It won 0/9 calls, with 1.077× as many aggregate wave cycles. Reducing the grid alone did not explain the improvement. The counters do not identify a particular cache or queue as the cause.

### Rejected schedules

[The screening archive](results/screens.tar.xz) keeps the measured sources, raw timing samples and diagnostic counters. The experiments are separate from the lesson progression. `verify.py` checks the source hashes inside the archive without running those sources.

The archive contains 363 measured source snapshots, 100 raw reports and 7 counter tables.

- `screen-0` rejected the original list on 13/13 cases. The intervening screens varied the worker cap, spacing of active IDs, order of column tiles, waves per worker, list loads and initial offsets. A large gap between active IDs won only 28/40 subsequent cases in `additional-s128`.
- `screen-14` separated delaying the old stripes from staggering the workers over a compact list. The best setting on the old stripes won only 2/8. `screen-15` still missed two cases with 109 and 115 batches. Period 48 improved this region.
- `heldout-extended` exposed a loss at 150 batches. Those calls became tuning data. `range0` and `range1` test across the transition to the two-pass rule. `validation` and `replication` use separate steps and were later used in the narrow-range checks.
- `course-0` missed an original small-matrix benchmark. The `mini` series compares live lists for small expert sets. A four-workgroup team counting locally kept the two-launch path there. The [lesson](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/README.md) gives a worked example.
- The first combined version used 141–180. In `release-synth055.json` it took 5,064.811 µs on `q128s` versus 5,063.589 µs for 07. The 181–184 extension improved this case and covers 3,389 more recorded M = 64 calls.
- Simply halving the worker count throughout 141–184 missed one of 120 validation cases. In `r2-validation.json`, step 469, layer 18, had 179 experts and 179 batches. The candidate won 13/25 pairs but took 6,205.199 µs versus 6,199.806 µs for 07. The final run of that same call measured 6,111.231 µs versus 6,224.911 µs, winning 33/33 pairs.
- The `narrow`, `split`, `pass` and `round` screens varied worker caps, spacing and the split between passes. Six extra workers had the strongest minimum speedup over the 23 final checks in 141–184, including `q128s`. Eight extra workers had a similar geometric mean. At 185 tasks the advantage of extending the split was small and inconsistent, so the upper bound stayed at 184.

## Synthetic dispatch checks

After adding lesson 08, we ran the [dispatch tool](../../../tools/compare_expert_ownership.py) with vLLM and FlyDSL 0.5.5 on the same device. These tests use generated expert choices. The [regular comparison](results/dispatch.json) uses balanced, skewed and random routing, omitting a redundant skewed case at one token. The [stress test](results/dispatch-hot.json) sends every token to the same eight experts.

| Inputs | Selected graph | Wins vs Triton | Paired rounds won | Geometric mean |
| --- | --- | ---: | ---: | ---: |
| 1 through 128, powers of two | 08 | 23/23 | 529/529 | 1.590× |
| 129, first medium size | Tile dispatch | 3/3 | 69/69 | 1.425× |
| Same eight, 2 through 128 | 08 | 4/7 | 85/161 | 1.179× |

Triton won all 23 rounds at each of the three losing sizes in the same-eight test.

| Tokens | 08 µs | Triton µs |
| ---: | ---: | ---: |
| 16 | 1,031.405 | 839.875 |
| 32 | 1,155.255 | 819.181 |
| 64 | 1,136.051 | 845.910 |

All 256,720 multi-token layer calls in the [first queue through M = 128](results/histogram.csv) had at least 11 active experts. At M = 64 the minimum was 21. Because the router selects eight distinct IDs per token, only eight active experts would mean that every token chose the same set. The trace contains no such multi-token call in this range. Other workloads could produce one.

The [original course harness](../../../tools/bench_expert_ownership.py) also ran the entire progression from 00 through 08 in one session on FlyDSL 0.4.1. All [32 comparisons](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/gfx1151-08.csv) passed. Lesson 08 won 35 of 36 paired rounds against 07.

## Reproduce

From the notes repository root, set `E` to the experiment path. This uses the bundled [route fixtures](fixtures.zip). No model download is required. Both verification and the interactive explorer run locally with Python and NumPy. Open the generated HTML directly. The last two commands need the native gfx1151 environment.

```bash
E=experiments/bf16-expert-ownership/08-counted-decode
export FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6
pixi run --frozen python "$E/verify.py"
pixi run --frozen python "$E/explore.py" /tmp/counted-decode.html
pixi run --frozen python "$E/check_routes.py" > /tmp/changes.json
pixi run --frozen python "$E/compare.py" --cases m64 --rounds 27 --repeats 5 --seed 15 --output /tmp/m64.json
```

[`check_routes.py`](check_routes.py) changes inputs, IDs and coefficients in place, poisons all scratch buffers, and checks the exact task list plus the complete output. It covers repeated IDs, no valid IDs, mixed invalid slots, short worker caps, partial waves and both sides of each admission boundary. Every input is replayed twice to check determinism. [Saved checks](results/replay-checks.json.gz) include the maximum fraction of the allowed error for each input.

[`compare.py`](compare.py) defaults to `--variants 07 solution`. Use `--cases all` for each cohort in the table. The console lists medians in microseconds. JSON includes all samples, source hashes and paired comparisons. [`verify.py`](verify.py) recomputes comparisons and checks source and fixture hashes. The archived reports keep the candidate's pre-promotion path. The lesson source is identical by SHA-256.

| `--cohort` | FlyDSL | `--rounds` | `--repeats` | `--seed` | `--variants` |
| --- | ---: | ---: | ---: | ---: | --- |
| `queue1`, `small` | 0.4.1 | 27 | 5 | 15 | `07 solution` |
| `validation` | 0.4.1 | 33 | 5 | 15 | `07 solution` |
| `replication` | 0.4.1 | 33 | 5 | 117 | `07 solution` |
| `additional`, `heldout` | 0.4.1 | 33 | 5 | 89 | `07 solution` |
| `ranges` | 0.4.1 | 25 | 4 | 89 | `07 full halved solution` |
| `queue1`, `small` | 0.5.5 | 23 | 4 | 137 | `07 solution triton` |
| `confirmation` | 0.5.5 | 25 | 4 | 2053 | `07 solution triton` |
| `audit` | 0.5.5 | 31 | 5 | 4291 | `07 solution triton` |

For the vLLM rows, activate the native ROCm environment with vLLM installed. The measured checkout used revision `591087e9addd6ab73c4d4f2caf384af4c21b3f33` with its local ROCm extensions. Run `python` directly in that environment. The [step fixture](steps.npz) contains layer-ordered IDs and weights.

```bash
export VLLM_ROCM_USE_AITER=0 VLLM_MOE_PADDING=0 VLLM_ROCM_MOE_PADDING=0
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
python "$E/compare.py" --cohort confirmation --cases all --variants 07 solution triton \
  --rounds 25 --repeats 4 --seed 2053 --output /tmp/confirmation.json
python "$E/worker_probe.py" --seed 2053 --output /tmp/workers.json.gz
python "$E/explore.py" /tmp/replay.html --report /tmp/confirmation.json --observations /tmp/workers.json.gz
python "$E/step_graph.py" --triton --rounds 21 --seed 319 --output /tmp/steps.json
python "$E/changing.py" --rounds 24 --seed 827 --output /tmp/changing.json.gz
```

To check the dispatch boundary and the same-eight cases with the vLLM installation, run the two commands below. The second command returns a failing status for any case lost to Triton. It still writes all timings.

```bash
python tools/compare_expert_ownership.py --track dispatch --triton-experts --rounds 23 --order-seed 115 \
  --cases q1 q1r q2 q2s q2r q4 q4s q4r q8 q8s q8r q16 q16s q16r q32 q32s q32r \
  q64 q64s q64r q128 q128s q128r q129 q129s q129r > /tmp/dispatch.json
python tools/compare_expert_ownership.py --track dispatch --triton-experts --rounds 23 --order-seed 115 \
  --cases q2h q4h q8h q16h q32h q64h q128h > /tmp/dispatch-hot.json
```

The following diagnostics use the course environment. The profiler needs rocprofv3 and its ROCTx library. [`counters.py`](counters.py) checks launch order and separates the stages.

```bash
pixi run --frozen python "$E/compare.py" \
  --cases decode-m1-p50 decode-m4-p50 decode-m16-p50 decode-m32-p50 m64 mixed-1-128-p95 \
  --variants 07 grid plain unpaced full halved paced07 solution:waves=1 solution \
  --rounds 31 --repeats 4 --seed 547 --output /tmp/controls.json

pixi run --frozen rocprofv3 --selected-regions -d /tmp/counted -o profile --output-format csv \
  --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum SQ_WAVE_CYCLES_sum SQ_INSTS_ALL_sum -- \
  python "$E/compare.py" --profile 3 --seed 547 --variants 07 grid plain unpaced full halved solution \
  --cases decode-m1-p50 decode-m4-p50 decode-m16-p50 decode-m32-p50 decode-m64-initial-p50 \
  decode-m64-p50 decode-m64-rolling-p95 mixed-1-128-p95 --output /tmp/profile.json
pixi run --frozen python "$E/counters.py" /tmp/profile.json \
  /tmp/counted/profile_counter_collection.csv > /tmp/counters.csv
```

[`sample.py`](sample.py) reproduces the archive from the original offline trace directory using `--routing PATH`, an output directory and `--bundle /tmp/fixtures.zip --histogram /tmp/histogram.csv`. [`step_graph.py`](step_graph.py) accepts `--extract PATH --steps /tmp/steps.npz`. Both tools require the original capture for extraction only. All replay commands above use the smaller bundled files.
