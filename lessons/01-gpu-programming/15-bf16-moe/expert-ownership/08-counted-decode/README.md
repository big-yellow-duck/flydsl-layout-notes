# 08 · Share live expert batches across workgroups

[Route ranks](../07-route-ranks/README.md) gives each expert its own set of workgroups. A workgroup that finishes early has no way to help another expert. Here each worker walks a list of **nonempty batches**, so it can change experts between iterations. The GPU rebuilds the assignment from the current routing IDs on every replay.

A worker is a whole workgroup. Its waves stay together to gather rows, reuse the same activation in LDS and split output columns. The router has already chosen the experts. This kernel decides who computes those choices.

## Follow token 160

Use `_worker_example()` in [solution.py](solution.py). All tensors are contiguous, with element strides shown below. Unlisted entries of the three BF16 tensors are zero.

| Tensor | Shape | Strides | Values |
| --- | --- | --- | --- |
| Tokens | (256, 128) | (128, 1) | `x[160, 0] = 1` |
| Gate and up | (4, 128, 128) | (16384, 128, 1) | `pair[2, 0, 0] = 1` and `pair[2, 64, 0] = 2` |
| Down | (4, 128, 64) | (8192, 64, 1) | `down[2, 83, 0] = 1` |
| Expert IDs | (256, 1) | (1, 1) | Int32, 128 zeros, 16 ones, 48 twos and 64 threes, in order |
| Coefficients | (256, 1) | (1, 1) | FP32, all ones |

The example has four workgroups of four wave32s each. All 256 routes fit in one window. Each group builds its own copy of the same list in LDS. Within each group, wave `j` uses [ballot and rank](../07-route-ranks/README.md#count-earlier-matches) to pack the route numbers for expert `j` into a 256-entry region of `compact`. It also writes that expert's count. A barrier makes all four counts visible.

## Give every batch a task number

Each 16-row batch needs one task, including a final partial batch. An empty expert needs zero. Before adding the tasks for a new expert, record where that expert's tasks start.

```python
cuts.append(live)
size = compact[WORKERS * WINDOW + p]
counts.append(size)
live = live + fx.ceildiv(size, MMA)
```

| Expert | Routes | Batches | Start in `cuts` | Task IDs |
| ---: | ---: | ---: | ---: | --- |
| 0 | 128 | 8 | 0 | 0–7 |
| 1 | 16 | 1 | 8 | 8 |
| 2 | 48 | 3 | 9 | 9–11 |
| 3 | 64 | 4 | 12 | 12–15 |

Each worker starts at its own number and advances by four. Worker 2 executes tasks 2, 6, 10 and 14. The four workers now have four batches each. Equal batch counts can still have different runtimes.

![Each worker takes two batches for expert 0, then helps expert 1 or 2, then expert 3. Worker 2 handles task 10 on the third pass.](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/ownership.svg)

## Resolve task 10 and write its first row

```python
for task in range(worker, stop, stride):
    # Start in region 0. Keep the last region whose start is at most task.
    for j in fx.range_constexpr(1, WORKERS):
        if task >= cuts[j]:
            sub = fx.Int32(j)
            batch = task - cuts[j]
            size = counts[j]
```

For task 10 the last qualifying start is 9. This selects expert 2, batch `10 - 9 = 1`. Its first route is at LDS element `2 * 256 + 1 * 16 = 528`. Expert 2's routes start at 144, so `compact[528] = 160`. When two starts coincide, taking the last qualifying start skips the empty expert.

The token view maps route 160 to token 160, slot 0. The gather starts at BF16 element `160 * 128 = 20480`. Gate 1 and up 2 produce `SiLU(1) * 2`, rounded to 1.4609375 in BF16. Wave 1 in the second column group owns columns 80–95. It uses that shared activation, the one down weight and a coefficient of one to write element `160 * 128 + 83 = 20563` in the FP32 contribution buffer. The reduction reads a single valid slot, so `answer[160, 83] = 1.4609375`. Every other output is zero.

## Use the current counts inside a captured graph

The same task loop can cover all 256 experts in a short Qwen4 step. For 33–256 experts and at most 1,024 routes, one preparation workgroup builds a shared list in global memory. This saves each projection workgroup a separate histogram. Every replay includes all three launches.

1. Count valid IDs in LDS. Each atomic add returns a distinct rank. A prefix sum packs the row count into the low 16 bits and the batch count into the high 16 bits. The maximum sum of either field is 1,024. The scan gives each expert its row and task ranges. Write each task as `(expert, first_row, rows)` and retain each row's original route number.
2. Let whole workgroups walk the live tasks. Each worker gathers up to 16 route numbers into LDS and finishes both projections and weighting. A barrier protects the LDS storage before the next task.
3. Reduce the original slots in order. Two equal IDs in one token can have different coefficients. They keep separate slots. Invalid IDs skip the write and the read.

Task IDs follow expert and batch order. Atomics can put rows of the same expert in different orders. Restoring each route to its own slot makes the result independent of that order. No host count read, scheduler wave or global queue of atomic task claims is needed.

For the Qwen4 shape the row limit is one at `M = 1`, eight through `M = 16` and 16 above that. Here `M` counts input tokens, so `M = 64` supplies 512 routes. The default graph launches 320 projection workgroups. At 1,024 routes, rounding separately can add at most one batch per boundary between experts. A safe bound is 1,024 / 16 + 255 = 319. Only the first `stride` workgroups with live tasks do matrix work. The `workers` argument replaces `stripes` and caps participation. For 170 tasks the rule below gives 91 active workers. Workers 0–78 run twice. Workers 79–90 take one task each. For example, worker 2 handles tasks 2 and 93. At M = 64 each workgroup has two wave32s. One computes gate and up. After the barrier both split the down columns, just as in lesson 07.

```python
stride = fx.max(1, fx.min(live, WORKERS))
if (live >= 141) & (live <= 184):
    stride = fx.min(WORKERS, fx.ceildiv(live, 2) + 6)
```

**The thresholds are measurements on gfx1151.** Starting six extra workers in the first pass shortened the second pass and improved the margin around 179 tasks. For large matrices (`H ≥ 2048` and `I ≥ 512`), the worker also staggers its first batch with `8 * (worker % period)` iterations of `s_sleep(15)`. The period is 48 for 100–140 tasks and 64 otherwise. All waves of a workgroup use the same delay. The delay is paid once in the timed graph. Retest the worker count and these offsets on another GPU.

![Histogram of 44,520 recorded M = 64 calls. At 141–184 live batches the rule selects two passes.](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/distribution.svg)

The [first queue's routing histogram](../../../../../experiments/bf16-expert-ownership/08-counted-decode/results/histogram.csv) contains 44,520 layer calls at this size. The rule selects two passes for 40,053 of them. Even at a fixed token count the number of batches ranges from 45 to 208.

For at most 32 experts, more than 256 experts or more than 1,024 routes, each team builds a local list for each 256-route window as in the example. Team size is capped by the number of waves. Expert IDs interleave across teams. A team has no tasks from other windows. That path uses two launches. The [medium](../../prefil/medium/README.md) and [large](../../prefil/README.md) prompt lessons remain separate.

## What changed in the measurements

The [course run](../results/graphs-08.json) compares complete, interleaved graph replays on the AMD Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The same five inputs feed both graphs. Every timing includes routing work after top-k, the projections, weighting and reduction. Each row requires a lower median and a strict majority of the 27 rounds.

| Input | 07 µs | 08 µs | Faster pairs | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Qwen4, 1 token | 443.52 | 419.66 | 27/27 | 1.057× |
| Qwen4, 16 balanced | 4,262.91 | 4,216.94 | 27/27 | 1.011× |
| Qwen4, 16 skewed | 1,213.25 | 1,152.49 | 27/27 | 1.053× |
| Qwen4, 64 balanced | 8,523.11 | 8,458.10 | 26/27 | 1.008× |
| Course, 16 balanced | 4,276.68 | 4,208.64 | 27/27 | 1.016× |
| Course, 16 skewed | 1,637.34 | 1,572.17 | 27/27 | 1.041× |
| Course, 337 balanced | 15.55 | 14.68 | 24/27 | 1.059× |
| Course, 337 skewed | 22.75 | 19.51 | 27/27 | 1.166× |

The 16-token course cases keep the original expert numbering. Qwen4 cases apply the same permutation to all competitors. At 337 tokens the course uses 16 experts, top-4, `H = 128` and `I = 64`. The [confirmation](../results/graphs-08-confirm.json) reversed the case order. A [second compiler](../results/graphs-08-flydsl055.json) and 30 synthetic routing checks on [0.4.1](../results/graphs-08-patterns.json) and [0.5.5](../results/graphs-08-patterns-flydsl055.json) also passed.

The [recorded Qwen4 benchmark](../../../../../experiments/bf16-expert-ownership/08-counted-decode/README.md) replays real top-8 IDs and coefficients with seeded BF16 data. On 40 calls at M = 64, one per layer, 08 won all 40 comparisons against each baseline. The geometric mean speedups were 1.025× over 07 and 1.248× over vLLM `TritonExperts.apply` on FlyDSL 0.5.5. These figures cover the routed experts. Attention, routing and the shared expert are outside the graph.

To test [one graph with changing routing](../../../../../experiments/bf16-expert-ownership/08-counted-decode/README.md#one-capture-with-changing-inputs), we kept the shape fixed at M = 64 and loaded a new set of 512 choices and coefficients before each replay. The same graph switched between one and two passes 99 times across 372 inputs. Median total graph time over 24 rounds fell from 2.185 s in 07 to 2.131 s in 08. Triton took 2.663 s.

The list costs an extra launch and scratch space. With 512 routes, allocate 512 Int32 route numbers, 287 triples and one count. That adds 5,496 bytes to the existing 4 MiB contribution buffer. The [control measurements](../../../../../experiments/bf16-expert-ownership/08-counted-decode/README.md#what-earned-the-improvement) show why that cost paid off. On the 170-batch example, 07 launched 4,096 projection waves. The new kernel launches 640 projection waves plus 16 to build the list. The reduction still uses 1,024. With all the new workers starting together and a single pass, the same list won 0/9 calls at M = 64. Staggering starts and adjusting the number of workers brought the example from 6.184 to 5.770 ms.

```bash
pixi run --frozen python tools/compare_expert_ownership.py \
  --track ownership --start 7 --through 8 --rounds 27 --order-seed 2357
```

## Practice

Complete the two expressions in [practice.py](practice.py). The list storage, task loop, math and output checks are provided.

1. `live` accumulates the number of tasks seen so far. Round each expert up independently. The example should finish at 16.
2. `batch` converts the task number to the selected expert's zero-based batch. Task 10 belongs to batch 1 of expert 2.

```bash
pixi run --frozen python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/practice.py
pixi run --frozen python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/solution.py
```

Check for `'task_10': 1.4609375`. The checker compares the full result with PyTorch and covers partial batches, repeated IDs, invalid routes, an empty input, a short worker pool, matrix tails and an unaligned token view.

## Review

With four workers and 17 live batches, which worker receives an extra batch?

<details><summary>Answer</summary>

Worker 0 takes tasks 0, 4, 8, 12 and 16. Workers 1–3 get four tasks each. The loop stops before 17, so each task runs exactly once even when the last pass is incomplete.

</details>

[AMD wavefront builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cross-arch/wavefront-builtins.html) · [FlyDSL](https://github.com/ROCm/FlyDSL) · [Previous](../07-route-ranks/README.md) · [Track](../README.md) · [Next](../../prefil/medium/README.md)
