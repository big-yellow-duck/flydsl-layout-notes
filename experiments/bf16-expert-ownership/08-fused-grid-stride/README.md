# A workgroup grid stride over fused expert batches

This experiment applies the [grouped projection schedule](../04-grid-stride/README.md) to [ownership lesson 07](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/README.md). The unit of work changes. One workgroup owns all output columns of up to 16 routes to one expert. This keeps the intermediate activation in LDS until down has finished.

## What each worker sees

[solution.py](solution.py) replaces repeated route scans with four launches that count, index and scatter the live route IDs on the device. Each worklist record holds the expert, the first sorted route position and the number of rows. The fifth launch uses the worklist, and the sixth sums slots. Each graph rebuilds the worklist from the original IDs on every replay.

```python
for task in range(fx.block_idx.x, total[0], WORKERS):
    expert = jobs[task, 0]
    first = jobs[task, 1]
    rows = jobs[task, 2]
    if fx.thread_idx.x < rows:
        compact[fx.thread_idx.x] = ids[first + fx.thread_idx.x]
    fx.barrier()
    # Compute gate/up, activation and down before accepting another task.
```

The default is 416 workgroups. For the Qwen4-35B-A3B text dimensions, each has two 32-lane waves. One handles gate/up. Both split down into disjoint 16-column WMMA tiles. The final workgroup barrier protects the LDS buffers before the next iteration. Atomic operations are confined to preparing route data. The worker assignment uses only the block index, the worker count and the live worklist length.

For 512 skewed tokens, 4,096 routes produce 456 tasks. Workers 0–39 each take two tasks and the others take one. Worker 3 takes tasks 3 and 419. With 384 random tokens there are only 285 tasks, so 131 workers take no work. The grid stride alone cannot explain a gain when every active group gets just one assignment.

## Why it stays in experiments

In the [initial screen](../screening.csv), compare `stride416w2` with `07` within `middlegrid` or `middlegrid055`. The first used FlyDSL 0.4.1, the second 0.5.5 on AMD Radeon 8060S (`gfx1151`). Each row below shows median milliseconds per complete graph and paired wins for the experimental schedule.

| Tokens | Routing | Lesson 07 | Grid stride | Wins | Triton |
| ---: | --- | ---: | ---: | ---: | ---: |
| 384 | Balanced | 9.472 | 9.297 | 9/9 | 12.509 |
| 384 | Skewed | 11.861 | 9.962 | 9/9 | 13.765 |
| 384 | Random | 9.895 | 10.056 | 0/9 | 12.606 |
| 512 | Balanced | 9.660 | 9.490 | 9/9 | 12.356 |
| 512 | Skewed | 13.153 | 10.525 | 9/9 | 14.203 |
| 512 | Random | 11.127 | 10.922 | 9/9 | 12.585 |

The random 384-token case also lost all nine pairs on FlyDSL 0.5.5, 10.094 ms against 9.877 ms. Sorting experts by token count, batch count or remainder size in `sizesort` did not fix this case. The [13-round confirmation](graphs.json) covered all three route patterns at 257, 320, 384, 448 and 512 tokens. It beat Triton in all 15 cases and beat lesson 07 in 13 of 15. At 384 random tokens it lost every pair, 10.050 versus 9.878 ms. At 448 random tokens it won eight pairs but had the higher median, 10.394 versus 10.388 ms. Either case disqualifies it.

### Read the counters

In the second of three [instrumented calls](counters.csv) at 384 random tokens, the new grid reduced total wave launches from 10,240 to 7,184. Total wave cycles rose from 5.77 to 6.96 billion. Both fused projections used 248 VGPRs per lane. At 512 skewed tokens the fetch volume fell from 2,960,911 to 2,734,751 KiB. The [worker report](counters.json) records the backend versions, input dimensions and Torch errors. The times above come from uninstrumented graph replays.

### Space out the workgroups

The next screens changed where each expert's batches land in the grid. In `jobalignment`, `gap6x128` rounds each expert's record count up to a multiple of six and launches up to `6 * E + 128` workers. Empty records have zero rows and skip both projections. The 384-token random case won six of nine pairs, 9.847 versus 9.876 ms. In `gaps` it lost eight of eleven, 9.912 versus 9.857 ms.

Permuting batches inside the padded record groups also gave mixed results. `gp6s5` puts batches in order 0, 5, 4, 3, 2, 1. It beat route ranks in every one of the 15 cases in `aligned055`. In `aligned041` at 384 random tokens it won only six of thirteen pairs. Medians were 9.880 versus 9.837 ms.

We also tried publishing a single record for a set of 16 batches. With `pk16s1w0`, a workgroup decodes `task // 16` to select a record and `task % 16` for the batch. This saved worklist space. It won the first nine cases in `packedjobs` but lost nine of eleven pairs at 384 random tokens in `packgrid`. The [screening data](../screening.csv) and [label guide](../README.md#decode-the-candidate-names) distinguish these runs. A grid stride balances the number of candidate positions. Padding means the number of useful tiles per workgroup can still differ.

## Reproduce

Use the [combined environment](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#reproduce) for the comparison. A losing candidate produces a nonzero exit status after the tool writes the JSON.

```bash
p=experiments/bf16-expert-ownership/08-fused-grid-stride
pixi run python "$p/solution.py"
python tools/compare_expert_ownership.py --track ownership --start 7 \
  --candidate "$p/solution.py" --vllm --rounds 13 --order-seed 211 \
  --cases q257 q257s q257r q320 q320s q320r q384 q384s q384r \
  q448 q448s q448r q512 q512s q512r > /tmp/fused-stride.json
rocprofv3 --selected-regions -d /tmp/fused-prof -o profile --output-format csv \
  --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum SQ_WAVE_CYCLES_sum -- \
  python tools/compare_expert_ownership.py --track ownership --start 7 \
  --candidate "$p/solution.py" --vllm --profile 3 \
  --cases q384 q384s q384r q512 q512s q512r > /tmp/fused-worker.json
python tools/summarize_expert_profile.py /tmp/fused-worker.json \
  /tmp/fused-prof/profile_counter_collection.csv > /tmp/fused-counters.csv
```

[Workgroup scheduling experiments](../README.md) · [Grouped grid stride](../04-grid-stride/README.md)
