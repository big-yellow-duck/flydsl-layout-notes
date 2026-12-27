# A deterministic grid stride over expert tiles

**The schedule balanced tile counts.** With four workgroups and a skewed four-expert input it reduced graph time from 32.97 to 24.67 µs. [Prefill 03](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/03-reuse-rows/README.md) already lets the hardware distribute individual tiles. It took 18.04 µs. The grid-stride version remains an experiment because it missed the progression test against that stronger baseline.

## Resolve work once per workgroup

[solution.py](solution.py) keeps the grouped kernel's cooperative BF16 loads, LDS layout, row waves, WMMA operations, prefetch loop and final FP32 reduction. The four preparation launches count routes, build the tile records and scatter the IDs on the GPU. A record describes an expert and a row tile. Combine each row tile with every output column tile to enumerate one projection. During replay the device reads the live row-tile count. No wave acts as a scheduler, and no workgroup takes a task from an atomic queue. The histogram and route scatter still use their original atomics.

For a positive `workers` argument, the graph launches that many workgroups per projection. The code below shows the traversal for `group_m=1`.

```python
total_tasks = tile_count[0] * N_TILES
for flat in range(fx.block_idx.x, total_tasks, WORKERS):
    tile = flat // N_TILES
    column_tile = flat % N_TILES
    expert = tiles[tile, 0]
    start = tiles[tile, 1]
    rows = tiles[tile, 2]
```

For larger groups, the existing permutation puts neighboring M tiles of one expert together inside a group. Every wave in the block resolves the same task. The last barrier of the WMMA stage protects the reuse of LDS. A worker owns either `floor(total_tasks / workers)` or one more task. The device can choose any execution order for workgroups. Within an expert, atomic scatter also leaves the order of the routed rows unspecified.

The `workers=0` control launches one workgroup per expert. Each walks all M and N tiles for that expert. The third control is the original grouped kernel, with a separate workgroup for each possible M and N tile pair and a uniform early exit for inactive tiles. All three include the same worklist preparation on every replay.

## Reproduce the four-worker example

`imbalance_example()` uses 512 BF16 token rows, top-1, H=I=32, four experts, `BLOCK_M=32` and one N tile per projection. The expert counts are 256, 32, 96 and 128. The worklist has 16 row tiles and the four workers advance by four.

![The longest per-expert workload has eight tiles. With a grid stride, all four workers take four tiles.](../../../assets/experiments/bf16-expert-ownership/04-grid-stride/assignment.svg)

| Workgroup | One expert per group | Task IDs with a grid stride | Expert IDs with a grid stride |
| ---: | --- | --- | --- |
| 0 | 8 tiles | 0, 4, 8, 12 | 0, 0, 1, 3 |
| 1 | 1 tile | 1, 5, 9, 13 | 0, 0, 2, 3 |
| 2 | 3 tiles | 2, 6, 10, 14 | 0, 0, 2, 3 |
| 3 | 4 tiles | 3, 7, 11, 15 | 0, 0, 2, 3 |

The [21-round comparison](example.json) gave a 1.336× speedup over expert assignment in 21 of 21 rounds and zero wins over the individual tiles. The solution also checks 1, 3, 7 and 17 workers, including a partly occupied final iteration and a worker with no tasks. This is a test on Radeon 8060S (`gfx1151`). RDNA 4 performance remains unmeasured.

## Compare at Qwen4 dimensions

The [11-round sweep](graphs.json) shows median milliseconds per complete replay, including all seven FlyDSL launches. It uses FlyDSL 0.4.1 and vLLM 0.35.0+rocm101 on the same device. A trailing `s` denotes skewed routing. All outputs passed the unchanged BF16-aware Torch check including replay with changed IDs.

| Case | Prefill 03 | One group per expert | 40 workers | 256 workers | 2,560 workers | Triton |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q1024 | 10.816 | 11.897 | 11.180 | 11.284 | 10.684 | 13.745 |
| q1024s | 12.116 | 19.048 | 12.883 | 13.562 | 12.085 | 15.095 |
| q2048 | 11.676 | 13.291 | 12.524 | 12.476 | 11.628 | 15.297 |
| q2048s | 14.758 | 28.580 | 16.142 | 16.632 | 14.834 | 17.269 |
| q4096 | 15.164 | 17.701 | 17.277 | 17.802 | 17.063 | 17.573 |
| q4096s | 19.679 | 37.545 | 23.223 | 26.203 | 22.291 | 21.082 |
| q8192 | 25.197 | 36.099 | 34.233 | 35.397 | 32.244 | 25.806 |
| q8192s | 29.283 | 63.876 | 34.997 | 39.677 | 34.292 | 29.868 |

At `q8192s` the busiest expert owns 52 row tiles. Its one workgroup runs 1,664 down tasks. With the same 256 workgroups and grid stride, all 21,248 down tasks divide evenly into **83 per worker**. The latency fell from 63.876 to 39.677 ms. The larger grid of 2,560 workers runs eight or nine tasks per worker. This counts launched groups, with no assumption that all are resident at the same time.

### What the profiler showed

In the second of three [separate profiler calls](counters.csv), the 40-worker variant fetched 1,619,820 KiB for the `q8192s` down projection versus 791,608 KiB in prefill 03. The gate/up register count rose from 128 to 200 VGPRs per lane and down rose from 104 to 160. Both versions executed 171,343,872 LDS instructions across the full call. Equalizing task counts still leaves different cache behavior and register costs. The [worker metadata](counters.json) and [additional sweeps](../README.md) include other lengths and traversal choices.

### Change the tile and the size of the worker grid

The [short screens](../screening.csv) include two separate checks at 8,192 skewed tokens. In `gridtilewide` reducing row waves from four to two with 2,560 workers helped, from 34.008 to 31.035 ms. The original grouped kernel still took 29.355 ms in the same screen.

In `grid4` the [sorted-weights lesson](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/04-sorted-weights/README.md) took 28.874 ms. Grid sizes from 40 to 8,192 workers produced a best median of 32.531 ms. With 2,048 skewed tokens, 8,192 workers brought the median down to 14.379 from 14.815 ms. A fixed worker count did not win at every size.

Giving gate/up and down separate worker counts in `gridproj` also left a gap. At 8,192 skewed tokens, the fastest combination in that screen used 2,560 gate/up and 8,192 down workgroups. It took 33.239 ms against 28.969 ms in prefill 03.

The [fused-batch variant](../08-fused-grid-stride/README.md) asks a different question. Each task includes the full gate/up and down path, so the intermediate values can stay in LDS.

## Run it

Run the first two commands from the repository root. The last two need the [combined ROCm environment](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#reproduce). The comparison tool records losing trials in the output JSON.

```bash
p=experiments/bf16-expert-ownership/04-grid-stride
pixi run python "$p/solution.py"
pixi run python "$p/compare.py" --cases example --rounds 21 > /tmp/four.json
python "$p/compare.py" --workers 40 256 2560 --rounds 11 --vllm \
  --cases q1024 q1024s q2048 q2048s q4096 q4096s q8192 q8192s > /tmp/grid.json
rocprofv3 --selected-regions -d /tmp/grid-profile -o grid --output-format csv \
  --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum SQ_WAVE_CYCLES_sum -- \
  python tools/compare_expert_ownership.py --track prefil --start 3 \
  --candidate "$p/solution.py" --vllm --profile 3 --cases q2048 q2048s q8192 q8192s > /tmp/grid-worker.json
```

[Scheduling experiments](../README.md) · [Prefill track](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/README.md)
