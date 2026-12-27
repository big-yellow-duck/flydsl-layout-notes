# 01 · Choose a projection path from the live tile size

At 512 tokens and top-8, the same graph can receive 16 routes per expert, hundreds for one expert or a mixture. [Route ranks](../../../expert-ownership/07-route-ranks/README.md) keeps an activation tile in LDS. [Sorted weights](../../04-sorted-weights/README.md) shares weights across many rows with two grouped launches. This lesson makes one scheduling decision on the GPU. For each live row tile, use the fused path if the tile fits in one 16-row WMMA batch. Send larger tiles through the grouped path.

## Start with two experts

Run `_row_example()` in [solution.py](solution.py). The input has 70 contiguous BF16 rows of 256 channels, each starting with 2 followed by zeros. Every token selects experts `[0, 1]` at FP32 weights `[0.75, 0.25]`. The Int32 ID and FP32 weight arrays have shape `(70, 2)` and unit slot stride. Flattening gives route `r = 2 * token + slot`.

The contiguous BF16 gate/up tensor has shape `(2, 128, 256)` and down has shape `(2, 256, 64)`. For expert 0, gate row 0 reads the first input with weight 1, up row 64 with weight 2, and down channel 83 reads activated channel 0 with weight 1. All other weights are zero.

Use `Config(64, 32, 128, row_waves=4)`. Four worklist launches count live routes, compute offsets and scatter IDs and weights. Each of the four records starts with `(expert, first_sorted_row, rows)`. Records 0 and 1 are `(0, 0, 64)` and `(0, 64, 6)`. Expert 1 starts at sorted row 70. The last expert's count brings `tile_count` to `[4, 140]`.

![The two 64-row tiles use grouped projections. The six-row tails run fused tasks 16 and 48.](../../../../../../assets/01-gpu-programming/15-bf16-moe/prefil/medium/01-tile-dispatch/prefill.svg)

## Follow sorted row 69 through one workgroup

Each live record has `SPACING = 16` candidate positions in the fused grid. Only its first position can run a projection. The [grid stride](../../../../../../experiments/bf16-expert-ownership/04-grid-stride/README.md) lets the graph use a fixed launch size while `total[0]`, the live record count, changes on every replay.

```python
for task in range(fx.block_idx.x, total[0] * SPACING, WORKERS):
    job = task // SPACING
    rows = jobs[job, 2]
    fuse_tile = (task % SPACING == 0) & (rows <= FUSE_ROWS)
    if fuse_tile:
        expert = jobs[job, 0]
        first = jobs[job, 1]
        # Both waves now work on the same batch.
```

The example launches 64 workgroups of 64 threads. Task 16 belongs to workgroup 16, resolves record 1 and passes the test for six rows. With `workers=3` the same task belongs to workgroup 1, after tasks 1, 4, 7, 10 and 13. No scheduler wave or atomic work queue is needed. Atomic increments in the earlier histogram and scatter can change which route occupies row 69.

Thread 5 copies `sorted_ids[64 + 5]` into `compact[5]`. Call the route `r`. It is even, so it selects expert 0 in slot 0 of token `r // 2`. The first BF16 value of that input starts at element offset `(r // 2) * 256`. One wave computes gate 2 and up 4. BF16 SiLU rounds to 1.7578125. Multiplying by up gives 7.03125 at LDS element `5 * 64 + 0`. The workgroup never writes global `activated[69, 0]`.

Both waves compute down after the barrier. Column group 2, wave 1 covers channels 80–95. Channel 83 gets 7.03125 before the scale. The two metadata loads use sorted row 69. The store restores the original route.

```python
route = compact[row]
scale = sorted_weights[first + row]
weighted = (values[element] * scale).to(fx.BFloat16)
contribution_view[route, channel] = weighted
```

With `scale = 0.75` the store writes **5.28125** to BF16 element `r * 256 + 83`.

## Leave the larger tiles to grouped workgroups

Both grouped projections resolve the row and column tile as in sorted weights. After the within-expert permutation each workgroup checks the actual row count.

```python
use_grouped = active & (rows > FUSE_ROWS)
```

For sorted row 50 the count is 64. The grouped gate/up grid has eight workgroups of 256 threads. It writes global `activated[50, 0] = 7.03125`. Down uses 32 workgroups of 256 threads. Workgroup 4, wave 7 computes row 50 and channel 83. For row 69, both grouped launches skip the tile. The two tests are complementary, even at the 16-to-17-row boundary.

The last launch uses a `(2, 70)` grid of 128 threads. It sums the BF16 contributions in FP32. Slot 1 contributes zero, so every token gets 5.28125 at channel 83. The complete graph has **eight launches**, including the four worklist kernels. The public launcher accepts the same five input tensors and workspace as sorted weights. `workers=` overrides the fused grid size.

## Measure the trade-off

In the [21-round comparison](../results/graphs.json) on AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1, 512 skewed tokens dropped from 13.191 ms with route ranks to 9.671 ms. The default vLLM Triton graph took 14.302 ms. At 384 random tokens, where the [fully fused worklist](../../../../../../experiments/bf16-expert-ownership/08-fused-grid-stride/README.md) had lost, this schedule took 9.501 ms against 9.863 ms with route ranks. Each number includes the full graph from the five inputs to the reduced token output.

The [profiler and placement checks](../README.md#what-the-counters-show) show the cost of the extra grid and the lower memory traffic under skew. Only one of each record's 16 candidate positions can do fused arithmetic. The remaining positions still cost wave launches. This setting came from the measured device. The [full comparison](../README.md#graph-results) also shows where the regular grouped kernel stayed faster.

## Practice

Complete [practice.py](practice.py) in order. The scaffold supplies the worklist, load plans, WMMA loops, stores and reference checks.

1. In TODO 1, compute `job` from `task` and `SPACING`. Task 16 resolves record 1.
2. In TODO 2, set `fuse_tile` for the first candidate of a tile with at most `FUSE_ROWS` rows. Task 16 qualifies and task 17 skips the same record.
3. In TODO 3, set `use_grouped` after resolving the grouped coordinate. The tile must be active and have more than `FUSE_ROWS` rows. Record 0 qualifies and record 1 does not.

```bash
p=lessons/01-gpu-programming/15-bf16-moe/prefil/medium/01-tile-dispatch
pixi run python "$p/practice.py"
pixi run python "$p/solution.py"
```

The starter reports `Practice not finished`. The completed checker verifies both routes to channel 83, unused global activations, 16 and 17 rows, changed coefficients, edge widths, invalid IDs, different worker counts and caller-provided buffers.

## Review

If a 70-row expert gets one 64-row tile and a six-row tail, why can the two projection paths work independently?

<details><summary>Answer</summary>

Each record describes disjoint sorted rows. The destination of every slot is determined by its original route ID. Each path writes all channels for its own routes, and the final launch sums the slots only after both paths finish.

</details>

[AMD WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous · Workgroup scheduling](../../../expert-ownership/08-counted-decode/README.md) · [Medium prompts](../README.md) · [Grouped projections](../../README.md)
