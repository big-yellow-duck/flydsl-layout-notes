# 03 · Reuse the source row across K stages

[BF16 contributions](../02-bf16-contributions/README.md) reduces traffic in the last two launches. Look at the gate and up projection next. Its K loop repeatedly asks which token belongs to a sorted row. The K coordinate changes at each step. The source token stays fixed for the whole tile.

## Trace one staging thread

Use `_row_example()` in [solution.py](solution.py). There are 70 rows of 256 contiguous BF16 values. Every token has 2 at column 0 and zero elsewhere. The two expert tensors are `(2, 128, 256)` and `(2, 256, 64)` with the reduction dimension last. Every token picks IDs `[0, 1]` and FP32 coefficients `[0.75, 0.25]`. Expert 0 uses weights 1 and 2 on input 0 for gate and up, and weight 1 on the first activation for down channel 83. All remaining entries are zero.

Four preparation kernels pack 140 routes into four row tiles. Follow the first of eight gate/up workgroups. It has 256 threads and stages a `64 × 128` input tile. Each aligned copy reads eight BF16 values. This takes 16 threads per row, so one pass covers 16 rows and each thread makes four copies per stage.

Thread 32 starts at row 2 and chunk 0. Its four rows are 2, 18, 34 and 50. The identity view `a_coordinates` uses the same partition as the LDS destination. Read the first K tile's coordinate for each of these rows before entering the prefetch loop.

![Thread 32 caches the token for sorted row 50 in source_rows[3] and uses it at K columns 0–7 and 128–135.](../../../../../assets/01-gpu-programming/15-bf16-moe/prefil/03-reuse-rows/prefill.svg)

```python
coord = a_coordinates[0, row_tile, 0]
logical_row = fx.get_scalar(coord[0])
position = start + fx.min(logical_row, rows - 1)
if fx.const_expr(PAIR):
    source_rows[row_tile] = sorted_ids[position] // TOP_K
else:
    source_rows[row_tile] = position
```

For `row_tile = 3` we have `position = 0 + min(50, 63) = 50`. Let `r = sorted_ids[50]`. The scatter can put any of expert 0's routes here. The saved token index is `t = r // 2`. Thread 32 reads elements `256 * t + 0` through `256 * t + 7` in stage 0, then `256 * t + 128` through `256 * t + 135` in stage 1. Only the first element of stage 0 is nonzero.

A short tile may have just six rows. Its positions must stay inside the worklist during this early lookup. The clamp makes the metadata read safe. The original row and K masks still guard all data loads and stores. Empty experts get no tiles.

## Switch to down

Gate 2 and up 4 produce the BF16 activation 7.03125. Down reads activations in sorted order, so it saves position 50 itself. In the 32-workgroup down grid, group 4, wave 7 writes the rounded weighted contribution `5.28125` to route `r`, channel 83. The final grid of `(2, 70)` blocks of 128 threads combines slots and returns 5.28125.

## Check the cost of retaining indices

The extra register array lives across the K loop. At 8,192 balanced tokens on Radeon 8060S the [profile](../results/counters.csv) reported 128 VGPRs per lane in gate/up, down from 168. Down remained at 104. At 2,048 tokens the gate/up count remained 224. The [complete 8,192-token graph](../README.md#measurements) went from 27.905 to 24.927 ms. The observed gain depends on the generated code and tile sizes.

## Practice

In [practice.py](practice.py), complete TODO 1 for `position`. The scaffold supplies `logical_row`, `start` and the positive count `rows`. Select the last valid local index for any padding row, then add the starting offset.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/prefil/03-reuse-rows/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/prefil/03-reuse-rows/solution.py
```

The starter reports `Practice not finished`. The completed exercise checks sorted row 50, activation 7.03125 and output 5.28125. It also compares partial tiles, misaligned inputs, invalid choices, repeated routes, caller-owned output and both prefetch settings with Torch.

## Review

For a tile starting at 64 with six valid rows, which position does logical row 50 use?

<details><summary>Answer</summary>

It uses `64 + min(50, 5) = 69`. The actual matrix copy for logical row 50 is masked because 50 is outside the six valid rows.

</details>

[AMD WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous](../02-bf16-contributions/README.md) · [Track](../README.md) · [Next · Sorted weights](../04-sorted-weights/README.md)
