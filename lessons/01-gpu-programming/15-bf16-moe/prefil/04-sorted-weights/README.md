# 04 · Scatter each routing weight with its route ID

[Reuse rows](../03-reuse-rows/README.md) saves the token address across all K stages. Look at the end of down next. Each output channel reads `sorted_ids[position]`, then uses that ID to read `weights[route]`. The second load depends on the first. We already know both indices during the route scatter. A parallel FP32 array lets the projection issue the two loads independently.

## Follow one selected slot

Use `_row_example()` in [solution.py](solution.py). The 70 contiguous BF16 token rows have 256 columns, with 2 followed by zeros. The two expert tensors have shapes `(2, 128, 256)` and `(2, 256, 64)` with unit stride on the last axis. Expert 0's first input has gate weight 1 and up weight 2 for intermediate channel 0. Its down weight from that channel to output channel 83 is 1. The remaining entries are zero.

Every token selects Int32 IDs `[0, 1]` with FP32 coefficients `[0.75, 0.25]`. The routing arrays have shape `(70, 2)`. Flatten both row-major arrays. A route number `r = 2 * token + slot` identifies both an expert and a coefficient. Expert 0 gets 70 even route numbers, expert 1 the 70 odd numbers.

## Publish the pair

Four launches build the worklist. The scatter uses two blocks of 128 threads. Thread `r % 128` in block `r // 128` processes route `r`. Each valid route obtains a unique ordinal from its expert's atomic counter. Both output arrays use the same index.

```python
position = offsets[expert] + ordinal
sorted_ids[position] = route
coefficient = weights[route]
sorted_weights[position] = coefficient
```

The route at sorted row 50 depends on the scatter order. Call it `r`. Its expert is 0, whose offset is zero. With ordinal 50, the two stores target element 50, byte offset 200 in their respective Int32 and FP32 arrays. At that position the ID is `r` and the weight is 0.75. Invalid IDs get neither an ordinal nor a store.

![The original weight at route r moves to sorted position 50. Down uses both entries at position 50 and restores the result to route r.](../../../../../assets/01-gpu-programming/15-bf16-moe/prefil/04-sorted-weights/prefill.svg)

## Reuse the coefficient in down

The example uses tiles of `64 × 32 × 128` and four row waves. Eight workgroups of 256 threads compute the gate and up projections. The gate and up dots are 2 and 4. BF16 SiLU gives 1.7578125, so `activated[50, 0]` is 7.03125.

Down uses 32 workgroups of 256 threads. Workgroup 4, wave 7 covers sorted row 50 and channel 83. Both metadata loads now use `start + row = 0 + 50`.

```python
route = sorted_ids[start + row]
scale = sorted_weights[start + row]
weighted = (value * scale).to(fx.BFloat16)
c[route, channel] = weighted
```

The dot is 7.03125. Applying 0.75 and rounding gives **5.28125** at element `r * 256 + 83` of the contribution buffer. The final grid of `(2, 70)` workgroups adds both slots in FP32. Slot 1 contributes zero, so every token returns 5.28125 at channel 83.

## Check the trade-off

The extra array costs four bytes per route, 560 bytes in this example and 256 KiB for 8,192 top-8 tokens. Down can reuse a coefficient across all hidden channels. The worklist still takes four launches and the complete graph seven. No configuration argument was added. In the [counter run](../results/counters-04.csv), down still used 104 VGPRs per lane at 8,192 tokens.

On Radeon 8060S with FlyDSL 0.4.1, [2,048 balanced tokens](../results/graphs-04.json) fell from 11.692 to 11.424 ms per complete graph. The 8,192-token skewed case fell from 29.510 to 29.275 ms. [All eight cases](../README.md#measurements) also passed with a different measurement order and with FlyDSL 0.5.5.

## Practice

Open [practice.py](practice.py).

1. In TODO 1, fill in `coefficient` from the original weight vector using the unsorted route number. For the route placed at row 50, read 0.75.
2. In TODO 2, fill in `scale` from the sorted vector using the tile start and local row. Its value at position 50 must still be 0.75.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/prefil/04-sorted-weights/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/prefil/04-sorted-weights/solution.py
```

The starter reports `Practice not finished`. The checker changes the slot-0 coefficients in place and verifies every sorted weight against the ID at the same position. It also checks the final output, partial tiles, duplicate choices, invalid IDs, misaligned storage and caller-provided buffers.

## Review

Why does down use the sorted index for the two reads but the original route number for its store?

<details><summary>Answer</summary>

The worklist is grouped by expert. The next kernel sums the slots of a token in their original order, so it expects the contribution for route `r` in row `r`. The ID restores that destination. The coefficient already belongs to the sorted row.

</details>

[AMD WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous](../03-reuse-rows/README.md) · [Track](../README.md) · [Next · Adaptive dispatch](../../06-adaptive-dispatch/README.md)
