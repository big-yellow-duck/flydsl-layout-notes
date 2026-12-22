# 03 · Split an expert across route windows

One popular expert can keep a single block busy while other blocks exit. The grid now assigns a block to each pair of expert and route window. Each block owns both projections for the matching routes in its window. A separate reduction finishes the token rows.

## Decode a block

The skew fixture has 67 tokens, four experts and three slots per token. Every token selects `[0, 1, 0]`. The duplicate deliberately exercises two independent slots using the same expert. The 201 routes need two 128-route windows, so the expert grid launches eight blocks.

![Work assignment for the example](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/03-expert-tiling/ownership.svg)

```python
windows = fx.ceildiv(T * TOP_K, WINDOW)
block_layout = fx.make_ordered_layout((E, windows), (1, 0))
block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
```

Block 1 decodes to expert 0 and window 1. Route 128 is token 42, slot 2. That route is the first match in this block. Its other expert-0 slot is route 126, processed by block 0. Each block writes to a distinct position in `contributions[42, :, :]`.

## Count the work

The first block processes six WMMA batches for 85 rows and the second processes four for 49 rows. Together they require ten tiles. Compacting all 134 matches first would need nine. Splitting improves the available parallelism at the cost of an additional partially occupied tile in this example.

## Practice

In [practice.py](practice.py), fill in TODO 1 for `begin`. Convert the second block coordinate to the first route ID in its window. Block 1 starts at route 128 in the example. Compare with [solution.py](solution.py) after trying the exercise.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/03-expert-tiling/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/03-expert-tiling/solution.py
```

The starter reports `Practice not finished`. A completed run checks the Torch reference, odd widths, duplicate selections, invalid IDs and preallocated buffers. The trace should store `5.28125` at `contributions[1, 1, 0]` and return `[0.73046875, 5.28125, 4.28125]`.

## Review

Could the two blocks add directly to the same token without coordination?

<details><summary>Answer</summary>

No. Separate slot stores avoid write conflicts. The combine launch reads each slot after both producers finish.

</details>

[Previous](../02-fused-expert/README.md) · [Track and sources](../README.md) · [Next](../04-prefill/README.md)
