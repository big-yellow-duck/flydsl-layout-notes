# 01 · Assign an expert and a route window to each wave

The [naive kernel](../../00-naive/README.md) uses many blocks for one token. Here the gate/up grid launches one 32-lane wave per expert and 128-route window, and the down grid repeats that assignment. A third launch combines the weighted results. The same expert matrix can supply up to 16 token rows per WMMA tile.

## Decode the window

For the skew fixture, 67 tokens select three slots each, so there are 201 routes. Each of four experts gets two windows. The gate/up and down grids each launch eight blocks.

```python
windows = fx.ceildiv(T * TOP_K, WINDOW)
block_layout = fx.make_ordered_layout((E, windows), (1, 0))
block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
```

Block 1 selects expert 0 and window 1. Its first route is 128, which maps to token 42, slot 2. Block 0 processes that token’s first two slots. The blocks write distinct slots, including when a token selects the same expert twice.

## Gather the rows

Use the three tokens in `trace_inputs()`. Their expert IDs are `[[0, 1], [1, 0], [0, 2]]`. Route IDs enumerate the slots in row-major order. Block 0 wants expert 0, so lanes 0, 3 and 4 mark their route IDs in LDS. Each lane checks four positions in a 128-route window. A bound check skips positions past the end.

![Work assignment for the example](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/01-expert-wmma/ownership.svg)

Lane 0 packs the marked positions into `compact` and records the number of matches. In this example `compact[1] = 3`. Use the route layout to recover token 1 and slot 1. The A tile gets the value 2 from that token. Blocks for empty experts run zero batches.

```python
route = compact[start + row]
token = fx.get_scalar(fx.idx2crd(route, route_layout)[0])
```

## Reuse the input fragment

The wave stages 16×16 BF16 tiles in LDS. Lane 3 starts at row 0, column 3 and moves forward by 32 elements on each repeat. Out-of-bounds entries become zero. The WMMA copy plans repartition these tiles into per-lane registers. Both gate and up use the same `a_reg`.

```python
fx.gemm(atom, accum, a_reg, b_reg, accum)
stage_weights(b_lds, up_matrix, n_base, k_base, I, H)
fx.gemm(atom, up_accum, a_reg, b_reg, up_accum)
```

The gate launch applies SwiGLU to matching accumulator elements and stores a BF16 activation at the original route. Down gathers that activation by route, applies the slot weight after the dot product and stores the rounded result. Every expert scans the IDs twice, even when only a few experts are active.

## Practice

In [practice.py](practice.py), fill in TODO 1 for `begin`. Convert the second block coordinate to a scalar and multiply it by the route window width. Check that block 1 starts at route 128 for the 201-route example. Compare with [solution.py](solution.py) after trying the exercise.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/01-expert-wmma/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/01-expert-wmma/solution.py
```

The starter reports `Practice not finished`. A completed run checks the Torch reference, odd widths, duplicate selections, invalid IDs and preallocated buffers. The trace should store `5.28125` at `contributions[1, 1, 0]` and return `[0.73046875, 5.28125, 4.28125]`.

## Review

Why can the second kernel rebuild the route list?

<details><summary>Answer</summary>

The activation is indexed by the original token and slot. A different compact row order still selects the same activation.

</details>

[Previous](../../00-naive/README.md) · [Track and sources](../README.md) · [Next](../02-register-weights/README.md)
