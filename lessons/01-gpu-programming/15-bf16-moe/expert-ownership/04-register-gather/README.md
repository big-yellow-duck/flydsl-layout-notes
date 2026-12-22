# 04 · Gather the WMMA A fragment in registers

The fused lesson stages the token tile in LDS so WMMA can redistribute values to lanes. On the gfx11 wave32 BF16 instruction, lanes in the two wave halves consume matching A rows. We can gather the complete row twice and avoid the staging barrier on a full K tile.

## Trace the lane pair

Use the `H = 64` case with at least four matches. On K stage 0, lanes 3 and 19 both need compact row 3, columns 0–15. They decode the same original route. On stage 1, both advance to columns 16–31.

![Lane ownership in the aligned gather](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/04-register-gather/ownership.svg)

```python
chunks = fx.flat_divide(matrix, (1, MMA))
src = fx.slice(chunks, (0, None, token_idx, base // MMA))
fx.copy(input_atom, src, gathered)
```

Each lane loads 16 BF16 values with two aligned 128-bit copies, or scalar copies if the start address is misaligned. Those values feed the A fragment for both projections. A lane whose compact row falls outside the batch supplies zeros. The partial-K path still goes through LDS.

## What stays in LDS

Only the full-width token gather changed. The activation for all I channels must still survive until down starts. The block also retains the route list and staging storage for odd dimensions. Check the [timing table](../README.md#measurements) for the cost of duplicate input reads versus the saved synchronization on gfx1151.

## Practice

In [practice.py](practice.py), complete TODO 1. Compute `row` for each lane using the 16-row WMMA extent. Lanes 3 and 19 must select the same row. Compare with [solution.py](solution.py) after trying the exercise.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/04-register-gather/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/04-register-gather/solution.py
```

The starter reports `Practice not finished`. A completed run checks the Torch reference, odd widths, duplicate selections, invalid IDs and preallocated buffers. The trace should store `5.28125` at `contributions[1, 1, 0]` and return `[0.73046875, 5.28125, 4.28125]`.

## Review

Why can both lanes load the same input without racing on the output?

<details><summary>Answer</summary>

WMMA assigns the output fragment independently of the A fragment. The C copy plan returns distinct output coordinates for each lane.

</details>

[Previous](../03-fused-expert/README.md) · [Track and sources](../README.md) · [Next](../../06-adaptive-dispatch/README.md)
