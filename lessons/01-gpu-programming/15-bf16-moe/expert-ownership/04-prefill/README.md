# 04 · Build a shared worklist for prefill

A grid of expert-window pairs scans each route once per expert. This lesson builds a worklist on the GPU and gives a fused workgroup each populated 16-row tile. The cost is four setup launches, followed by expert computation and combination.

## Follow 201 routes

Use 67 tokens with IDs `[0, 1, 0]` per token. The histogram is `[134, 67, 0, 0]`. The prefix sums give row offsets `[0, 134, 201, 201]` and tile counts `[9, 5, 0, 0]`.

![Work assignment for the example](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/04-prefill/ownership.svg)

| Launch | Data produced |
| --- | --- |
| Clear | Zero the per-expert counts for this call. |
| Count | Each valid route adds one to its expert’s count. |
| Index | Compute row offsets, clear scatter cursors and emit descriptors. |
| Scatter | Atomic increments give each route a unique row in its expert range. |

## Read a descriptor

The projection grid uses an upper bound so the CPU never reads the dynamic tile count. Only the first 14 descriptors are populated in this example. Descriptor 8 contains `[0, 128, 6, 0, 9]`. The last two fields describe the expert’s tile run, retained for comparison with [grouped WMMA](../../01-grouped-wmma/README.md).

```python
expert = tiles[task, 0]
start = tiles[task, 1]
rows = tiles[task, 2]
```

The first valid row reads `compact[128]`. Its original route can change between calls because different lanes win the scatter atomics. Down restores the original token and slot before storing. The last ten WMMA rows are padding and never write results.

## Practice

In [practice.py](practice.py), fill in TODO 1 for `start`. Read the first compact row from the current descriptor. Expert 0’s ninth tile starts at row 128. Compare with [solution.py](solution.py) after trying the exercise.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/04-prefill/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/04-prefill/solution.py
```

The starter reports `Practice not finished`. A completed run checks the Torch reference, odd widths, duplicate selections, invalid IDs and preallocated buffers. The trace should store `5.28125` at `contributions[1, 1, 0]` and return `[0.73046875, 5.28125, 4.28125]`.

## Review

Why does expert 1 begin at row 134 rather than 144?

<details><summary>Answer</summary>

Only live routes occupy the compact list. The ten extra WMMA rows are zero-filled in LDS.

</details>

[Previous](../03-expert-tiling/README.md) · [Track and sources](../README.md) · [Next](../05-persistent/README.md)
