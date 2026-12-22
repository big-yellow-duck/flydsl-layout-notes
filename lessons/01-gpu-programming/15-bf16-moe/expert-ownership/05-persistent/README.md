# 05 · Reuse workers across expert tiles

The prefill worklist is unchanged. A bounded grid now reuses each worker’s LDS allocation and WMMA plans across several descriptors. This is a static strided schedule. It has no global task cursor or cross-block wait.

## Trace worker 3

For 337 tokens with IDs `[0, 1, 0]`, experts 0 and 1 receive 674 and 337 rows. Their tile counts are 43 and 22. The Radeon 8060S reports 20 compute units, giving 20 workers in this test. This cap controls the grid size. Hardware determines where each worker runs.

![Work assignment for the example](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/05-persistent/ownership.svg)

```python
for task in range(fx.block_idx.x, tile_count[0], WORKERS):
    expert = tiles[task, 0]
    start = tiles[task, 1]
    rows = tiles[task, 2]
```

Worker 3 reads descriptors 3, 23, 43 and 63. At descriptor 43 it switches to expert 1 and compact row 674. It must select new weights, reset accumulators and finish reading the previous activation before reusing LDS.

## What the cap costs

The four setup launches and final combine remain. The expert grid can be much smaller than the number of tasks. One 32-lane wave per worker can leave the GPU underoccupied, especially if several workers finish early. Compare the [timings](../README.md#measurements) with the previous grid before choosing the cap.

## Practice

In [practice.py](practice.py), fill in TODO 1 for `workers`. Limit the worker count by both the reported compute units and the descriptor capacity. The capacity is the first extent of the tiles buffer in storage. Compare with [solution.py](solution.py) after trying the exercise.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/05-persistent/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/05-persistent/solution.py
```

The starter reports `Practice not finished`. A completed run checks the Torch reference, odd widths, duplicate selections, invalid IDs and preallocated buffers. The trace should store `5.28125` at `contributions[1, 1, 0]` and return `[0.73046875, 5.28125, 4.28125]`.

## Review

Can two workers process the same descriptor?

<details><summary>Answer</summary>

No. Each worker owns one remainder modulo WORKERS. Those sets are disjoint and together cover every live descriptor.

</details>

[Previous](../04-prefill/README.md) · [Track and sources](../README.md) · [Next](../06-mega-moe/README.md)
