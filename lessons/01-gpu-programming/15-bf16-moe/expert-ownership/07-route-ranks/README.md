# 07 · Assign batches by the rank of each matching route

[Clamped gather](../06-clamped-gather/README.md) leaves one thread packing every route in a window. A busy expert can also keep a single workgroup processing batch after batch. Give every matching route a zero-based rank. That number tells a lane both where to pack its route and which workgroup owns it.

## Count earlier matches

Use the `busy` case in [solution.py](solution.py) with `stripes=2`. Its contiguous tensors are BF16 tokens `(67, 256)`, gate/up `(4, 128, 256)`, down `(4, 256, 64)` and two `(67, 3)` routing arrays. The coefficients are FP32. The Int32 IDs start as `[0, 1, 0]` for each token. Slot 1 is invalid every fifth token, and the last token has three invalid IDs. Expert 0 therefore matches twice per valid token, even when the two routes carry different weights.

The 201 routes span two windows of 128. The projection grid has `4 * 2 * 2 = 16` workgroups of 64 threads. Each stripe is a workgroup that keeps every other batch of the same expert and window. Blocks 0 and 1 cover expert 0 in the first window. Their first waves both scan it in steps of 32 routes.

Follow route 50. The row-major routing layout maps it to token 16, slot 2. The first 32 candidates include 21 matches. In the next step, lane 18 sees route 50. There are 12 matching lanes below it.

```python
mask = fx.rocdl.ballot(fx.Int32.ir_type, fx.Boolean(valid).ir_value())
before = fx.Int32(fx.rocdl.mbcnt_lo(fx.Int32.ir_type, mask, fx.Int32(0).ir_value()))
rank = count + before
```

The ballot sets one bit for each valid match. On wave32, `mbcnt_lo` counts the set bits below the current lane. The rank is `21 + 12 = 33`. After placing the routes, every lane adds the same population count of the mask to `count`. In the partial window, out-of-range candidates load a safe ID and vote false. All lanes participate in the ballot.

## Pick a stripe and a local address

![Batches alternate between the two stripes. Route 50 is in the third batch and lands at local row 17 of stripe 0.](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/ownership.svg)

```python
owner = rank // ROWS % STRIPES
if valid & (owner == stripe):
    local = rank // (ROWS * STRIPES) * ROWS + rank % ROWS
    compact[local] = candidate
```

Here `ROWS = 16`. Rank 33 belongs to batch 2, so stripe 0 writes `compact[17] = 50`. The first batch on this stripe used positions 0–15. Rank 17 belongs to stripe 1 and puts route 26 at position 1. The workgroups have independent LDS arrays. Both write the total number of matches, 85, at `compact[64]`. Even a full window of matches fits, because each stripe gets at most 64.

After the barrier, stripe 0's second batch gathers token 16 at BF16 offset `16 * 256 = 4096`. Gate and up share this input. Down uses that batch's activation and the coefficient at `[16, 2]`. It restores the BF16-rounded weighted result to FP32 row 50, starting at element `50 * 256 = 12800`. The second launch sums all valid slots, including the separate contribution from route 48.

## Choose the work distribution

The new argument `stripes=` accepts 1, 2, 4 or 8. It defaults to eight for at least 128 experts and one otherwise. With a single token, each batch holds one match. Other batches hold eight matches for up to 128 routes and 16 beyond that. The physical WMMA tile always has 16 rows. A short logical batch lets another stripe take work sooner.

For the Qwen4 dimensions the original window starts at 128 and doubles to cover the routes, up to 4,096. Other shapes keep 128. The schedule depends on shapes alone, so replay can change the IDs. Extra stripes repeat the vote, including stripes with no projection work.

On the Radeon 8060S, [16 skewed Qwen4 tokens](../results/README.md) took 1.196 ms after ranking and 1.309 ms before. Across both launches the wave count grew from 768 to 4,352. On 64 balanced tokens, ranking reduced LDS instructions from 2,273,344 to 2,145,024 and replay time from 9.102 to 8.536 ms. The [experiments](../../../../../experiments/bf16-expert-ownership/README.md) include longer sequences where repeated expert reads become expensive.

## Practice

Open [practice.py](practice.py). The scaffold supplies `rank`, `ROWS`, `STRIPES` and the current stripe.

1. In TODO 1, compute `owner` from the batch number. Ranks 17 and 33 go to stripes 1 and 0.
2. In TODO 2, compute `local` from the number of complete cycles of stripes and the row inside the batch. The corresponding local indices are 1 and 17.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/solution.py
```

The starter reports `Practice not finished`. The completed exercise checks the busy input against Torch with multiple stripe counts, a full ballot, eight identical choices in one token, invalid IDs, partial windows, odd widths and caller-owned output. The [channel 83 trace](../05-column-waves/README.md) still returns `[0.73046875, 5.28125, 4.28125]`.

## Review

With two stripes, where does rank 49 go?

<details><summary>Answer</summary>

Batch 3 belongs to stripe 1. That stripe has already stored 16 rows, and this match is at offset 1 in its batch. Route 74 therefore goes to local row 17 in stripe 1.

</details>

Continue to [medium prompts](../../prefil/medium/README.md) to keep one activation tile in LDS while the grouped projections handle larger batches.

[AMD wavefront builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cross-arch/wavefront-builtins.html) · [LLVM population count](https://llvm.org/docs/LangRef.html#llvm-ctpop-intrinsic) · [Previous](../06-clamped-gather/README.md) · [Track](../README.md) · [Next](../../prefil/README.md)
