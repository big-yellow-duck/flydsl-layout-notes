# 06 · Give every WMMA lane a valid input row

[Column waves](../05-column-waves/README.md) keeps several waves busy on one expert. The input gather still branches on a common case. With 16 tokens picking eight different experts each and no overlap between tokens, every active expert has just one real row in a 16-row WMMA tile. We can repeat a real row in the padding lanes. The store masks already discard those results.

## Follow a padding lane

Use `_column_example()` from [solution.py](solution.py). Its contiguous BF16 inputs have shapes `(3, 128)`, `(4, 128, 128)` and `(4, 128, 64)`. Token column 0 contains `[1, 2, 3]`. Other token columns are zero. The Int32 IDs are `[[0, 1], [1, 0], [0, 2]]`, with FP32 weights `[[0.5, 0.5], [0.25, 0.75], [0.25, 0.75]]`. Read the last axis contiguously in each tensor.

The first launch has four 128-thread workgroups. Expert 0 sees routes `[0, 3, 4]` in that order and runs one batch with `first = 0` and `count = 3`. Each of its four waves needs the same A rows. On gfx11, lanes 3 and 19 both ask for row 3. That row is just past the end of the list.

![Rows 0, 1 and 2 gather routes 0, 3 and 4. Padding row 3 also gathers route 4 and skips the store.](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/06-clamped-gather/ownership.svg)

```python
row = lane % MMA
source_row = fx.min(row, count - 1)
idx = indices[first + source_row]
token_idx = fx.get_scalar(fx.idx2crd(idx, route_layout)[0])
```

Both lanes use source row 2. Route 4 decodes to token 2, slot 0. At K stage 0 they read elements 256–271 of the contiguous token matrix, starting with the value 3. All 32 lanes now execute the same copy on a full K tile. A batch only starts when there is at least one match, so `count - 1` is safe. An empty window executes no gather. The partial-K path still stages guarded elements in LDS.

## Keep the output coordinates

Only the **load** uses `source_row`. WMMA assigns output coordinates independently. The activation and down stores test the original output row against the real row count. Row 3 cannot overwrite row 2.

For compact row 1, route 3 selects token 1. Expert 0 multiplies its value 2 by gate and up weights 1 and 2. BF16 SiLU gives 1.7578125 and the product with up is 7.03125. Down channel 83 has weight 1 on this intermediate channel. The route coefficient 0.75 gives a BF16-rounded contribution of 5.28125. The second launch reduces slots and returns `[0.73046875, 5.28125, 4.28125]` at channel 83.

## Measure the cost of padding

On Radeon 8060S, [16 balanced tokens](../results/README.md) went from 4.988 to 4.413 ms. The complete call's `SQ_INSTS_LDS_sum` fell from 1,628,096 to 1,103,936. Fetch volume stayed close to 795,000 KiB. The repeated loads trade extra lane work for a uniform gather. The profiler counts operations across both kernels. It does not measure the duration of the branch in isolation.

The launch shape and `waves=` choices are unchanged. With 16 skewed tokens, replay time fell from 1.879 to 1.309 ms. See the [counter samples](../results/counters.csv) for both distributions.

## Practice

In [practice.py](practice.py), complete TODO 1 for `source_row`. Keep every in-range row unchanged and map padding to the last real row. The scaffold supplies `row` and the nonzero batch `count`. Check both lane 19 with three matches and lane 0 with one match.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/06-clamped-gather/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/06-clamped-gather/solution.py
```

The starter reports `Practice not finished`. A completed run checks the `column_83` result, one to four waves, odd widths, misaligned inputs, multiple batches, invalid and repeated expert IDs and caller-owned buffers against Torch.

## Review

Could we clamp the output row in the same way?

<details><summary>Answer</summary>

Clamping a store would give several output coordinates the same destination. Keep the original row and skip a store when that row is padding.

</details>

[AMD's WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous](../05-column-waves/README.md) · [Track](../README.md) · [Next](../07-route-ranks/README.md)
