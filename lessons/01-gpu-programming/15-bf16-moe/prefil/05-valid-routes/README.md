# 05 · Skip per-slot ID checks when every route is valid

[Sorted weights](../04-sorted-weights/README.md) finishes by adding the selected expert contributions for each token. An invalid ID has no contribution, so the reduction checks the expert ID before loading each slot. The worklist already tells us when **all** the slots are valid. In that case the entire grid can use the same shorter loop.

## Count the routes during replay

Use `_row_example()` in [solution.py](solution.py). It gives 70 tokens, two experts and two slots. The contiguous BF16 input has shape `(70, 256)`. Each row starts with 2 followed by zeros. Gate/up is `(2, 128, 256)` and down is `(2, 256, 64)`, both contiguous BF16. The Int32 IDs and FP32 weights have shape `(70, 2)`. Each token selects experts `[0, 1]` with weights `[0.75, 0.25]`.

Flatten a route as `2 * token + slot`. The worklist counts each in-range ID, including repeated choices. The last expert knows its exclusive prefix `start` and its own count `size`. In the one-block index launch, thread 1 writes both totals.

```python
if expert == E - 1:
    tile_count[0] = first_tile + num_tiles
    valid_routes = start + size
    tile_count[1] = valid_routes
```

With 64 rows per tile, each expert has one full tile and a tail of six. The first entry is four tiles and the second is `70 + 70 = 140` valid routes. The graph rebuilds both totals from the current IDs before each reduction.

![The two runs have the same tile count. Totals of 140 and 138 routes select different loops and give different results at channel 83.](../../../../../assets/01-gpu-programming/15-bf16-moe/prefil/05-valid-routes/prefill.svg)

## Follow token 0, channel 83

The gate/up and down projections use `Config(64, 32, 128, row_waves=4)`. Eight and 32 workgroups of 256 threads execute the two launches. In expert 0, the weights from input channel 0 to gate row 0 and up row 64 are 1 and 2. The down weight from activated channel 0 to channel 83 is 1. Every other weight is zero. Gate 2 and up 4 give BF16 activation 7.03125. Multiplying by 0.75 and rounding gives 5.28125 in slot 0. Expert 1 contributes zero.

The output grid has shape `(2, 70)` with 128 threads per block. In block `(0, 0)`, thread 83 reads channel 83 from the contribution buffer, a contiguous BF16 matrix of shape `(140, 256)`. For slots 0 and 1 the element offsets are 83 and 339.

```python
all_valid = tile_count[1] == T * TOP_K
if all_valid:
    for slot in fx.range_constexpr(TOP_K):
        route = token * TOP_K + slot
        contribution = contributions[route, channel].to(fx.Float32)
        total = total + contribution
```

Here `140 == 70 * 2`. The loop adds 5.28125 and 0 in FP32 and writes BF16 **5.28125** to `out[0, 83]`. The slot order and the rounding points are the same as in lesson 04.

## Remove two slots

In the same ID tensor, set `ids[0, 0] = -1` and `ids[69, 1] = 2`. Both IDs are outside `[0, 2)`. Now the worklist records `[4, 138]`. All threads take the guarded loop. Thread 83 skips slot 0, reads zero from slot 1 and stores **0**. Token 69 keeps its nonzero contribution. The checker fills the two missing rows with NaNs to catch accidental use of stale data.

Restoring the IDs gives `[4, 140]` again. An expert can receive zero routes while all slots are valid. The test only asks whether the valid count matches the number of slots. It needs no host read, extra launch or extra workspace.

## Check the trade-off

In the [31-round comparison](../results/graphs-05.json) on AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1, the 8,192-token skewed median fell from 29.006 to 28.644 ms. The default vLLM Triton graph took 29.694 ms. The smallest gain over lesson 04 came at 1,024 balanced tokens, from 10.472 to 10.447 ms with 17 of 31 paired wins. All eight cases passed [two further comparisons](../README.md#count-valid-routes-once). The timing covers all seven launches. Each synthetic route in these timed cases has a valid expert ID. If a single ID is invalid, every output uses the guarded loop and pays for the extra test.

The [counter report](../results/counters-05.csv) separates the final reduction from the full graph. On the second instrumented call with 8,192 random tokens both reductions launched 524,288 waves. The instruction count fell from 117,964,800 to 66,060,288, or 225 to 126 per wave. Fetch volume barely changed because both read the same BF16 contributions. The change removes work in the last launch. The two matrix projections still account for most of the graph time.

## Practice

Open [practice.py](practice.py). The reduction appears before the worklist code in the file. The launcher runs them in dependency order.

1. In TODO 1, compute `all_valid` from the valid route total, `T` and `TOP_K`. The scaffold supplies both summation loops. The first and third examples use the shorter loop.
2. In TODO 2, compute `valid_routes` using `start` and `size` in the last expert's thread. Expect 140, 138 and 140 in successive calls.

```bash
p=lessons/01-gpu-programming/15-bf16-moe/prefil/05-valid-routes
pixi run python "$p/practice.py"
pixi run python "$p/solution.py"
```

The starter reports `Practice not finished`. The completed checker verifies both reduction paths, changing coefficients, repeated choices, empty inputs, partial tiles, misaligned buffers and the full output against the Torch reference.

## Review

Why would testing `tile_count[0] == 4` be unsafe in this example?

<details><summary>Answer</summary>

Both 70 and 69 routes take two tiles at 64 rows per tile. The tile count stays at four after removing the two routes, but down never writes their contributions. Only the second entry gives the exact number of valid slots.

</details>

[AMD WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous](../04-sorted-weights/README.md) · [Track](../README.md) · [Next · Adaptive dispatch](../../06-adaptive-dispatch/README.md)
