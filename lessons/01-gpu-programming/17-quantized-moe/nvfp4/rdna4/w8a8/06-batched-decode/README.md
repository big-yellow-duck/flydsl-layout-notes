# 06 · Group short batches and split K

A batch of 64 top-8 tokens gives 512 routes. With 256 experts this averages two rows per expert. With 128 experts it averages four. The best gate/up kernel and the best down kernel can differ because the two projections have different K widths.

This branch of [packed WMMA](../04-packed-wmma/README.md) covers M = 32, 64 and 128 on the five measured geometries. Use [the BF16 layer API](../03-down-reduction/README.md) in the [standalone solution](solution.py).

## Build a worklist

Imagine routes with IDs `[2,0,2,-1,1,2]`. One valid grouped order is `[1,4,0,2,5]`. The first two experts have one live row each. Expert 2 occupies sorted positions 2–4. For two-row tiles its descriptors are `(2,2,2)` and `(2,4,1)`, each giving an expert, start position and live count.

![Expert 2 uses two descriptors for three routes after removing the invalid slot.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/06-batched-decode/worklist.svg)

Look up the model in `_PRESETS` and inspect the last element of the finish settings. When it selects `_launch_front_impl`, one workgroup builds the list. Other workgroups in the same grid can convert the BF16 input tokens to FP8. The scan keeps a separate prefix for live rows and packs the two tile counts into the low and high 16 bits of a second prefix.

For example, if an expert has 19 live rows, a gate tile height of 16 needs two descriptors and a down tile height of 32 needs one. This expert contributes `2 + 65536 * 1` to the packed scan. Subtract the two counts from the inclusive prefix to find its first output descriptor in each list. Counts and offsets come from the current IDs on every replay.

The fallback worklist can pack the row count and both tile counts into one 32-bit prefix for up to 1,024 slots and fewer than 1,024 experts. It assigns 11 bits to live rows and 10 bits to each projection's tile count. At least two rows fit in a tile, so 1,024 slots cannot produce 1,024 tiles with fewer than 1,024 experts. Larger calls can use separate histogram, prefix and placement launches.

## Split K across waves

A `striped` projection gives each wave a different part of K for the same rows and output channels. Consider the gate/up projection for Qwen3.8. It has K = 2,560. With 64 inputs per chunk and eight waves there are 40 chunks and five iterations. In the interleaved layout, wave j takes chunk `8 × iteration + j`.

| Wave | Chunks | K range in its first chunk |
| ---: | --- | --- |
| 0 | 0, 8, 16, 24, 32 | 0–63 |
| 1 | 1, 9, 17, 25, 33 | 64–127 |
| 7 | 7, 15, 23, 31, 39 | 448–511 |

Each chunk needs **four** K16 partials for each output. Each has its own scale, so a wave applies those four scales before adding its contributions. Once all eight waves finish, combine their FP32 accumulators through shared memory. Only then apply the token and expert factors, round to BF16 and compute the activation. Applying SiLU to each wave's partial sum would give a different answer.

## Choose down independently

The same model's down projection has K = 640, or ten chunks. With eight waves, only waves 0 and 1 would have a second chunk. The `panel` path gives different output rows or columns to different waves instead. The [next lesson](../07-prefill/README.md) explains how the waves can still share their input data. The slot's position in the compact list stays the same across both projections.

An expert with three rows can still use a 16-row WMMA fragment. For input lanes beyond the last live row, `_stripe_impl` repeats the last valid address. Stores use the live row count. Only three rows reach the next stage. This explains why the selector times complete calls, including the costs of grouping rows and combining partial sums.

### Measure how many rows are useful

The [recorded uniform draw](../../../../../../../experiments/nvfp4-moe-rdna4/grid.csv) for Qwen4 at M = 64 has 512 routes to 222 active experts. The busiest expert receives just six rows. If a projection issues one 16-row fragment for each active expert, it computes **3,552** rows. Only 512 / 3,552 = **14.41%** of those rows contribute to the result.

The same reuse also saves reads. Fetching the gate, up and down weights and block scales once per route would require 512 × 1,769,472 bytes. Sharing those reads within each expert reduces the minimum to 222 × 1,769,472 bytes. This tradeoff explains why a mostly empty WMMA tile can win over direct dots. The [paired tests](../../../../../../../experiments/nvfp4-moe-rdna4/branches.csv) include grouping, both projections and the weighted sum.

## Practice

For K = 512, there are eight K64 chunks. With SPLIT = 4 and interleaved ownership, wave 0 owns chunks 0 and 4. Wave 3 owns 3 and 7. Use the thread index to find the wave and complete the interleaved assignment in [practice.py](practice.py). Check what the last wave should do if K is only 448.

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/06-batched-decode
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

[Paired measurements](../../../../../../../experiments/nvfp4-moe-rdna4/README.md) · [Prefill](../07-prefill/README.md) · [Selector](../08-selector/README.md)
