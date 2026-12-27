# 05 · Compute Inkling relative bias inside the attention tile

Inkling 2 Mini's local layers use a learned relative score and a per-token sink. The score combines the scaled QK dot product with a dot product between a separate, clipped query vector R and a projection column indexed by distance. The sink adds a score with a zero value vector. It changes the softmax denominator shared by all live keys.

## Follow the first live key

The fixture has 35, 2, and 0 live tokens with 16-token pages and a 17-token window. Its first request ends at position 34. The first visible key is position 18, in logical page 1 at offset 2. Its relative distance is 16. It uses column 16 of the original `(16, extent)` projection while the next key uses column 15.

![The visible window selects relative projection columns](../../../../assets/01-gpu-programming/16-attention/05-inkling-relative-bias/relative-window.svg)

The input prologue clips Q and R and applies the short convolution to K/V. One wave owns each query head or K/V convolution stream. The prologue writes the new K/V row to the attention cache and the raw projection to the convolution cache. Its outputs feed the paging and WMMA kernel introduced in the previous lesson.

Inside each attention tile, `relative_coordinate` maps a query position and a key position to a column of the original projection. `None` retains all 16 channels. The tile uses this column in a third WMMA operation, `R @ relative_projection`. Round the relative scores to BF16, add them to the content scores, then compute the online softmax. The merge starts its denominator with the sink contribution and its numerator with zero, then applies the per-channel sigmoid gate.

Inkling 2 Mini uses 24 query heads, 8 K/V heads, 128 channels per head, and a 1,024-token window. The selected launch keeps Q in registers and merges four splits in parallel within a wave. At small batches, fewer pages per split give the GPU more independent work. At larger batches, each block processes more pages and writes fewer partials. The 8,193-token fixture also exercises a window starting inside a page. The benchmark includes input clipping, convolutions, both cache writes, relative-score computation, and the merge. [Full graph timings](../results/README.md)

## Practice

1. Fill `r_factor` with the L2 clipping factor for the 16 relative-query channels.
2. Fill `earlier` with the earlier logical token position selected by the convolution tap.
3. Fill `relative_coordinate` with the two-axis slice coordinate. For query position 34 and key position 18 it should return `(None, 16)`.

The checker compares the output and both caches against an independent dense calculation. It poisons expired K/V entries at the left window boundary. [Practice](practice.py) · [Solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/16-attention/05-inkling-relative-bias/practice.py
pixi run python lessons/01-gpu-programming/16-attention/05-inkling-relative-bias/solution.py
```

<details><summary>What does increasing the sink logit do?</summary>

It increases the denominator by shifting probability mass to the zero value vector. The score order of the live keys stays the same, but their total weight falls.

</details>

[Previous · WMMA paged decode](../04-wmma-paged-decode/README.md) · [Attention](../README.md) · [Inkling 2 Mini model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) · [Draft vLLM RDNA path](https://github.com/vllm-project/vllm/pull/70848) · [Next · Quantized MoE](../../17-quantized-moe/README.md)
