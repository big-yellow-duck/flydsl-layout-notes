# Decode · a few rows per expert

A Qwen4 decode step with 64 tokens has 512 route slots. Those slots can be spread across well over a hundred experts. Padding every live expert to 16 rows spends much of the matrix instruction on repeats.

Start with [05 · Packed dots](05-packed-dots/README.md). Follow a 16-element K group through weights, activation pairs and the lane reduction. The gate and down dots each handle up to four rows. This lesson compares against [04 · Half-wave loads](../04-half-wave-loads/README.md) on seven recorded calls from one to 97 tokens.

| When to branch | Follow | What to watch |
| --- | --- | --- |
| Most experts have a single row | [Small decode](small/README.md) | Palette cost, redundant arithmetic and the ordering of column panels |
| Several rows can use the same weights | [Batched decode](batched/README.md) | Different worklists for the two projections and the count at each expert |

The benchmark selects a kernel using the token count before graph capture. In the sorted versions, the GPU reads the live expert counts inside the graph. The [timings](../results/README.md) show where a different choice starts to pay off.

[Previous · Half-wave loads](../04-half-wave-loads/README.md) · [W4A16](../README.md) · [Next · Packed dots](05-packed-dots/README.md)
