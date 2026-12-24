# RDNA 3 · Decode directly into a routed dot

The [standalone decoder](../../format/README.md) makes a BF16 matrix for each route. Here each route also supplies a BF16 activation vector. Compute one FP32 dot per output channel. The first comparison includes the cost of reading the materialized matrix back from memory.

```python
out = project_experts(packed, scales, factors, routes, activations)
```

The checkpoint views and route IDs are the same as in [lesson 03](../../format/03-wide-loads/README.md). Activations have shape (R, K), output has shape (R, N). Invalid routes produce zeros. Each block has four waves. One wave owns one row, and lane j handles K16 groups j, j + 32 and so on. All lanes participate in the reduction. In the small example, activations 18 and 19 are both 1. The selected pair [1, −3] produces −2.

| Comparison | Weight handling | Median latency saved |
| --- | --- | ---: |
| Baseline | Run lesson 03 and then the same packed BF16 dot | — |
| [04 · Inline dot](04-inline-dot/README.md) | Decode a K16 group in registers using arithmetic | 84.68% over baseline |
| [05 · Register lookup](05-register-lookup/README.md) | Permute bytes into FP32 magnitude fields | 19.20% over 04 |
| [06 · Route palettes](06-route-palettes/README.md) | Build the scaled BF16 table and consume it | 48.92% over 05 |

Each percentage compares matching outputs on the [20 paired cases](../../../../../../experiments/nvfp4-moe-format/README.md). Timings end after the K reduction. They exclude gate activation, the second projection and top-k combination. The next [W4A16 track](../w4a16/README.md) introduces those operations and reuse across routes.

[Shared format](../../format/README.md) · [RDNA 3](../README.md) · [First projection](04-inline-dot/README.md)
