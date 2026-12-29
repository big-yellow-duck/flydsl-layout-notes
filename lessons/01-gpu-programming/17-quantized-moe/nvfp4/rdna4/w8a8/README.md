# RDNA 4 · W8A8 routed experts

Use [01 · Routed matmul](01-routed-matmul/README.md) to trace a single projection or [08 · Selector](08-selector/README.md) to run the tuned full layer. The only persistent weight inputs are the NVFP4 checkpoint bytes, their E4M3FN block scales and the FP32 expert factors. W8A8 describes the FP8 operands consumed by the matrix and dot instructions.

## Where each value lives

Let T be the token count, H the hidden width, E the number of experts, I the intermediate width and S the slots per token. Flatten a slot to `r = t * S + s`. Its expert is `topk_ids[t,s]`.

| Step | Result | Scale or rounding |
| --- | --- | --- |
| [Format 04](../format/04-fp8-experts/README.md) | Exact FP8 expert codes | One E4M3FN scale per 16 adjacent K values |
| [01 · Projection](01-routed-matmul/README.md) | FP32 at the original route | One dynamic FP8 scale per input token |
| [02 · Gate/up](02-gate-up/README.md) | Activated BF16 vector of width I | BF16 gate and up, then the chosen activation |
| [03 · Down](03-down-reduction/README.md) | BF16 contribution of width H | Fresh FP8 scale per activated route and one router coefficient |
| [03 · Reduction](03-down-reduction/README.md) | BF16 tensor [T,H] | Sum contributions in FP32 and round once |

The [packed implementation](04-packed-wmma/README.md) keeps the same boundaries. Grouped worklists use sorted positions internally. Repeated IDs keep their own coefficients. A negative or out-of-range ID contributes zero.

## Run the layer

```python
from solution import moe_nvfp4

out = moe_nvfp4(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, activation="silu")
```

Use a standalone solution from lesson 03 onward. [Tensor shapes and dtypes](03-down-reduction/README.md) are shared. Use contiguous, 16-byte aligned tensors on one gfx1201 with autocast disabled. Widths are multiples of 64 through 8,192. The examples check E ≤ 1,024, S ≤ 32, EHI < 2³¹ and TS × max(H,I) < 2³⁰ to bound their indexing. The teaching versions that expand every expert require additional memory.

| When to start here | Lesson |
| --- | --- |
| A token selects only a handful of experts. | [05 · Direct FP8 dot4](05-direct-decode/README.md) |
| A small batch reuses some experts. | [06 · Grouped rows and split-K](06-batched-decode/README.md) |
| A long prompt supplies many rows per expert. | [07 · Shared WMMA tiles](07-prefill/README.md) |
| One caller must handle all of these. | [08 · Measured dispatch](08-selector/README.md) |

[RDNA 4 course](../README.md) · [Reproduce the comparisons](../../../../../../experiments/nvfp4-moe-rdna4/README.md) · [Results by shape](../../../../../../experiments/nvfp4-moe-rdna4/timings.md)
