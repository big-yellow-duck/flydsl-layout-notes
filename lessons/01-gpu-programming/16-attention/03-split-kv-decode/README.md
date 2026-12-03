# 03 · Split paged K/V and merge softmax partials

The previous wave walks an entire context for one query head. Here one wave reads a K/V row for the entire query-head group. Long contexts are also divided into independent ranges of logical pages so more blocks can work on one request. A second kernel merges their partial results.

## Follow three splits of the same request

The fixture has two K/V heads, six query heads, and 32 channels per head. Request 0 has nine tokens and a page-table row of `(5, 2, 1)`. With `pages_per_split=1`, block `(split=2, kv_head=0, request=0)` selects logical page 2. Its wave reads the sole live token at row 0 of physical page 1 for query heads 0 through 2.

![Three partials cover the nine live tokens](../../../../assets/01-gpu-programming/16-attention/03-split-kv-decode/merge-partials.svg)

Each wave keeps one numerator, denominator, and maximum per query head. The split kernel writes its maximum and denominator to `(B, H, splits, 2)` and its channel numerators to `(B, H, splits, D)`. A zero denominator identifies empty splits.

```python
next_maximum = fx.maximumf(running_maximum, split_maximum)
running_weight = fx.exp2(running_maximum - next_maximum)
split_weight = fx.exp2(split_maximum - next_maximum)
```

These weights convert the two frames into a common frame. The merge rescales both the numerator and denominator before adding them. It divides and applies the gate after the final merge. When one split covers the context, the first kernel writes the gated result directly.

## Practice

1. Fill `first_page` with the first logical page of the current split.
2. Fill `split_weight` with the conversion from its local maximum to the merged maximum.

The checker compares three split widths, including a single-pass path, against dense attention. [Practice](practice.py) · [Solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/16-attention/03-split-kv-decode/practice.py
pixi run python lessons/01-gpu-programming/16-attention/03-split-kv-decode/solution.py
```

<details><summary>When do more splits reduce latency?</summary>

Additional splits expose independent blocks when the batch has few requests or K/V heads. Each split also writes a partial vector that the merge must read. The best width depends on available compute units, live context lengths, and batch size.

</details>

[Previous · Paged GQA](../02-paged-gqa-decode/README.md) · [Attention](../README.md) · [Next · WMMA paged decode](../04-wmma-paged-decode/README.md) · [AITER Unified Attention](https://github.com/ROCm/aiter/blob/main/aiter/ops/triton/attention/unified_attention.py)
