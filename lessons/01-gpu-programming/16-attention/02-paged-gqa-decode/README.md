# 02 · Decode one query head from paged K/V

Each request numbers its tokens in order. The page table translates that logical order into pages from a common cache pool. In grouped-query attention, several query heads read the same K/V head. This stage assigns one wave to one query head and one request.

## Translate a token into a cache coordinate

The fixture has three requests of lengths 9, 4, and 0, four query heads, two K/V heads, and `D=32`. The cache has shape `(physical_pages, 4, 2, 32)`. Follow request 0, query head 3, lane 5. It handles channel 5 of K/V head `3 // 2 = 1`.

![Logical-to-physical translation for token eight](../../../../assets/01-gpu-programming/16-attention/02-paged-gqa-decode/logical-page.svg)

Token 8 selects logical page 2 and its first row. `physical_page` comes from the request's block table. Slicing the cache with the physical page, row, and K/V head produces the channel view for the wave.

One wave computes each scaled QK dot product. The running maximum, denominator, and weighted numerator are per query. Scores in the kernel use base-two exponentials. When a new maximum arrives, `previous_weight` rescales both accumulated quantities into the new exponent frame.

```python
next_maximum = fx.maximumf(maximum, score)
previous_weight = fx.exp2(maximum - next_maximum)
key_weight = fx.exp2(score - next_maximum)
```

After the last key the wave divides its numerator by the denominator and applies the sigmoid output gate. The checker compares the entire tensor with dense Torch attention and fills unused cache slots with NaNs to catch incorrect tail reads.

## Practice

1. Fill `physical_page` from the request's page table.
2. Fill `next_maximum` from the old maximum and the current score.
3. Fill `key_weight` by exponentiating the offset from `next_maximum`.

[Practice](practice.py) · [Solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/16-attention/02-paged-gqa-decode/practice.py
pixi run python lessons/01-gpu-programming/16-attention/02-paged-gqa-decode/solution.py
```

<details><summary>Which values change if token 8 has the largest score so far?</summary>

The denominator and numerator from keys 0 through 7 are both multiplied by the old maximum's weight in the new frame. Token 8 enters with weight 1.

</details>

[Previous · Fused GDN](../01-fused-gdn-decode/README.md) · [Attention](../README.md) · [Next · Split-KV](../03-split-kv-decode/README.md) · [PagedAttention paper](https://arxiv.org/abs/2309.06180)
