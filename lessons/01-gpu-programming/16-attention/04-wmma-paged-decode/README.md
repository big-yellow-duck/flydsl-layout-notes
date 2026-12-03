# 04 · Reuse a K/V tile across query heads with WMMA

Wave32 WMMA treats query heads as rows and the selected keys as columns of a score tile. A second matrix multiply applies those probabilities to V. This puts both matrix operations inside the same paged traversal with independent softmax frames per query head.

## Follow lane 17 through a tail tile

The fixture has two requests, six query heads, two K/V heads, and `D=32`. Its first request occupies 19 tokens on two 16-token pages. The last page contains three live keys. One wave owns the three query heads of each K/V head for one split.

![RDNA3.5 wave layout on the last cache page](../../../../assets/01-gpu-programming/16-attention/04-wmma-paged-decode/wave-tile.svg)

The input matrices replicate the lane's A and B fragments across the two half-waves. The FP32 output fragment uses column `lane % 16` and row `2 * register + lane // 16`. Lane 17, register 0 therefore owns query row 1 and key column 1. Its half-wave reduces over the 16 keys. The wave stores each probability to LDS by its query-row and key-column coordinates, then reads the complete probability row for PV. The V tile retains a row-major LDS layout and the matrix input reads its columns.

```python
next_maximum = fx.maximumf(max_fragment[row], _max_half(score))
probability = fx.exp2(score - next_maximum)
query_row = 2 * row + row_parity
probability_lds[query_row, lane_column] = probability.to(fx.BFloat16)
```

The two WMMA operations accumulate in FP32. Probabilities are rounded for the BF16 PV operand. The final write or merge applies the Qwen sigmoid gate.

## Tune loads and merge at the model shape

With six query heads per group and 256-wide heads, a short final page can redirect its inactive K/V reads to the nearest live key in that tile. This preserves full-width vector copies. The score uses the original key's visibility, so each inactive row still contributes zero probability. The worked check poisons those inactive cache rows.

For shorter splits, four lane groups combine independent partials before writing two output channels per lane. For long contexts, coalesced K copies can stage a page in LDS before QK. The same LDS allocation holds V once QK finishes.

With new projected K/V, the default append gives a wave one request and one K/V head. The wave walks the block table to locate the new token, then each active lane copies eight adjacent BF16 channels. The fused trial lets the attention tile read the latest projected K/V directly and write it to the cache. Both graph timings include the slot lookup, cache write, and output gate. [Timing and tuning](../results/README.md)

## Practice

1. Fill `next_maximum` with the maximum of the previous frame and the half-wave's tile score.
2. Fill `query_row` from the register number and the parity of the half-wave.
3. Fill `value_token` to map one coalesced V copy vector to its row of the V tile.

The checker validates both the single-pass and split path across a physical-page tail and an empty request. [Practice](practice.py) · [Solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/16-attention/04-wmma-paged-decode/practice.py
pixi run python lessons/01-gpu-programming/16-attention/04-wmma-paged-decode/solution.py
```

<details><summary>Which query row does register 1 of lane 1 own?</summary>

Lane 1 has even row parity. Register 1 owns `2 * 1 + 0 = 2`, with key column 1.

</details>

[Previous · Split-KV](../03-split-kv-decode/README.md) · [Attention](../README.md) · [Next · Inkling relative bias](../05-inkling-relative-bias/README.md) · [AMD RDNA 3 WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/)
