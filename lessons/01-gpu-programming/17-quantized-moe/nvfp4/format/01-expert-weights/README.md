# 01 · Select an expert before decoding a weight

A router names an expert, but the consumer expects results in route order. Use the expert ID to select the source and the route number to select the destination. Review the [NVFP4 codes](../../../../14-quantized-matmul/nvfp4/format/README.md) first.

## Follow the data

The fixture has three experts, two rows and K = 32. Each packed row has 16 bytes and two scale bytes. The five route IDs are `[2, 0, 2, −1, 3]`. Follow route 0 into expert 2, row 1. The launch uses five blocks of 128 threads, one block per route for this example. The output is BF16 `out[5,2,32]`. The last two routes are masked and write zeros.

The packed strides are (32, 16, 1) bytes. Scale strides are (4, 2, 1) bytes. Thread 51 takes row `51 // 32 = 1` and K coordinate `51 % 32 = 19`. Byte 9 in that row has global offset `2 × 32 + 1 × 16 + 9 = 89`. It contains 0xD2. The scale at offset `2 × 4 + 1 × 2 + 1 = 11` is 0x40, which represents 2.0 in E4M3FN.

![Select an expert before decoding a weight](../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/format/01-expert-weights/route.svg)

In `_decode_experts`, widen the safe ID **before** multiplying it by the expert stride. The sliced view already includes the offset of the matrix. Slice the byte tiles relative to that view.

```python
index64 = safe.to(fx.Int64)
weights = fx.slice(packed, (index64, None, None))
code = (word >> ((first % 2) * 4)) & 15
```

K19 is odd. The high nibble 13 has sign 1 and magnitude index 5, giving −3. Multiply the scale by expert 2's factor 0.5, then multiply the result by −3 and round once to BF16. A 16-bit store writes −3 at output element 51. The adjacent thread reads the same byte for K18. That shared address motivates the next lesson.

## Practice

Open [practice.py](practice.py) and compare with [solution.py](solution.py) after completing the two assignments. The launcher and checker are supplied.

1. Set `index64` from `safe`. Route 0 must select matrix 2.
2. Compute `code` from the loaded `word` and the parity of `first`. Expect 2 at K18 and 13 at K19.

The checker verifies signed zeros and all 4,064 combinations of a finite scale byte and a weight code. It also tests a partial last block, repeated experts, invalid IDs, and both allocated and supplied outputs.

```bash
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/01-expert-weights/practice.py
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/01-expert-weights/solution.py
```

## Measurement

This is the one-value baseline. With eight distinct Inkling-shaped routes, gate/up took 922.19 µs to write a full BF16 tensor. The [paired measurements](../../../../../../experiments/nvfp4-moe-format/README.md) cover both projections, five model shapes and two routing patterns on a Radeon 8060S.

## Check your understanding

Why does route 2 read byte 89 again but write to a different address?

<details>
<summary>Answer</summary>

It selects the same expert. Its result starts two output matrices later, so the destination is element 179.

</details>

[FlyDSL primitives](https://github.com/ROCm/FlyDSL/blob/0653ff888bad3787c759eabeeeefbfa1aa2df50b/python/flydsl/expr/primitive.py) · [Previous](../../README.md) · [Track](../README.md) · [Next](../02-nibble-pairs/README.md)
