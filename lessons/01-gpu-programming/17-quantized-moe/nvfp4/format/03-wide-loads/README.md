# 03 · Decode four values from a two-byte span

After [pair ownership](../02-nibble-pairs/README.md), try a 16-bit load and a 64-bit output store. The input stays in checkpoint order.

## Follow the data

The fixture has three experts, two rows and K = 32. Each packed row has 16 bytes and two scale bytes. The five route IDs are `[2, 0, 2, −1, 3]`. Follow route 0 into expert 2, row 1. The launch uses five blocks of 128 threads, one block per route for this example. The output is BF16 `out[5,2,32]`. The last two routes are masked and write zeros.

There are eight lanes per row. Thread 12 starts at K16 of row 1. Its two-byte span has within-row coordinate 4 and holds bytes 8 and 9. Their global byte offsets are 88 and 89. Both use the scale at group 1.

![Decode four values from a two-byte span](../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/format/03-wide-loads/span.svg)

```python
byte_tiles = fx.flat_divide(weights, (1, 2))
src = fx.slice(byte_tiles, (0, None, row, first // 4))
key_src = fx.slice(scale_tiles, (0, None, row, first // 16))
```

A little-endian load gives 0xD291. Reading from the low nibble upward yields 1, 9, 2 and 13. The scale is 2.0 and the expert factor is 0.5. Store [0.5, −0.5, 1, −3] to output elements 48 through 51. The coordinate `first // 4` counts spans. Using byte offset 8 as a span coordinate would step past this row.

## Practice

Open [practice.py](practice.py) and compare with [solution.py](solution.py) after completing the two assignments. The launcher and checker are supplied.

1. Divide `weights` into `byte_tiles` with a two-byte inner extent.
2. Set `key_src` to the one-byte view that covers all four codes. K16 through K19 use scale group 1.

The checker verifies signed zeros and all 4,064 combinations of a finite scale byte and a weight code. It also tests a partial last block, repeated experts, invalid IDs, and both allocated and supplied outputs.

```bash
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/03-wide-loads/practice.py
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/03-wide-loads/solution.py
```

## Measurement

Four values per lane saved 14.65–37.34% versus lesson 02 and won all 400 paired rounds. K8 and K16 alternatives won individual cases but failed to improve every case. The RDNA 3 track changes the output to an entire row dot product and establishes a new baseline. The [paired measurements](../../../../../../experiments/nvfp4-moe-format/README.md) cover both projections, five model shapes and two routing patterns on a Radeon 8060S.

## Check your understanding

Can any four-value span in this kernel cross a K16 scale boundary?

<details>
<summary>Answer</summary>

No. Every span starts at a multiple of four and the last possible start within a scale group is 12.

</details>

[FlyDSL primitives](https://github.com/ROCm/FlyDSL/blob/0653ff888bad3787c759eabeeeefbfa1aa2df50b/python/flydsl/expr/primitive.py) · [Previous](../02-nibble-pairs/README.md) · [Track](../README.md) · [Next](../../rdna3/format/04-inline-dot/README.md)
