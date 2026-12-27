# 04 · Consume a K16 group in a routed dot product

[Lesson 03](../../../format/03-wide-loads/README.md) writes every decoded weight. A projection needs just one number per row. Start a new comparison with the same final output on both sides. The baseline runs lesson 03 and a BF16 dot. Here the wave decodes each K16 group just before the dot.

## Follow the data

The fixture has three experts, two rows and K = 32. Each packed row has 16 bytes and two scale bytes. The five route IDs are `[2, 0, 2, −1, 3]`. Follow route 0 into expert 2, row 1. The launch uses five blocks of 128 threads, one block per route for this example. The projection reads `x[5,32]` and writes FP32 `out[5,2]`. Wave 1 of block (0, 0) owns row 1. Its lane 1 is thread 33 and takes K16 through K31. Only positions 18 and 19 of activation row 0 are nonzero, both 1.

The packed view has shape (3, 2, 16) in bytes and the scales have shape (3, 2, 2). After slicing expert 2, divide the packed row into eight-byte groups. Lane 1 takes group 1, beginning at byte 8 of the row. Byte 9 holds 0xD2. Scale byte 0x40 and multiplier 0.5 give scale 1.

![Consume a K16 group in a routed dot product](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/04-inline-dot/wave.svg)

```python
group_byte = fx.slice(byte_tiles, (0, None, row, group))
code = (word >> (4 * i)) & 15
```

The first 32-bit word holds K16 through K23. Slots 2 and 3 supply codes 2 and 13. Their scaled BF16 values are 1 and −3. Eight packed BF16 dots consume the group's sixteen weights. Two FP32 accumulators split the dependency chain. Only one pair contributes here, giving −2. For longer rows the lane continues at group 33. Five XOR shuffles reduce 32 lane sums and lane 0 stores the result. Lanes with no group still participate with zero.

## Practice

Open [practice.py](practice.py) and compare with [solution.py](solution.py) after completing the two assignments. The launcher and checker are supplied.

1. Select `group_byte` from the packed tiles. Lane 1 must read bytes 8 through 15.
2. Extract `code` at position `i` inside each word. The provided dot and reduction should yield −2.

The checker compares every row with a PyTorch reference, including duplicate and masked IDs, partial waves of useful K work, an incomplete final row block and a cancellation example. It bounds FP32 error by `2e-6 × sum(abs(products))` and checks the worked result exactly.

```bash
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/04-inline-dot/practice.py
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/04-inline-dot/solution.py
```

## Measurement

Fusing the decoder saved 54.86–90.14% against writing a full BF16 tensor and reading it back for the same dot. Both paths include the reduction. This comparison addresses a single routed projection. The [paired measurements](../../../../../../../experiments/nvfp4-moe-format/README.md) cover both projections, five model shapes and two routing patterns on a Radeon 8060S.

## Check your understanding

Why can lane 0 write −2 when its own activations are all zero?

<details>
<summary>Answer</summary>

Lane 1 contributes −2. After the wave reduction lane 0 has the sum of all lanes.

</details>

[FlyDSL primitives](https://github.com/ROCm/FlyDSL/blob/0653ff888bad3787c759eabeeeefbfa1aa2df50b/python/flydsl/expr/primitive.py) · [Previous](../../../format/03-wide-loads/README.md) · [Track](../README.md) · [Next](../05-register-lookup/README.md)
