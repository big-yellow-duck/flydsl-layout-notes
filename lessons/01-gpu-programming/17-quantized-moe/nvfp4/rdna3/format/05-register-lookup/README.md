# 05 · Reconstruct magnitudes by byte permutation

Keep the [same row ownership and dot reduction](../04-inline-dot/README.md). Replace per-code magnitude arithmetic with two register lookups per K8 word. The table fits in two 32-bit constants.

## Follow the data

The fixture has three experts, two rows and K = 32. Each packed row has 16 bytes and two scale bytes. The five route IDs are `[2, 0, 2, −1, 3]`. Follow route 0 into expert 2, row 1. The launch uses five blocks of 128 threads, one block per route for this example. The projection reads `x[5,32]` and writes FP32 `out[5,2]`. Wave 1 of block (0, 0) owns row 1. Its lane 1 is thread 33 and takes K16 through K31. Only positions 18 and 19 of activation row 0 are nonzero, both 1.

The first word in group 1 begins with bytes 0x91 and 0xD2. K19 is slot 3, the high nibble of byte 9. The code is 13, or binary 1101. Masking away the sign gives selector 5.

![Reconstruct magnitudes by byte permutation](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/05-register-lookup/bits.svg)

```python
odd_codes = (word >> 4) & 0x07070707
byte = (magnitudes[slot % 2] >> (8 * (slot // 2))) & 255
```

The eight table bytes in selector order are 00, FC, FE, FF, 00, 01, 02 and 03 in hexadecimal. Two permutations collect four even and four odd selections. For slot 3, take byte 1 from the odd result. Selector 5 supplies 0x01. Shift it by 22 bits and OR in `(13 & 12) << 28`. Bitcasting 0xC0400000 gives FP32 −3. Multiplying by the combined scale 1 and rounding to BF16 leaves −3. Its neighbor contributes +1, so the wave stores −2.

Selectors 0 and 4 both return byte 00. Code bit 2 distinguishes 0.0 from 2.0 in the reconstructed float.

## Practice

Open [practice.py](practice.py) and compare with [solution.py](solution.py) after completing the two assignments. The launcher and checker are supplied.

1. Form `odd_codes` for the high nibbles. Keep only three selector bits per byte.
2. Extract `byte` for the logical slot. Slot 3 should give 0x01. The scaffold restores the top bits and consumes the value.

The checker compares every row with a PyTorch reference, including duplicate and masked IDs, partial waves of useful K work, an incomplete final row block and a cancellation example. It bounds FP32 error by `2e-6 × sum(abs(products))` and checks the worked result exactly.

```bash
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/05-register-lookup/practice.py
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/05-register-lookup/solution.py
```

## Measurement

Register lookup reduced latency by 12.96–25.39% versus lesson 04. It won 396 of 400 paired rounds and at least 19 of 20 on each case. The [paired measurements](../../../../../../../experiments/nvfp4-moe-format/README.md) cover both projections, five model shapes and two routing patterns on a Radeon 8060S.

## Check your understanding

Why does a sign bit need to be removed from a byte selector?

<details>
<summary>Answer</summary>

A selector indexes eight magnitude bytes. Restore the sign separately in FP32 bit 31.

</details>

[FlyDSL primitives](https://github.com/ROCm/FlyDSL/blob/0653ff888bad3787c759eabeeeefbfa1aa2df50b/python/flydsl/expr/primitive.py) · [Previous](../04-inline-dot/README.md) · [Track](../README.md) · [Next](../06-route-palettes/README.md)
