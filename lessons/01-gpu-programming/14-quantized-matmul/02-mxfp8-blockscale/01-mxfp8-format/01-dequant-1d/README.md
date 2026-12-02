# 01 · Decode one MXFP8 vector

Give a 46-element K vector two E8M0 scale bytes. Group 0 covers K positions 0–31 and uses byte 127. Group 1 covers the remaining 14 stored values and uses byte 119. For finite scales, the multiplier is `2^(scale_byte - 127)`. Byte 255 makes the whole group NaN. [OCP Microscaling Formats v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

![Three values across the first MXFP8 scale boundary](../../../../../../assets/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/01-mxfp8-format/01-dequant-1d/scale-boundary.svg)

The code and scale views have extents 46 and 2. Launch one 32-thread block per scale group. Thread `lane` in `group` owns K coordinate `32 * group + lane`. It loads one code and its group's scale with byte copy atoms. The index guard limits the final block to lanes 0–13.

For an E4M3FN code split into sign, exponent `e`, and fraction `f`, the magnitude is `(1 + f / 8) × 2^(e - 7)` when `e > 0`, and `f × 2⁻⁹` when `e = 0`. The all-ones magnitude `0x7f` represents NaN. Apply the sign before multiplying in FP32 and storing BF16.

| K | Code | Scale byte | BF16 value |
| ---: | --- | ---: | ---: |
| 31 | `0x01` | 127 | `2⁻⁹` |
| 32 | `0x81` | 119 | `−2⁻¹⁷` |
| 44 | `0x7e` | 119 | `1.75` |

## Practice

Fill the three expressions in [practice.py](practice.py).

1. `group` identifies the 32-value scale block assigned to this workgroup.
2. `exponent` extracts the four exponent bits from `code`. Bits 0–2 hold the fraction and bit 7 holds the sign.
3. `subnormal` gives the magnitude when the exponent is zero.

The checker compares every BF16 value with PyTorch's E4M3FN conversion on the CPU and checks a guard after the output. The checkpoint prints the three positions in the table. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/01-mxfp8-format/01-dequant-1d/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/01-mxfp8-format/01-dequant-1d/solution.py
```

## Revision question

Which lanes in the second workgroup load byte code 44 and the last stored code?

<details><summary>Answer</summary>

Lane 12 reads code 44 and lane 13 reads code 45. Both read scale byte 119.

</details>

[MXFP8 format](../README.md) · [Next · Vector copies and scale reuse](../02-vector-dequant/README.md)
