# 04 · Decode the E4M3FN scale with bit operations

The flat block layout, lane slices, and one-word FP4 lookup carry over from step 03. Each lane copies its E4M3FN byte into `scale_register`. Replace the exponent arithmetic with a direct construction of the FP32 scale bits.

## Follow the second scale block

![Scale 0x3c is normal and maps to FP32 bits 0x3fc00000. Scale 0x01 uses the subnormal formula.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format/04-e4m3-scale/scale-bits.svg)

Strip the sign bit. For a normal scale, shifting the seven magnitude bits left by 20 places the exponent and mantissa in the FP32 field positions. Add the exponent bias difference, `(127 − 7) << 23 = 0x3c000000`. In channel 0, lane 2 reads the second block’s scale `0x3c`. The bit sum is `0x3fc00000`, or 1.5.

Channel 1 uses scale `0x01`. Its exponent field is zero, so the magnitude is `mantissa × 2⁻⁹`. Restore the sign bit after selecting the magnitude so signed zero is preserved. Magnitude `0x7f` selects NaN for either sign. The block-scale multiply still precedes the FP32 tensor-scale multiply.

## Practice

Fill `normal_bits` in [practice.py](practice.py). The subnormal, sign, and NaN paths are supplied. The [solution](solution.py) checks both forms of the conversion at K of 32, 256, and 528 and with all 256 scale bytes, comparing all non-NaN BF16 outputs by bits and NaNs by classification.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format
pixi run python "$format/04-e4m3-scale/practice.py"
pixi run python "$format/04-e4m3-scale/solution.py"
```

## Revision question

What FP32 bit pattern does the scale decoder produce for `0x80`?

<details>
<summary>Answer</summary>

Magnitude zero selects the subnormal formula and produces zero. Restoring the sign gives FP32 bits `0x80000000`, or −0.0.

</details>

[Previous · Register LUT](../03-register-lut/README.md) · [Format](../README.md) · [Next · Reuse the scale](../05-scale-reuse/README.md)
