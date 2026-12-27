# 01 · Decode an E4M3FN byte through FP16

The [FP8 projection](../../../README.md) uses one byte per weight. To check the operand that reaches BF16 matrix instructions, first decode a whole row in isolation. Keep the checkpoint multiplier separate. The conversion factor below comes from the floating-point formats.

## Follow the smallest positive code

The fixture fills `B[129,16]` with repeating bytes `00` through `FF`. Input and output strides are `(16,1)` in their own elements. The launcher presents any complete K16 groups as rows of 16. Divide both buffer views into 128 such rows per block.

```python
b_tiles = fx.flat_divide(b_global, (128, 16))
w_tiles = fx.flat_divide(w_global, (128, 16))
```

The grid is `(2,1,1)` with `(128,1,1)` threads per block. In block 0, thread 0 loads bytes 0–15 with one 128-bit copy. Thread 0 of block 1 owns the last row. Buffer bounds suppress the remaining accesses.

![Trace byte 01 through an FP16 subnormal into BF16](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/01-half-bridge/bridge.svg)

Follow `B[0,1] = 0x01`. Its magnitude has four exponent bits and three fraction bits. Move those seven bits left by seven into an FP16 word, leaving the highest exponent bit clear. Move the sign separately from bit 7 to bit 15.

```python
half_bits = (magnitude << 7) | ((x & 128) << 8)
half = half_bits.to(fx.Uint16).bitcast(fx.Float16)
value = half.to(fx.Float32) * 256.0
```

The resulting `0x0080` is an FP16 subnormal with value 2⁻¹⁷. The exponent biases differ by 15 − 7 = 8. Multiplying by 2⁸ gives 2⁻⁹, exactly BF16 `0x3B00`. This also works for normal codes. Magnitude 127 is special in [E4M3FN](https://onnx.ai/onnx/technical/float8.html) and selects NaN for either sign.

The writer uses the same thread and value layout. Two 128-bit copies store the 16 BF16 values. Our element starts at byte offset 2 in the first store.

## Practice

Complete [practice.py](practice.py) and compare with [solution.py](solution.py). The scaffold supplies the copy plans, FP16 bitcast, NaN selection and output checks.

1. Compute `half_bits` by positioning the sign and magnitude separately. Code `0x01` should give `0x0080`.
2. Compute `value` in FP32 with the bias correction. Expect `2**-9` for that byte.

The checker compares all finite results by bits, including both zeros, then checks NaN positions and the rows guarding the output.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/01-half-bridge/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/01-half-bridge/solution.py
```

**Revision.** Why does shifting the entire byte left by seven fail for `0x80`?

<details><summary>Answer</summary>

The sign would land in exponent bit 14. Moving it separately gives FP16 `0x8000`, preserving negative zero through conversion.

</details>

[Format](../README.md) · [Next · Repack panels](../02-repack-panels/README.md) · [Decode inside WMMA](../../w8a16/01-register-decode/README.md)
