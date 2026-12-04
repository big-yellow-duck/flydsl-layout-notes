# 14.3.2 · Decode one NVFP4 weight per thread

Run a simple GPU decoder to produce a dense BF16 B, then multiply BF16 A by the decoded B. The example uses Torch for the BF16 product and keeps the `(32,9)` weights and two scale rows from the [matmul format trace](../../../../../format/README.md#follow-the-same-scale-boundary-into-matmul).

## Follow block 2, thread 17

The decoder launches 64 threads per block. Block 2, thread 17 owns flat index `2 * 64 + 17 = 145`, which corresponds to B coordinate `(16,1)`. Threads at flat indices 288 and above skip all accesses.

![Block 2 thread 17 reads the high nibble of byte 72 and the E4M3 scale at (1,1), then multiplies by the tensor scale to store 0.75.](../../../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/results/baselines/scalar-dequant/one-weight.svg)

Byte 72 contains `0x29`. Its high nibble is `0x2`, giving the value 1. Read `b_scales[16 // 16, 1]` to get `0x3c`, or 1.5. Then read the one-element FP32 tensor `b_tensor_scale` to get 0.5. Multiply in FP32 and store BF16 0.75.

The E4M3 decoder handles exponent-zero bytes with `mantissa * 2^-9`. For example, the scale byte `0x01` at `(1,8)` is `2^-9`. The weight nibble there is `0x1`, so `B[16,8] = 0.5 × 2^-9 × 0.5 = 2^-11`. E4M3FN reserves magnitude code `0x7f` for NaN.

## Run the product

```python
b = dequantize_nvfp4(b_packed, b_scales, b_tensor_scale, k)
c = a @ b
```

Both launches use the current GPU stream. A has shape `(2,32)`. Row 0 selects K coordinate 16, and row 1 sums coordinates 15 and 16, giving `C[1,1] = 0.5 + 0.75 = 1.25`.

The scalar decoder writes the exact `(K,N)` matrix. For the fused K-tail timing control, the benchmark pairs this decoder with the native BF16 matmul. [Matched timings](../../../../../../results/README.md#masking-the-quantized-k-tail)

## Practice

Fill two expressions in [practice.py](practice.py).

1. `b_scale_row` finds the block containing `row`.
2. `tensor_scale` loads the single FP32 value shared by the entire tensor.

The checkpoint is **`B[16, 1] = 0.75, C[1, 1] = 1.25`**. The checker compares every decoded weight and output and tests all 4,096 combinations of E2M1 code and E4M3FN byte against a CPU reference. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/results/baselines/scalar-dequant/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/results/baselines/scalar-dequant/solution.py
```

## Revision question

Why does the nibble shift depend on the flat index for a nine-column matrix?

<details><summary>Answer</summary>

An odd row width flips the parity of each new row's starting index. For example, column 0 uses the low nibble in row 0 and the high nibble in row 1.

</details>

[Previous · Tune the standalone decoder](../../../../../format/06-tune-dequant/README.md) · [NVFP4 W4A16](../../../README.md) · [Next · Fuse arithmetic decode](../fused-arithmetic/README.md)

Stage 16 compares the native LDS and register B routes, including separate-decode timings that include both GPU launches. [BF16 stage 16](../../../../../../../13-matmul/16-right-register-staging/README.md)
