# 02 · Decode both MXFP8 operands, then multiply

Run the [vector decoder](../01-mxfp8-format/02-vector-dequant/README.md) on A along axis 1 and on B along axis 0. Each decoder writes a dense BF16 matrix in the original row-major order. A separate `torch.matmul` reads those matrices.

![Standalone A and B decodes feed the BF16 matmul](../../../../../assets/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/02-dequant-matmul/decode-then-matmul.svg)

Use `(M,N,K) = (17,77,46)`. For the output at `C[16,76]`, follow K=44. A code `0x7e` with scale 119 decodes to `1.75`. B code `0x66` with scale 120 decodes to `0.4375`. That term contributes `0.765625`. The fixture also contributes `1.75 × 0.9375` at K=0, and the remaining terms are zero. The BF16 output is `2.40625`.

```python
a_bf16 = dequantize_mxfp8(a, a_scales, scale_axis=1, out=dense_a)
b_bf16 = dequantize_mxfp8(b, b_scales, scale_axis=0, out=dense_b)
result = torch.matmul(a_bf16, b_bf16, out=out)
```

The two intermediates occupy `2 * K * (M + N)` bytes, or 8,648 bytes in this example. A caller can allocate their storage in advance. The decoder still writes both operands on every call, and the benchmark captures both decodes and the matmul in each replay. [Full-pipeline timings](../results/README.md#full-matmul-pipelines)

## Practice

Fill `result` in [practice.py](practice.py). Multiply the two dense operands in their existing axis order, pass the supplied `out` to the matmul, and return the result. The checker validates both decoded matrices, every output value, and the guard after C. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/02-dequant-matmul/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/02-dequant-matmul/solution.py
```

## Revision question

How much dense storage does the B decoder write when K=46 and N=77?

<details><summary>Answer</summary>

It writes `46 × 77 × 2 = 7,084` bytes. A later matmul reads that matrix.

</details>

[Previous · Vectorize MXFP8 dequantization](../01-mxfp8-format/02-vector-dequant/README.md) · [MXFP8 block-scaled matmul](../README.md) · [Next · Fuse decode into matmul](../03-fused-dequant-matmul/README.md)
