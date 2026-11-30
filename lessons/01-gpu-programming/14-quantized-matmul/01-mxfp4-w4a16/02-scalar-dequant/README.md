# 14.1.2 · Run unfused MXFP4 dequantization and BF16 linear

Expand packed MXFP4 weights into a dense BF16 matrix, then pass that matrix to a separate linear operation. Keep the checkpoint-style `W[N, K]` orientation from the 2D layout exercise, with one output channel per row. [2D layout walkthrough](../01-mxfp4-format/README.md#give-each-lane-one-packed-byte)

![The decoder reads packed bytes and scales, writes a dense BF16 W with shape (2, 33), and passes W to a separate BF16 linear operation.](../../../../../assets/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/02-scalar-dequant/scalar-decode.svg)

## Follow the dense weight buffer

The FlyDSL decoder from the 2D exercise gives each lane one packed byte, one scale, and two BF16 output slots. Each 32-thread block covers up to 64 weights from a single output channel. For `N = 2` and `K = 33`, the decoder reads a `(2, 17)` packed tensor and a `(2, 2)` scale tensor. It writes a contiguous `(2, 33)` BF16 matrix to global memory. The packed weights and scales take 38 bytes combined, and the expanded weights take 132 bytes.

The second operation, `torch.nn.functional.linear`, takes activations `A[M, K]` and weights `W[N, K]` and returns `C[M, N]`. It computes the dot product of each activation row with each weight row. The two calls share the current GPU stream, so linear reads the dense weights after the decoder writes them.

```python
w_bf16 = dequantize_mxfp4(b_packed.cuda(), b_scales.cuda(), k)
c = F.linear(a_gpu, w_bf16)
```

The first activation row has a one at K coordinate 32, so the first output row is `W[:, 32] = [2.0, 0.5]`. The second activation row has ones at coordinates 31 and 32, so its output adds those two weights from each channel across the scale boundary.

The next lesson decodes weights as part of matmul staging, so there is no full BF16 weight buffer to write and read between launches. Its native benchmark uses flat `(K, N)` packing for both the fused kernels and the separate-decode control. [Fused staging](../03-fused-staging/README.md) · [Flat-packed benchmark control](../benchmark_flat_decode.py)

## Practice

In [practice.py](practice.py), compute `c` by passing `a_gpu` and `w_bf16` to `F.linear`. The supplied decoder already writes the weight rows in the shape that linear accepts. The checker compares all 66 decoded weights and all four linear outputs with an independent CPU reference. It also checks all 4,096 FP4 code and scale pairs, including signed zero and NaN scales.

The expected checkpoint is **`W[:, 32] = [2.0, 0.5]`** and **`C = [[2.0, 0.5], [2.75, 3.5]]`**. [Worked solution](solution.py)

## Revision question

Which buffer crosses the boundary between the two GPU operations, and how large is it?

<details><summary>Answer</summary>

The decoder writes all `N × K` BF16 weights and linear reads them. Each BF16 value takes two bytes, so the intermediate is `2 × N × K` bytes, or 132 bytes for this fixture.

</details>

Run from the repository root. The starter reports `Practice not finished` until the linear call is filled in.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/02-scalar-dequant/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/02-scalar-dequant/solution.py
```

[Previous · Read an MXFP4 weight](../01-mxfp4-format/README.md) · [MXFP4 W4A16](../README.md) · [Next · Fuse decode into staging](../03-fused-staging/README.md)
