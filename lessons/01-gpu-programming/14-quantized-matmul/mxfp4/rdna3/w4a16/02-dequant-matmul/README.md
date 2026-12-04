# 14.1.2 · Decode MXFP4, then run BF16 matmul

Use the register LUT to expand packed MXFP4 weights into a dense BF16 matrix, then pass that matrix to a separate linear operation. Keep the checkpoint-style `W[N, K]` orientation, with one output channel per row. [Register LUT walkthrough](../../../format/03-register-lut/README.md)

![The decoder reads packed bytes and scales, writes a dense BF16 W with shape (2, 33), and passes W to a separate BF16 linear operation.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/02-dequant-matmul/dequant-then-matmul.svg)

## Follow the dense weight buffer

The FlyDSL decoder gives each lane one four-byte word, one scale, and eight BF16 output slots. Each 32-lane block covers up to 256 weights from a single output channel. With `N = 2` and `K = 33`, the decoder reads a `(2, 17)` packed tensor and a `(2, 2)` scale tensor. It writes a contiguous `(2, 33)` BF16 matrix to global memory. The packed weights and scales take 38 bytes combined, and the expanded weights take 132 bytes.

Lane 4 owns the word starting at K coordinate 32. It uses scale slot 1 and reads only packed byte 16. Its low nibble supplies the last weight, so only `W[channel, 32]` is written. Complete, aligned words can use the 32-bit packed load and 128-bit BF16 store from the register LUT lesson.

The second operation, `torch.nn.functional.linear`, takes activations `A[M, K]` and weights `W[N, K]` and returns `C[M, N]`. It computes the dot product of each activation row with each weight row. The two calls share the current GPU stream, so linear reads the dense weights after the decoder writes them.

```python
w_bf16 = dequantize_mxfp4(b_packed.cuda(), b_scales.cuda(), k)
c = F.linear(a_gpu, w_bf16)
```

The first activation row has a one at K coordinate 32, so the first output row is `W[:, 32] = [2.0, 0.5]`. The second activation row has ones at coordinates 31 and 32, so its output adds those two weights from each channel across the scale boundary.

The next lesson runs the same LUT inside matmul staging and publishes decoded weights one tile at a time. It reads the same packed weights and scales in channel-first order. [Fused dequantization and matmul](../03-fused-dequant-matmul/README.md)

## Practice

In [practice.py](practice.py), compute `c` by passing `a_gpu` and `w_bf16` to `F.linear`. The supplied decoder writes the weight rows in the shape that linear accepts. The checker compares all 66 decoded weights and all four linear outputs with a CPU reference. It also checks an aligned tile, a partial second tile with output sentinels, and all 4,096 FP4 code and scale pairs, including signed zero and NaN scales.

The expected checkpoint is **`W[:, 32] = [2.0, 0.5]`** and **`C = [[2.0, 0.5], [2.75, 3.5]]`**. [Worked solution](solution.py)

## Revision question

Which buffer crosses the boundary between the two GPU operations, and how large is it?

<details><summary>Answer</summary>

The decoder writes all `N × K` BF16 weights and linear reads them. Each BF16 value takes two bytes, so the intermediate is `2 × N × K` bytes, or 132 bytes for this fixture.

</details>

Run from the repository root. The starter reports `Practice not finished` until the linear call is filled in.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/02-dequant-matmul/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/02-dequant-matmul/solution.py
```

[Previous · Register LUT](../../../format/03-register-lut/README.md) · [MXFP4 W4A16](../README.md) · [Next · Fuse decode into matmul](../03-fused-dequant-matmul/README.md)
