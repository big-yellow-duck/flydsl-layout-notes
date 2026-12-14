# 07 · Pair the low and high K4 halves

Continue from [lesson 06](../06-fp8-register-lut/README.md). For `(N,K)=(2,32)`, the GPU views are packed bytes `[2,16]` and output bytes `[2,32]`, both row-major. The launcher retains scale bytes `[2,2]` and an FP32 multiplier `[0.5]`. Launch one 32-thread block per row. The first 4 lanes each read 4 bytes and write 8.

Follow lane 0 of row 0. Checkpoint bytes `91 b2 d4 f6` (hex) encode `[0.5, -0.5, 1, -1.5, 2, -3, 4, -6]`.

![Follow the first four checkpoint bytes into eight E4M3FN bytes.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/07-repacked-weights/fp8.svg)

Before launch, split each K8 word into eight codes. TODO 1 fills `split` by putting codes 0–3 in the low nibbles and codes 4–7 in the high nibbles.

```python
split = codes[..., :4] | (codes[..., 4:] << 4)
```

The first byte becomes `41`. Lane 0 loads `41 d9 62 fb`. The two permutes now give K0–3 and K4–7 in order after sign restoration. Extract four bytes from each register for the 64-bit store. The scale still covers two words.

## Practice

Complete TODO 1 in [practice.py](practice.py) and compare with [solution.py](solution.py). The scaffold handles copies, launch and verification. Inspect the first eight output bytes shown above. At K16, code 2 with scale `3c` gives `1 × 1.5 × 0.5 = 0.75`. The checker compares every byte including signed zero, reconstructs weights in FP32 and exercises a partial block at K=528.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/07-repacked-weights/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/07-repacked-weights/solution.py
```

Which lane writes K16 in row 0?

<details><summary>Answer</summary>

Lane 2. Each lane writes 8 consecutive weights.

</details>

[NVIDIA NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) · [Previous](../06-fp8-register-lut/README.md) · [RDNA 4 format](../README.md) · [Next](../08-dequant-lookup/README.md)
