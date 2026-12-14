# 06 · Decode E2M1 with an FP8 register table

Continue from [lesson 05](../../../format/05-scale-reuse/README.md). For `(N,K)=(2,32)`, the GPU views are packed bytes `[2,16]` and output bytes `[2,32]`, both row-major. The launcher retains scale bytes `[2,2]` and an FP32 multiplier `[0.5]`. Launch one 32-thread block per row. The first 4 lanes each read 4 bytes and write 8.

Follow lane 0 of row 0. Checkpoint bytes `91 b2 d4 f6` (hex) encode `[0.5, -0.5, 1, -1.5, 2, -3, 4, -6]`.

![Follow the first four checkpoint bytes into eight E4M3FN bytes.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/06-fp8-register-lut/fp8.svg)

Each byte contains two codes in K order. The table bytes `00 30 38 3c 40 44 48 4c` encode magnitudes 0 through 6. TODO 1 fills `selectors` by keeping bits 0–2 of every byte. The first selector is 1. Its table entry is `30`, or 0.5.

```python
selectors = word & 0x07070707
even = fx.Uint32(fx.rocdl.perm_b32(high, low, selectors))
```

Move bit 3 to bit 7 for the even signs. The odd signs already occupy bit 7. Interleave the signed bytes from both registers before the 64-bit store.

## Practice

Complete TODO 1 in [practice.py](practice.py) and compare with [solution.py](solution.py). The scaffold handles copies, launch and verification. Inspect the first eight output bytes shown above. At K16, code 2 with scale `3c` gives `1 × 1.5 × 0.5 = 0.75`. The checker compares every byte including signed zero, reconstructs weights in FP32 and exercises a partial block at K=528.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/06-fp8-register-lut/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/06-fp8-register-lut/solution.py
```

Which lane writes K16 in row 0?

<details><summary>Answer</summary>

Lane 2. Each lane writes 8 consecutive weights.

</details>

[NVIDIA NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) · [Previous](../../../format/05-scale-reuse/README.md) · [RDNA 4 format](../README.md) · [Next](../07-repacked-weights/README.md)
