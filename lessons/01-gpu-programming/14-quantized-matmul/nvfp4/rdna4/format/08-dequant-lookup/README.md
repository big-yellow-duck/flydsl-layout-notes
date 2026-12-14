# 08 · Write one K16 group per lane

Continue from [lesson 07](../07-repacked-weights/README.md). For `(N,K)=(2,32)`, the GPU views are packed bytes `[2,16]` and output bytes `[2,32]`, both row-major. The launcher retains scale bytes `[2,2]` and an FP32 multiplier `[0.5]`. Launch one 32-thread block per row. The first 2 lanes each read 8 bytes and write 16.

Follow lane 0 of row 0. Checkpoint bytes `91 b2 d4 f6` (hex) encode `[0.5, -0.5, 1, -1.5, 2, -3, 4, -6]`.

![Follow the first four checkpoint bytes into eight E4M3FN bytes.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/08-dequant-lookup/fp8.svg)

Use the split bytes from lesson 07. Lane 0 loads both K8 words with one 64-bit copy. Each lookup returns two 32-bit registers in K order. TODO 1 fills `pair_offset` with the starting register for word `index`.

```python
pair_offset = 2 * index
decoded[pair_offset] = first
decoded[pair_offset + 1] = second
```

Bitcast the four registers to 16 bytes for one 128-bit copy. This removes per-byte extraction from the source code. Lane 1 starts at K16 and reads packed byte 8.

## Practice

Complete TODO 1 in [practice.py](practice.py) and compare with [solution.py](solution.py). The scaffold handles copies, launch and verification. Inspect the first eight output bytes shown above. At K16, code 2 with scale `3c` gives `1 × 1.5 × 0.5 = 0.75`. The checker compares every byte including signed zero, reconstructs weights in FP32 and exercises a partial block at K=528.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/08-dequant-lookup/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/08-dequant-lookup/solution.py
```

Which lane writes K16 in row 0?

<details><summary>Answer</summary>

Lane 1. Each lane writes 16 consecutive weights.

</details>

[NVIDIA NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) · [Previous](../07-repacked-weights/README.md) · [RDNA 4 format](../README.md)
