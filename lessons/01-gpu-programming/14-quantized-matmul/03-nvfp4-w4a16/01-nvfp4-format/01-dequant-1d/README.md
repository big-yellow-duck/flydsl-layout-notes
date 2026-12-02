# 01 · Decode one 16-weight block

NVFP4 stores two E2M1 weight codes per byte, one E4M3FN scale per 16 consecutive weights, and one FP32 multiplier for the tensor. Decode both small formats, compute `(weight * block_scale) * tensor_scale` in FP32, and round the result to BF16. [NVFP4 format](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)

## Follow the 17th weight

A vector of 32 weights uses two complete NVFP4 scale blocks, with 16 packed bytes and two scale bytes. Bytes 0–7 contain `0x32` and bytes 8–15 contain `0xf2`. The scale bytes are `0x38` and `0x3c`, and the tensor multiplier is 0.5.

![Weights 0–15 use scale 0x38. Weight 16 uses the low nibble of byte 8 and scale 0x3c.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format/01-dequant-1d/group-boundary.svg)

The kernel divides the one-dimensional packed, scale, and output views into tiles of 16 bytes, two scales, and 32 weights. It slices all three views at `block_idx.x`, then uses lane-local coordinates to select the packed byte, scale byte, and BF16 output. Each selection has its own register fragment and copy atom.

In block 0, lane 16 owns weight 16. It reads byte `16 // 2 = 8` and uses the low nibble. Code `0x2` is 1.0. Scale slot `16 // 16 = 1` holds `0x3c`, which is 1.5. The lane stores `1.0 × 1.5 × 0.5 = 0.75` at `w[16]`. Lane 17 decodes the high nibble of byte 8 with the same scale.

## Practice

Fill `nibble_shift` and then `scale_slot` in [practice.py](practice.py). Use the lane index within the block to choose the nibble and its 16-weight group. The copy views and bounds check are supplied. The [solution](solution.py) checks every value at K of 16 and 32. The displayed checkpoint is `w[0] = 0.5, w[1] = 0.75, w[16] = 0.75`.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format
pixi run python "$format/01-dequant-1d/practice.py"
pixi run python "$format/01-dequant-1d/solution.py"
```

## Revision question

What does lane 17 write in the second scale block?

<details>
<summary>Answer</summary>

The high nibble of byte 8 is `0xf`, which decodes to −6. The second group still has scale 1.5, so lane 17 writes `−6 × 1.5 × 0.5 = −4.5`.

</details>

[Format](../README.md) · [Next · Decode checkpoint rows](../02-dequant-2d/README.md)
