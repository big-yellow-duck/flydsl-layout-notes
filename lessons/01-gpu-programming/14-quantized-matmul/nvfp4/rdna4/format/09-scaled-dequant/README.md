# 09 · Apply both NVFP4 scales and store BF16 weights

[Lesson 08](../08-dequant-lookup/README.md) expands each signed E2M1 code to its exact FP8 value. To use those values as dense weights, multiply by the K16 block scale and the tensor multiplier. This lesson does that work inside the GPU kernel and returns a single BF16 matrix.

```python
panels = repack_nvfp4_weights(packed)
weights = dequantize_scaled(panels, scales, multiplier)
```

## Follow one code across a group boundary

Use 16 channels and K32. Row 0 contains sixteen checkpoint bytes of `0x22`. Every nibble is code 2, so every lookup returns FP8 byte `0x38` (1.0). Follow K0 and K16. The code stays the same while the scale changes.

| Operand | Shape | Row 0 in the example |
| --- | --- | --- |
| Checkpoint bytes | (16, 16) | Two K16 groups of eight bytes each |
| Prepared bytes | (1, 1, 64, 32) | First 16 bytes valid, remaining 16 padded |
| E4M3FN scale bytes | (16, 2) | `0x38` (1) and `0x3c` (1.5) |
| FP32 multiplier | (1,) | 0.5 for the entire tensor |
| BF16 output | (16, 32) | Sixteen 0.5 values followed by sixteen 0.75 values |

![Follow each scale down to the sixteen BF16 weights that share it.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/09-scaled-dequant/scaling.svg)

## Select one scale per K16 group

Keep [lesson 07’s panel layout](../07-repacked-weights/README.md). The grid has one block of 256 threads. Each panel row reserves four threads. For row 0, threads 0 and 1 own the valid groups. Threads 2 and 3 skip the padded columns. Thread 4 starts row 1.

```python
panel = fx.slice(packed, (tile_n, tile_k, None, None))
inputs = fx.flat_divide(panel, (1, 8))
outputs = fx.flat_divide(dst, (1, 16))
scale_tiles = fx.flat_divide(scales, (1, 1))
```

The input slice uses a panel-local group. The scale and output use `global_group = tile_k * 4 + local_group` because neither is padded. Thread 1 reads `panels[0,0,0,8:16]` and `scales[0,1]`. Its 64-bit load supplies two K8 words to the register lookup.

## Multiply in FP32 and round once

```python
block_scale = _load_scale(scale_tiles, row, global_group)
factor = _load_multiplier(multiplier)
group_scale = block_scale * factor
```

The helper decodes the scale byte to FP32. Thread 1 computes `1.5 × 0.5 = 0.75` once and reuses it across all 16 decoded values. Each FP8 byte becomes an FP32 value before multiplication.

```python
value = _decode_e4m3(byte)
values[slot] = (value * group_scale).to(fx.BFloat16)
```

Sixteen BF16 weights occupy 32 bytes. Two 128-bit copies write `weights[0,16:24]` and `weights[0,24:32]`. The launcher also accepts the original 2D checkpoint and prepares panels on that call.

## Practice

In [practice.py](practice.py), fill TODO 1, `group_scale`, using the supplied `block_scale` and `factor`. Check for `W[0,0] = 0.5` and `W[0,16] = 0.75`. Compare with the [solution](solution.py). The checker decodes the original checkpoint independently, covers all 16 codes against all 256 scale bytes, and checks a caller-supplied output across partial panels at N65, K80.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/09-scaled-dequant
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

Which scale covers channel 64 at K72 when K is 80?

<details><summary>Answer</summary>

K72 is in global group 4, so use `scales[64,4]`. The bytes sit in panel (1,1), local row 0 and local group 0.

</details>

[NVIDIA NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) · [Previous](../08-dequant-lookup/README.md) · [RDNA 4 format](../README.md) · [Next](../10-fp8-wmma/README.md)
