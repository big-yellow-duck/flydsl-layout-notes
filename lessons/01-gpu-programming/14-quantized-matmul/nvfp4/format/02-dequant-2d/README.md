# 02 · Decode checkpoint rows

Treat each output channel as a vector along K. The original checkpoint stores packed weights with shape `(N, K/2)` and E4M3FN scale bytes with shape `(N, K/16)` for K divisible by 16. The output is contiguous BF16 `W[N,K]`. [Compressed-tensors NVFP4 checkpoint layout](https://docs.vllm.ai/en/v0.16.0/api/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4/)

## Give each lane two adjacent weights

| View | Shape at `(N,K)=(2,32)` | Row stride in elements |
| --- | --- | --- |
| Packed weights | `(2,16)` | 16 bytes |
| E4M3FN scales | `(2,2)` | 2 bytes |
| BF16 output | `(2,32)` | 32 BF16 values |

![Two channels start separate packed rows and use separate second-block scales. Lane 8 writes each channel’s weight 16.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/format/02-dequant-2d/checkpoint-rows.svg)

The kernel creates these three global views. The launch puts all blocks on X. `fx.idx2crd` maps the flat block ID to `(block_row, block_col)`, where `block_row` selects the channel and `block_col` selects the K tile. In the two-weight path, a block of 32 lanes covers 64 weights from that channel.

```python
packed_tiles = fx.flat_divide(packed_view, (1, block_k // 2))
scale_tiles = fx.flat_divide(scale_view, (1, block_k // GROUP_K))
output_tiles = fx.flat_divide(output_view, (1, block_k))
```

Slice each tiled view at the same `(block_row, block_col)`. Then divide the selected block views into lane-sized spans. The packed source uses `packed_tile`, the scale source uses `scale_slot`, and the output uses `lane`. All three are local to the selected block.

Follow lane 8 of flat block 1, which maps to channel 1 and K tile 0. It owns weights 16 and 17 and reads packed byte `[1,8] = 0x54`. The low nibble decodes to 2.0. Scale slot `[1,1] = 0x01` is the smallest positive E4M3FN subnormal, `2⁻⁹`. With tensor multiplier 0.5, the lane writes `W[1,16] = 2⁻⁹ = 0.001953125`. The high nibble is 3.0 and the lane writes `W[1,17] = 0.0029296875`. In the scalar path, lanes 16 and 17 write those weights separately.

At `(N,K)=(256,3072)`, the earlier arithmetic sweep measured 14.78 µs with one scalar weight per lane and 10.47 µs with one byte per lane. Both paths use 64-thread blocks and the same arithmetic decoder. [Archived full-block samples](../../rdna3/format/results/gfx1151-dequant-full-blocks.json)

## Practice

Fill `scale_slot` and then `packed_tile` in [practice.py](practice.py). Both lane layouts derive these coordinates from the lane's first weight within the block. In the scalar path, two neighboring lanes share one packed byte. In the two-weight path, each lane has its own byte. The [solution](solution.py) checks both paths at K of 32 and 80, with an offset output and guard values at both ends.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format
pixi run python "$format/02-dequant-2d/practice.py"
pixi run python "$format/02-dequant-2d/solution.py"
```

## Revision question

Which byte offset does lane 8 use in channel 1, relative to the start of the entire packed matrix?

<details>
<summary>Answer</summary>

Channel 1 begins at byte 16. Lane 8 reads byte 8 within that channel, so the packed offset is 24.

</details>

[Previous · Decode one group](../01-dequant-1d/README.md) · [Format](../README.md) · [Next · Register LUT](../03-register-lut/README.md)
