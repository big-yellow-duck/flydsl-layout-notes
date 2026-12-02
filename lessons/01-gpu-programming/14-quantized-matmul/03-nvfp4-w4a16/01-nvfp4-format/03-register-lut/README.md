# 03 · Decode eight weights with a register LUT

Give each lane four packed bytes from one channel. It produces eight adjacent BF16 weights. In a block of 32 lanes, the packed view covers 128 bytes, the scale view covers 16 groups, and the output view covers 256 weights.

## Read complete checkpoint groups

A row-wise NVFP4 group holds 16 four-bit E2M1 weights in eight `uint8` bytes and shares one E4M3FN block scale. A `uint8` byte holds two weights. The tensor also has one FP32 multiplier. [NVIDIA ModelOpt checkpoint layout](https://docs.nvidia.com/nemo/automodel/nightly/nemo-automodel/nemo_automodel/components/quantization/nvfp4)

The Unsloth and NVIDIA Qwen3.8-27B NVFP4 Safetensors headers both show these layer-zero down-projection shapes for `(N,K) = (5120,17408)`. [Unsloth checkpoint](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/main/model.safetensors) · [NVIDIA checkpoint shard](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/blob/main/model-00001-of-00003.safetensors)

| Payload | Unsloth Compressed Tensors | NVIDIA ModelOpt |
| --- | --- | --- |
| Packed weights | `weight_packed`, U8 `(5120,8704)` | `weight`, U8 `(5120,8704)` |
| Block scales | `weight_scale`, E4M3FN `(5120,1088)` | `weight_scale`, E4M3FN `(5120,1088)` |
| Tensor scale field | `weight_global_scale`, FP32 `(1,)` divisor | `weight_scale_2`, FP32 scalar multiplier |

Pass the packed and scale tensors as stored. The launcher views the E4M3FN scales as bytes. Pass `weight_scale_2` as the tensor multiplier for ModelOpt, or the reciprocal of `weight_global_scale` for the Unsloth export. [Compressed Tensors scale convention](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py)

## Map a flat block ID to a channel and K tile

The launch grid puts all `N * blocks_k` blocks on X. Each block covers up to 256 weights in one channel. K tiles advance first in the block layout, so `idx2crd` recovers the channel in `block_row` and the K tile in `block_col`.

```python
blocks_k = fx.ceildiv(k, BLOCK_K).value
block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
flat_block_idx = fx.block_idx.x
block_coords = fx.idx2crd(flat_block_idx, block_layout)
block_row = fx.get_scalar(block_coords[0])
block_col = fx.get_scalar(block_coords[1])
```

Divide the packed, scale, and output views into block tiles of 128 bytes, 16 scale groups, and 256 BF16 values. Slice all three at the same `(block_row, block_col)`. Within those slices, lane `t` starts at packed byte `4*t`, reads scale slot `t // 2`, and writes BF16 slots `8*t` through `8*t+7`.

For `(N,K) = (2,272)`, flat block 3 maps to row 1 and K tile 1. Lanes 0 and 1 write weights 256–271 in channel 1 and share that tile's first scale. The other lanes skip their copies.

## Follow the first packed word

![Four bytes of 0x32 give four even selectors of 2 and four odd selectors of 3.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format/03-register-lut/word-selectors.svg)

For channel 0, lane 0 reads four `0x32` bytes as the little-endian word `0x32323232`. Mask the low three bits of each nibble to form two selector words. One `perm_b32` looks up four even magnitudes and the other looks up four odd magnitudes. Each selected byte supplies FP32 bits 29–22. The code supplies the sign and the high exponent bit. For code `0x2`, the table returns `0xfe`, yielding FP32 bits `0x3f800000` for 1.0. Code `0x3` gives 1.5.

Lanes 0 and 1 read the two 32-bit words in scale group 0. At scale `0x38` and tensor multiplier 0.5, lane 0 writes four `(0.5, 0.75)` pairs in one 128-bit copy. The exercise takes a stored K that is a multiple of 16. The launcher checks four-byte alignment for the packed buffer and 16-byte alignment for the output. Complete groups keep each row stride aligned.

## Practice

Fill `even_codes` in [practice.py](practice.py). Preserve the three magnitude bits in each byte’s low nibble. The [solution](solution.py) checks aligned outputs, a 272-weight row whose second block has two active lanes, and all 4,096 code–scale combinations.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format
pixi run python "$format/03-register-lut/practice.py"
pixi run python "$format/03-register-lut/solution.py"
```

The capstone benchmark compares arithmetic and LUT decoding at the same lane and block geometry. It also compares scalar and wide output copy requests. Inspect the generated ISA to see the actual store width. [Matched timings and ISA](../results/README.md)

## Revision question

Which lane first reads scale slot 1?

<details>
<summary>Answer</summary>

Lane 2 begins at weight 16. The first two lanes cover weights 0–15 and share scale slot 0.

</details>

[Previous · Checkpoint rows](../02-dequant-2d/README.md) · [Format](../README.md) · [Next · E4M3FN scale bits](../04-e4m3-scale/README.md)
