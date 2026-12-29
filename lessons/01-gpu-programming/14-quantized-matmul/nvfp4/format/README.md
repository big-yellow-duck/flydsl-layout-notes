# 14.3.1 · NVFP4 format and standalone dequantization

NVFP4 represents a weight as an E2M1 value times an E4M3 block scale times an FP32 tensor scale. The block scale is shared by 16 elements. The tensor scale adjusts the range of the entire tensor so the smaller E4M3 scales can describe the ranges of individual blocks. [NVIDIA Transformer Engine NVFP4 format](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)

The format exercises write a dense BF16 matrix `W[N,K]`. Follow channel 0 across the boundary at `k=16`, then tune checkpoint-native decode. Each channel has its own packed K axis and its own scale blocks. Each block holds **16 four-bit E2M1 weights in eight `uint8` bytes**, with one E4M3FN scale byte. Checkpoint inputs require positive K divisible by 16, exactly `(N, K/2)` packed bytes and `(N, K/16)` scale bytes, and one FP32 tensor scale. The last GPU launch tile may leave lanes idle while every stored group remains complete.

| Exercise | What changes |
| --- | --- |
| [01 · Decode one 16-weight block](01-dequant-1d/README.md) | Read an E2M1 code, an E4M3FN block scale, and the tensor multiplier. |
| [02 · Decode checkpoint rows](02-dequant-2d/README.md) | Map one or two dense weights per lane to the original weight and scale rows. |
| [03 · Decode eight weights with a register LUT](03-register-lut/README.md) | Decode four packed bytes with two permutes and store eight BF16 values with one 128-bit copy. |
| [04 · Decode the E4M3FN scale with bit operations](04-e4m3-scale/README.md) | Build FP32 bits directly and check the exceptional encodings. |
| [05 · Reuse one scale across two words](05-scale-reuse/README.md) | Compare eight and 16 weights per lane, then tune block size and aligned copies. |

## Choose a decoder after lesson 05

- [RDNA 3 and 3.5](../rdna3/format/README.md) repack panels and fold both scales into BF16 or FP16 lookup tables. [Two lookups per expert](../rdna3/format/08-expert-palettes/README.md) keeps the original packed bytes and uses one table per expert.
- [RDNA 4](../rdna4/format/README.md) expands the codes to exact FP8 values, then applies both scales to weights or K16 WMMA partials.

| E2M1 magnitude bits | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Magnitude | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |

The top bit adds the sign. E4M3 has its own exponent and mantissa, so the scale can be a value such as `1.5`. The combined scale in the example below is `1.5 × 0.5 = 0.75`. A weight near `0.78` can be quantized at that scale to E2M1 code `0x2` and recovered as `0.75`.

## Follow the same scale boundary into matmul

The scalar decode and matmul trace stores B with shape `(K,N) = (32,9)`. Its packing flattens B in row-major order and puts even indices in the low nibble of each byte. A block scale belongs to one column and exactly 16 K rows, so the scale tensor has shape `(2,9)`. The example uses tensor scale `0.5`. NVIDIA's native kernels have their own scale layouts and also support a 2D weight scaling recipe. [NVIDIA block-scale conversion](https://docs.nvidia.com/deeplearning/cudnn/latest/operations/BlockScaling/nvfp4_block_scale_conversion)

![B[15,1] and B[16,1] both use E2M1 code 0x2. Their E4M3 scale bytes decode to 1 and 1.5, giving weights 0.5 and 0.75 with tensor scale 0.5.](../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/format/scale-boundary.svg)

Follow column 1 across the K boundary. Rows 15 and 16 have the same E2M1 code, `0x2`, which means 1. Their E4M3 bytes are `0x38` and `0x3c`. Both have exponent field 7, giving a power of `2^(7 − 7) = 1`. The mantissa fields are 0 and 4, giving block multipliers `1 + 0/8 = 1` and `1 + 4/8 = 1.5`. After applying the tensor multiplier, the weights are `0.5` and `0.75`.

A full 16-weight block stores eight weight bytes and one scale byte. The tensor multiplier adds four bytes once. The exercise stores 288 weights in 144 packed bytes, 18 scale bytes, and one FP32 multiplier.

## Revision question

What happens to both recovered weights if the tensor scale doubles?

<details><summary>Answer</summary>

They become `1.0` and `1.5`. The nibbles and block scales stay the same, while each recovered value uses the new tensor multiplier.

</details>

[Previous · Fused MXFP8 matmul](../../mxfp8/rdna3/w8a16/03-fused-dequant-matmul/README.md) · [NVFP4 W4A16](../rdna3/w4a16/README.md) · [Start · Decode one block](01-dequant-1d/README.md)
