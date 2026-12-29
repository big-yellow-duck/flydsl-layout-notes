# Decode selected NVFP4 expert weights

Start with the [NVFP4 codebook and scales](../../../14-quantized-matmul/nvfp4/format/README.md). Each expert has its own FP32 multiplier for each projection. An expert ID chooses a matrix, a row chooses an output channel and each group of 16 weights along K chooses a scale. The same expert can supply several routes.

## From checkpoint bytes to BF16

Run `decode_experts(packed, scales, factors, routes, out=None)` on one projection at a time. It returns a contiguous BF16 tensor in route order. No sorting, repacking or routing coefficients are needed. Use small examples for learning because the output holds every decoded weight for every route.

| Input | Type | Contiguous shape | Unit |
| --- | --- | --- | --- |
| packed | uint8 | (E, N, K/2) | Low nibble first |
| scales | uint8 | (E, N, K/16) | E4M3FN bits |
| factors | float32 | (E,) | One multiplier per expert |
| routes | int32 | (R,) | Flattened top-k IDs |
| out | bfloat16 | (R, N, K) | One result per weight |

For gate/up, N = 2I and K = H. For down, N = H and K = I. Both inputs have K divisible by 16. A negative ID or an ID beyond E − 1 produces a zero matrix. The learning examples use small explicit launch bounds and aligned buffers. Expert strides use a widened index.

| Lesson | Values per lane | Packed load | BF16 store | Median latency saved |
| --- | ---: | ---: | ---: | ---: |
| [01 · Expert weights](01-expert-weights/README.md) | 1 | 8 bits | 16 bits | Baseline |
| [02 · Nibble pairs](02-nibble-pairs/README.md) | 2 | 8 bits | 32 bits | 36.41% over 01 |
| [03 · Wide loads](03-wide-loads/README.md) | 4 | 16 bits | 64 bits | 16.29% over 02 |

Each step improved every tested case on gfx1151. Four values per lane is the last setting that met this criterion. Some wider loads were faster for specific shapes. See [all measurements and rejected candidates](../../../../../experiments/nvfp4-moe-format/README.md).

## What if the next operation is a dot product?

Writing 16 BF16 values costs 32 output bytes for every eight checkpoint bytes and one scale byte. A dot can use those values inside the wave. Continue to the [RDNA 3 projection experiments](../rdna3/format/README.md) to compare implementations with a shared FP32 output.

On RDNA 4, [expand each expert to FP8](../rdna4/format/README.md) and share its rows across all the routes that choose it.

[Quantized MoE](../../README.md) · [NVFP4](../README.md) · [Start with one weight](01-expert-weights/README.md)
