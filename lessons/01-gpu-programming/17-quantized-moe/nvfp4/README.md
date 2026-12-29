# NVFP4 routed experts

Start by [decoding selected expert weights](format/README.md). Continue to [RDNA 3 W4A16](rdna3/w4a16/README.md) for BF16 activations or [RDNA 4 W8A8](rdna4/README.md) for per-row FP8 quantization. Each expert has its own pair of packed matrices. Each projection uses one FP32 multiplier per expert and one E4M3FN scale per 16 weights along K. The router supplies a separate coefficient for every selected slot.

| For a refresher on… | Read… |
| --- | --- |
| Nibble order and scale arithmetic | [NVFP4 format](../../14-quantized-matmul/nvfp4/format/README.md) |
| Decoding into BF16 | [RDNA 3 lookup](../../14-quantized-matmul/nvfp4/rdna3/format/README.md) |
| Feeding FP8 WMMA on RDNA 4 | [W8A8 decode, prefill and selector](rdna4/w8a8/README.md) |
| Feeding dot and WMMA instructions | [NVFP4 W4A16 matmul](../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) |

The MoE lessons add a leading expert axis, a gather for gate/up and an inverse scatter for down. The layer starts with ordinary packed rows in the original checkpoint layout. It never needs a precomputed permutation of the weights.

[Quantized MoE](../README.md) · [Next · Format](format/README.md) · [RDNA 3](rdna3/README.md) · [RDNA 4](rdna4/README.md)
