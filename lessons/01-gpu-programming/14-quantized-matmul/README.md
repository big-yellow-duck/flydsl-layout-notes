# 14 · Quantized matrix multiplication

Start with the MXFP4 format and decode the weights into BF16 for the [stage 15 matmul](../13-matmul/15-edge-load-widths/README.md). Then fuse decoding into the mixed-width WMMA pipeline. The fused kernels prefetch compact operands, decode into BF16 tile storage, accumulate in FP32, and return BF16 output. The [RDNA 4 MXFP4 path](mxfp4/rdna4/w4a8/README.md) stages FP8 operands for WMMA. Follow the weight-format index to find the shared format lessons, supported GPU targets, and activation schemes. The fused kernels use the [BF16 tuning configuration fields](../13-matmul/README.md#read-a-tuning-configuration) for tile geometry, staged K, and wave ownership.

| Weight format | What to trace |
| --- | --- |
| [01 · MXFP4](mxfp4/README.md) | Fuse the register LUT into B staging, tune tile geometry and LDS layout, repack weights for repeated forwards, then compare one and two LDS slots. |
| [02 · MXFP8](mxfp8/README.md) | Decode E4M3FN and E8M0, vectorize the conversion, then compare separate decode and fused WMMA. |
| [03 · NVFP4](nvfp4/README.md) | Decode scaled BF16 on RDNA 3 or [FP8 with K16 scaling on RDNA 4](nvfp4/rdna4/format/README.md), compare unfused and fused matmul across activation row counts, and tune fused LDS staging and reusable weights. |
| [04 · FP8](fp8/README.md) | [Decode and repack E4M3FN](fp8/rdna3/format/README.md). Multiply BF16 activations by E4M3FN weights. Compare scalar and packed expansion, then select wave reductions, split-K and larger WMMA tiles. |

[Previous: BF16 matmul](../13-matmul/README.md) · [Next · BF16 MoE](../15-bf16-moe/README.md) · [GPU programming](../README.md) · [Course overview](../../../README.md)

The MXFP4, MXFP8 and NVFP4 launchers select a configuration for each tuned shape. `right_in_registers`
is one of the search dimensions alongside tile geometry, split-K, and cache policy.
The W4A16 search can also vary A staging. MXFP8 has a cooperative A path. Use
the measured shape default or pass an explicit config to compare alternatives on your
workload. [Why B registers can help](../13-matmul/16-right-register-staging/README.md#why-put-b-in-registers)

The results show the measured configurations and pipeline timings for each shape. [MXFP8 results](mxfp8/rdna3/w8a16/results/README.md#full-matmul-pipelines) · [NVFP4 results](nvfp4/rdna3/w4a16/results/README.md#checkpoint-native-fused-versus-unfused)

[RDNA 4 NVFP4 W4A8](nvfp4/rdna4/w4a8/README.md) uses native FP8 WMMA and K16 block scaling. [R9700 roofline and register audit](nvfp4/rdna4/w4a8/01-fused-matmul/results/README.md)

[Packed FP8 dot GEMV](nvfp4/rdna4/w4a8/02-packed-dot-gemv/README.md) splits K across lanes for small batches. [Compare dot4 and WMMA](nvfp4/rdna4/w4a8/02-packed-dot-gemv/results/README.md) on both projection shapes.

[FP8 W8A16 on gfx11](fp8/rdna3/w8a16/README.md) selects a schedule from M, N and K. A tensor or output-channel scale can be applied once after K. [FP8 results](fp8/rdna3/w8a16/results/README.md) compare three fused lessons, separate decode plus BF16 matmul and resident BF16 weights.

Fixed-geometry measurements show how masking the K tail after decoding affects MXFP4 and NVFP4. [K-tail timings](results/README.md#masking-the-quantized-k-tail)
