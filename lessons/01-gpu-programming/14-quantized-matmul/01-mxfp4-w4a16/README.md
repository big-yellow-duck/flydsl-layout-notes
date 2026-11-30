# 14.1 · MXFP4 W4A16 matmul

Start with [stage 15's BF16 matmul](../../13-matmul/15-edge-load-widths/README.md). Keep the activations in BF16 and change how weights are stored. MXFP4 uses a four-bit floating-point code for each weight and a shared scale for each group of 32 weights along K. Follow one weight through its code, its scale, and its use in a dot product.

| Sub-lesson | What to trace |
| --- | --- |
| [01 · Read an MXFP4 weight](01-mxfp4-format/README.md) | Build intuition for low precision. Pack and decode E2M1 weights, then compare arithmetic and a [register LUT](01-mxfp4-format/03-register-lut/README.md) on checkpoint-style rows. |
| [02 · Run unfused dequantization](02-scalar-dequant/README.md) | Decode checkpoint-style weights into a dense BF16 buffer, then pass it to a separate linear operation. |
| [03 · Fuse decode into staging](03-fused-staging/README.md) | Decode and scale weights in the mixed-width pipeline, then publish the BF16 B tile to LDS for WMMA. |
| [04 · Decode with a register lookup](04-lut-decode/README.md) | Replace per-weight magnitude arithmetic with two byte lookups per eight weights. Compare the three implementations on the GPU. |

[Previous · Mixed-width BF16 edge loads](../../13-matmul/15-edge-load-widths/README.md) · [Quantized matmul](../README.md) · [Next · Read an MXFP4 weight](01-mxfp4-format/README.md)
