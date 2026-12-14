# 14.1 · MXFP4 W4A16 matmul

Start with [stage 15's BF16 matmul](../../../../13-matmul/15-edge-load-widths/README.md). Keep the activations in BF16 and change how weights are stored. MXFP4 uses a four-bit floating-point code for each weight and a shared scale for each group of 32 weights along K. Follow one weight through its code, its scale, and its use in a dot product.

| Sub-lesson | What to trace |
| --- | --- |
| [01 · Read an MXFP4 weight](../../format/README.md) | Pack and decode E2M1 weights, then decode eight weights per lane with the [register LUT](../../format/03-register-lut/README.md). |
| [02 · Decode MXFP4, then run BF16 matmul](02-dequant-matmul/README.md) | Use the LUT to write dense BF16 channel-first weights, then pass them to `F.linear`. |
| [03 · Fuse decode into BF16 matmul](03-fused-dequant-matmul/README.md) | Use the same LUT during B staging and feed WMMA from LDS or registers. |
| [04 · Tune matmul across M](04-tune-matmul/README.md) | Reuse decoded B across taller M tiles and choose between fused and two-launch matmul for the Quark projections. |
| [05 · Remove LDS bank conflicts](05-lds-bank-conflicts/README.md) | Tune baseline, padded, and padded/swizzled LDS rows with `b_lds_mode`. |
| [06 · Repack weights once](06-repacked-weights/README.md) | Pack split-nibble words across neighboring channels at load time and decode with scaled BF16 byte tables. |
| [07 · Double-buffer the LDS stage](07-double-buffered-lds/README.md) | Alternate slots for whichever operands use LDS. Both operands can use registers. |

All fused lessons from 03 through 07 accept `Config(..., right_in_registers=True)`. Direct B can help when there is little reuse across waves. The effect depends on the tile, K depth, and whether the weights are prepared. [Matched placement benchmarks](../../../../../../experiments/mxfp4-w4a16-optimization/results/right-in-registers-gfx1151.md)

[Previous · Mixed-width BF16 edge loads](../../../../13-matmul/15-edge-load-widths/README.md) · [Quantized matmul](../../../README.md) · [Next · Read an MXFP4 weight](../../format/README.md)
