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

## After 07 · Follow M through one projection

Keep N = K = 5120 and change the number of rows in A. All three examples read the
same split-nibble words and E8M0 scales from lesson 06. Each branch starts from
07 and fixes one schedule from the [gfx1151 selector](https://github.com/ROCm/aiter/blob/fa5432ae07ffd5029c1231da826e2327b00ca155/aiter/ops/flydsl/kernels/gemm/mxfp4_w4a16/selector/gfx1151.py).
The examples expose no additional tuning parameters.

| Branch | Example | What changes as more rows share a weight |
| --- | --- | --- |
| [Small M](small/README.md) | M = 1 · Dot2 | Split K across four waves. Each lane accumulates one output column. |
| [Medium M](medium/README.md) | M = 80 · General | Fill five WMMA row fragments and reuse a scale table across four packed words. |
| [Large M](large/README.md) | M = 256 · Pipeline | Share both operands across eight waves and decode the next B stage before computing the current one. |

### Where the selector changes its mind

These are sampled dispatch decisions for 40 CUs on gfx1151. Read down a column to
vary M or across a row to vary the projection. The [timings](results/dense-branches.md)
compare each branch with 07 at its own example shape.

| M | N=5120, K=5120 | N=14336, K=5120 | N=5120, K=17408 | N=96, K=5120 |
| ---: | --- | --- | --- | --- |
| 1, 8 | Dot2 | General | General | Dot2 |
| 9, 64, 80, 96 | General | General | General | General |
| 112 | Pipeline | General | Pipeline | General |
| 128 | General | Pipeline | General | General |
| 144, 192, 256 | Pipeline | Pipeline | Pipeline | General |
| 257, 512, 1024 | General | Pipeline | Pipeline | General |

At M=1 a wider projection already supplies many independent columns. A longer K
also changes the cost of the reduction. Both can send the work back to General.
At M=257 the square projection fits the selector's cache budget and General rotates
the column order between row tiles. The wider projection stays on Pipeline.
Use the branches to study why the choices differ. The production selector handles
other sizes, tails and fallback schedules.

[Previous · Mixed-width BF16 edge loads](../../../../13-matmul/15-edge-load-widths/README.md) · [Quantized matmul](../../../README.md) · [Next · Read an MXFP4 weight](../../format/README.md)
