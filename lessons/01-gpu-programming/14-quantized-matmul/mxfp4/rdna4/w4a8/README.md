# RDNA 4 · MXFP4 W4A8

Multiply E4M3FN activations `A[M,K]` by checkpoint-native MXFP4 weights `W[N,K]`. One scale byte covers 32 consecutive weights per channel. A register LUT expands each four-byte word into eight weights. RDNA 4 WMMA multiplies the two FP8 operands, accumulates in FP32, and returns a BF16 matrix.

Start with the [shared format and LUT exercises](../../format/README.md). The matmul launchers accept contiguous `torch.float8_e4m3fn` activations on gfx1201. For BF16 inputs in the benchmark, `a.to(torch.float8_e4m3fn)` runs on every replay. Activation scaling is unity. In lesson 02, decoded weights saturate at ±448, round tiny values to FP8 subnormals or zero, and preserve a NaN scale. This conversion can change the result for valid MXFP4 checkpoints. Lessons 03–09 apply the K32 scale after WMMA in FP32. Lessons 10–12 fold scales losslessly into E5M2 when possible and fall back to grouped scaling. The fused paths require complete 32-weight groups. Lesson 02 also handles a partial final group.

| Lesson | Follow the data |
| --- | --- |
| [02 · Decode weights for dense FP8 matmul](02-dequant-matmul/README.md) | Materialize one byte per decoded weight and call scaled matmul. |
| [03 · Fuse the LUT into FP8 WMMA](03-fused-dequant-matmul/README.md) | Stage eight FP8 values in LDS or publish them directly to operand registers. |
| [04 · Tune the projection across M](04-tune-matmul/README.md) | Copy 03 and select a fused tile height from gfx1201 measurements. |
| [05 · Map FP8 rows to LDS banks](05-lds-bank-conflicts/README.md) | Copy 04 and select compact, padded, or swizzled B rows with `b_lds_layout`. |
| [06 · Repack weights for repeated forwards](06-repacked-weights/README.md) | Copy 05 and prefetch word-major weights into registers or LDS. |
| [07 · Pack weights in WMMA lane order](07-wmma-lane-weights/README.md) | Reorder whole words into N16 panels while preserving checkpoint nibble order. |
| [08 · Decode one word into two WMMA registers](08-split-nibble-decode/README.md) | Place K0–3 in low nibbles and K4–7 in high nibbles for a direct two-register decode. |
| [09 · Stage B in WMMA fragment order](09-fragment-lds/README.md) | Publish eight decoded bytes per lane using the fragment option of the existing B LDS layout. |
| [10 · Fold K32 scales into E5M2 operands](10-folded-scales/README.md) | Carry each block’s relative scale in E5M2 and restore the shared channel factor in FP32. |
| [11 · Build E5M2 magnitudes in registers](11-register-magnitudes/README.md) | Construct the two magnitude words with integer arithmetic, including subnormal encodings. |
| [12 · Tune wave ownership of output panels](12-panel-waves/README.md) | Select interleaved or adjacent M16/N16 output panels with `panel_waves`. |
| [13 · Double-buffer the LDS stage](13-double-buffered-lds/README.md) | Alternate slots for each shared operand with `lds_buffers`. |
| [14 · Tune the double-buffered GEMM](14-tune-double-buffered-lds/README.md) | Search geometry, then cache policy and block traversal, with CSV checkpoints. |

Each step keeps the same prefetch order and the independent `left_in_registers` and `right_in_registers` controls. From lesson 07, B staging derives a load width of one, two, or four packed words per lane from the tile and wave geometry. Lesson 09 adds `"fragment"` to the existing B LDS layout. Lesson 12 introduces `panel_waves` and lesson 13 adds `lds_buffers`. Lessons 07–11 inherit the lesson 06 schedule selector. Lesson 12 also supplies the measured R9700 defaults for the complete folded kernel. Prepare each lesson’s weight representation once and reuse it across forwards.

[Matched timings for 06–12](results/feed-steps.md) · [Projection timings](results/README.md) · [RDNA 3 W4A16](../../rdna3/w4a16/README.md) · [MXFP4](../../README.md)
