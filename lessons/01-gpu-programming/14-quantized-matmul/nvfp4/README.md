# NVFP4

Start with [the shared format lessons](format/README.md) for packed FP4 weights and the two levels of scaling. After lesson 05, choose [RDNA 3 scaled BF16 and FP16](rdna3/format/README.md) or [RDNA 4 FP8 decode, scaled BF16 and FP8 WMMA](rdna4/format/README.md).

The [RDNA 3 and RDNA 3.5 W4A16 lessons](rdna3/w4a16/README.md) compare checkpoint-native decoding and fused BF16 WMMA. The published matmul measurements use gfx1151.

The [RDNA 4 W4A8 lesson](rdna4/w4a8/README.md) carries the repacked WMMA schedule into FP8 and applies the tensor multiplier at the BF16 store. [R9700 tuning and roofline](rdna4/w4a8/01-fused-matmul/results/README.md)

[Packed FP8 dot GEMV](rdna4/w4a8/02-packed-dot-gemv/README.md) splits K across lanes for small batches. [Compare dot4 and WMMA](rdna4/w4a8/02-packed-dot-gemv/results/README.md) on both projection shapes.

[RDNA 4 W4A8 lessons 03–08](rdna4/w4a8/README.md) measure K16 compute cost, schedule FP32 scaling, compare LDS slot counts, tune stage depth, [repack weights and scales in one pass](rdna4/w4a8/07-single-pass-repack/README.md) and [tune FP8 layouts in LDS](rdna4/w4a8/08-lds-tuning/README.md). Every WMMA lesson [selects weight load width automatically](rdna4/w4a8/01-fused-matmul/README.md#automatic-weight-loads).

For an expert dimension and routed rows, continue to [NVFP4 MoE](../../17-quantized-moe/nvfp4/README.md).

[Quantized matmul](../README.md)
