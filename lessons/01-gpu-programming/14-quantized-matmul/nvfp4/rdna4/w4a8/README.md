# RDNA 4 · NVFP4 W4A8 matmul

Start with the [K16 FP8 WMMA example](../format/10-fp8-wmma/README.md), then continue to [01 · Fused matmul with repacked weights](01-fused-matmul/README.md).

This path ports the [RDNA 3 repacked WMMA kernel](../../rdna3/w4a16/06-repacked-weights/README.md). It retains the panel layout and scheduling choices, uses FP8 activation and weight fragments, and applies the tensor multiplier at the BF16 store. The [R9700 measurements](01-fused-matmul/results/README.md) cover prepared weights and the complete repack-plus-matmul pipeline.

[Large batches](01-fused-matmul/results/large/README.md) compare tuned WMMA and BF16 torch.mm through M=8196, including activation conversion and checkpoint preparation.

Continue to [02 · Packed FP8 dot GEMV](02-packed-dot-gemv/README.md) to split K across lanes and [compare the two kernels at M=1–16](02-packed-dot-gemv/results/README.md).

[NVFP4](../../README.md) · [Quantized matmul](../../../README.md)
