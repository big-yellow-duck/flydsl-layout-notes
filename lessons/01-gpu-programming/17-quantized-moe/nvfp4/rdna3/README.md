# NVFP4 MoE on RDNA 3

[Format lessons 04–06](format/README.md) measure three ways to feed a complete routed dot from native NVFP4 bytes. [W4A16](w4a16/README.md) uses wave32 BF16 WMMA for full row tiles and packed BF16 dot products for sparse batches. The examples and profiler results were checked on AMD Radeon 8060S (`gfx1151`, RDNA 3.5). The folder follows the [quantized matmul](../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) convention. Other RDNA 3 chips may need different launch sizes.

The [performance report](w4a16/results/README.md) separates measured graph latency, instruction counts and independent throughput controls. Every lesson includes a standalone launcher and its own small reference.

[NVFP4](../README.md) · [Next · Projection format](format/README.md) · [W4A16](w4a16/README.md) · [Integrated dispatch](w4a16/11-integrated-dispatch/README.md) · [Prefill row reuse](w4a16/12-prefill-row-reuse/README.md)
