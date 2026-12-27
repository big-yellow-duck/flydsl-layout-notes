# Medium prefill · two bands per wave

The [row reuse kernel](../05-row-reuse/README.md) holds two 16-row bands in one wave. When only some experts have dozens of rows, this can cost less than sharing a 64-row stage across four waves.

[06 · Buffer loads](06-buffer-loads/README.md) changes the way the wave fetches the activation, packed bytes, scales and lookup records. It uses the same WMMA shape and requires no LDS for the projections. Compare the six recorded calls with 632 to 1,827 tokens against the [long prompt branch](../06-shared-stage/README.md).

[Prefill](../README.md) · [Next · Buffer loads](06-buffer-loads/README.md) · [Measurements](../../results/README.md)
