# RDNA 4 · Expert format

The [shared exercises](../../format/README.md) decode a weight for every route. [04 · FP8 experts](04-fp8-experts/README.md) instead expands each expert matrix once per call. Two tokens choosing the same expert can then read the same row.

The format exercise ends with three tensors. The [first W8A8 matmul](../w8a8/01-routed-matmul/README.md) uses the FP8 values inside WMMA, the E4M3FN block scales inside the K loop and the FP32 expert factors after the loop.

[RDNA 4 roadmap](../README.md) · [Next · FP8 experts](04-fp8-experts/README.md)
