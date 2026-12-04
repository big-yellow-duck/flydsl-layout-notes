# 14.2 · MXFP8 block-scaled matmul

MXFP8 stores an FP8 value per byte and shares one E8M0 scale across 32 values. This series uses E4M3FN on both operands and applies their independent scales along K. The examples follow row-major A and B from their original byte tensors through a BF16 result.

| Step | What you learn |
| --- | --- |
| [01 · MXFP8 format](../../format/README.md) | Read E4M3FN and E8M0, then widen and scale vector chunks with explicit lane ownership. |
| [02 · Decode, then multiply](02-dequant-matmul/README.md) | Write both dense BF16 operands and pass them to a separate matmul. |
| [03 · Fuse decode into matmul](03-fused-dequant-matmul/README.md) | Decode directly into a BF16 WMMA stage and keep both source operands in their original layouts. |

The pipeline benchmark times GPU graph nodes from the original FP8 and E8M0 tensors through the final BF16 output. It compares fused FlyDSL, two standalone FlyDSL decodes followed by `torch.matmul`, and TorchInductor decode followed by `torch.matmul`. The standalone decoder measurements time the FP8-to-BF16 conversion by itself. [Measurements and commands](results/README.md)

[Previous · Repack MXFP4 weights once](../../../mxfp4/rdna3/w4a16/06-repacked-weights/README.md) · [Quantized matmul](../../../README.md) · [Start · MXFP8 format](../../format/README.md)
