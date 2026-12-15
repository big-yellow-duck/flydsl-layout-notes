# 14.3 · NVFP4 W4A16 matmul

The lessons use checkpoint-native NVFP4 weight rows with two E2M1 weights per byte, one E4M3FN scale per 16 K weights, and an FP32 tensor multiplier. Lessons 06 and 07 prepare the same split-nibble 4D panels as the [standalone decoder](../format/07-dequant-lookup/README.md). WMMA accepts BF16 or FP16 activations. Packed dot uses BF16. [NVIDIA Transformer Engine NVFP4 format](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)

| Step | What you learn |
| --- | --- |
| [01 · NVFP4 format and standalone dequantization](../../format/README.md) | Decode checkpoint rows to BF16, then tune the LUT, scale decode, and lane layout. |
| [02 · Unfused dequant and matmul](02-dequant-matmul/README.md) | Materialize BF16 weights and multiply with their transposed view. |
| [03 · Fused dequant and matmul](03-fused-dequant-matmul/README.md) | Reuse a decoded scale across two LUT words and feed each tile directly to WMMA. |
| [04 · Tune matmul across M](04-tune-matmul/README.md) | Reuse a decoded B tile across more rows and select the faster pipeline for each Qwen projection. |
| [05 · Choose the B layout in LDS](05-lds-bank-conflicts/README.md) | Tune baseline, padding and padded row swizzling with checkpoint-native fused matmul. |
| [06 · Repack weights for fused inference](06-repacked-weights/README.md) | Decode K16 groups with a fixed-scale lookup table inside the WMMA kernel. |
| [07 · Packed BF16 pair dots for small M](07-packed-dot-gemv/README.md) | Feed decoded BF16 pairs directly to the dot instruction and share them across rows. |
| [08 · LDS tuning](08-lds-tuning/README.md) | Compare stage-local A and B layouts, time the WMMA kernel and check bank conflicts on gfx1151. |

[Checkpoint-native pipeline timings](results/README.md#checkpoint-native-fused-versus-unfused)

## Reproduce the fused variant sweep

The archived sweep uses K-major fixtures and searches both A and B staging routes, tile and wave geometry, K-stage depth, split-K, unroll, cache policy, and eligible group traversal. It searches the scale-reuse kernel first and remeasures leading configurations for the archived arithmetic and LUT-only kernels. The small-N pass starts from the Stage 16 geometries and adds LDS-A candidates. Use `--independent` to run the full search for every stage, `--beam 2` to refine more candidates per route, and `--small-n` to include the three Stage 16 shapes. [Verified selections](results/README.md)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/tune.py \
  --small-n > /tmp/nvfp4-tuning.json
```

[Previous · Fused MXFP8 matmul](../../../mxfp8/rdna3/w8a16/03-fused-dequant-matmul/README.md) · [Quantized matmul](../../../README.md) · [Start · NVFP4 format](../../format/README.md)
