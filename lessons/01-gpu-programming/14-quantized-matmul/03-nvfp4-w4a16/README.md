# 14.3 · NVFP4 W4A16 matmul

The format exercises decode NVFP4 checkpoint rows to dense BF16 `W[N,K]`. The weight nibbles use the same E2M1 codes as MXFP4, with one E4M3FN byte per 16 weights and one FP32 multiplier for the tensor. The later matmul examples represent those K groups as columns of B and keep A in BF16. Their fused kernels decode to BF16 for WMMA on gfx1151 and gfx1152. Step 05 also reads the original `(N, K/2)` checkpoint weight rows and `(N, K/16)` scale rows directly. [NVIDIA Transformer Engine NVFP4 format](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)

| Sub-lesson | What to trace |
| --- | --- |
| [01 · NVFP4 format and standalone dequantization](01-nvfp4-format/README.md) | Decode checkpoint rows to BF16, then tune the register LUT, E4M3FN conversion, scale reuse, and packed multiplication. |
| [02 · Decode one weight per thread](02-scalar-dequant/README.md) | Expand the packed weights to dense BF16, then call the BF16 matmul. |
| [03 · Fuse arithmetic decode into staging](03-fused-staging/README.md) | Decode into the B tile in LDS and handle a scale change within a K stage. |
| [04 · Decode with a register lookup](04-lut-decode/README.md) | Use two register lookups for eight E2M1 magnitudes and keep the two scale multiplications. |
| [05 · Reuse decoded scales](05-scale-reuse/README.md) | Reuse an E4M3 scale across K weights and run directly from checkpoint rows. |

## Tune the fused stages

Choose settings by shape on the target GPU. The tuner uses the K-major staging fixtures and searches both A and B staging routes, tile and wave geometry, K-stage depth, split-K, unroll, cache policy, and eligible group traversal. It searches the scale-reuse kernel first and remeasures leading configurations for arithmetic and LUT decode. The small-N pass starts from the Stage 16 geometries and adds LDS-A candidates. Use `--independent` to run the full search for every stage, `--beam 2` to refine more candidates per route, and `--small-n` to include the three Stage 16 shapes. [Verified selections](results/README.md)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/tune.py \
  --small-n > /tmp/nvfp4-tuning.json
```

[Previous · Fused MXFP8 matmul](../02-mxfp8-blockscale/03-fused-dequant-matmul/README.md) · [Quantized matmul](../README.md) · [Start · NVFP4 format](01-nvfp4-format/README.md)
