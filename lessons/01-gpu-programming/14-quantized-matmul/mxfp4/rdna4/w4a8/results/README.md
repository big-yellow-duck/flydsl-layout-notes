# MXFP4 projection timings on gfx1201

Lesson 04 selects between two configurations of lesson 03's fused kernel. Both apply the K32 scale to the FP32 partial sum. The 16-row tile was faster at M=1 and 16 on both projections. The 64-row tile was faster from M=64 through M=1024. Intermediate row counts use the next measured M bucket, capped at 1024.

The table shows median milliseconds for the two candidates on one Radeon AI PRO R9700. Each graph starts from BF16 activations and the same channel-first checkpoint and includes the activation cast to E4M3FN. Five shuffled batches of five graph replays follow warm-up. Scale bytes were sampled from 117 through 125, inclusive. The benchmark checks 16 output channels across every activation row against independently decoded weights. Dense FP8 and BF16 controls are available in the raw data. [Current results](fused-projections-gfx1201.json) · [Earlier measurements with weights rounded to FP8](projections-gfx1201.json)

| Projection | M | Fused tile M=16 (ms) | Fused tile M=64 (ms) |
| --- | ---: | ---: | ---: |
| Down | 1 | 0.092 | 0.149 |
| Down | 16 | 0.095 | 0.166 |
| Down | 64 | 0.428 | 0.177 |
| Down | 256 | 1.817 | 0.628 |
| Down | 512 | 3.567 | 1.240 |
| Down | 1024 | 6.691 | 2.498 |
| Gate/up | 1 | 0.237 | 0.311 |
| Gate/up | 16 | 0.238 | 0.319 |
| Gate/up | 64 | 0.885 | 0.351 |
| Gate/up | 256 | 3.436 | 1.292 |
| Gate/up | 512 | 6.634 | 2.629 |
| Gate/up | 1024 | 12.352 | 5.338 |

Down is N=5120, K=17408. Gate/up is N=34816, K=5120. Lesson 06 timings start with prepared weights and prequantized activations. [Lesson 06 register and LDS measurements](repacked-registers-vs-pr1374.md)

## LDS layouts and repacking

The table shows median milliseconds with the corrected K32 scale handling. The first three columns use lesson 05 with checkpoint rows. The last uses lesson 06 with the same padded schedule and prepacked words. All four include the BF16-to-FP8 activation cast on every replay. Repacking runs once before capture. [Current samples](fused-staging-gfx1201.json) · [Archived measurements that included repacking](staging-gfx1201.json)

| Projection | M | Compact | Padded | Padded + swizzled | Prepared forward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 0.097 | 0.085 | 0.082 | 0.073 |
| Down | 64 | 0.187 | 0.183 | 0.175 | 0.166 |
| Gate/up | 1 | 0.237 | 0.225 | 0.231 | 0.191 |
| Gate/up | 64 | 0.365 | 0.348 | 0.344 | 0.329 |

Run from the repository root on gfx1201.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/tune.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/tune.py --staging --m 1 64
```

[Repacked lesson versus FlyDSL PR 1374 on checkpoint weights](repacked-vs-pr1374.md) · [RDNA 4 W4A8 lessons](../README.md)

Lesson 12 uses one prefetched GEMM for register and LDS placements. It now uses the ALU decoder for all folded weights. [Fixed-decoder comparison](folded-decoder-r9700.json) · [Earlier ten-shape comparison against the PR](unified-lane-vs-pr1374-gfx1201.json) · [Lesson 12](../12-panel-waves/README.md)

Lessons 06–12 isolate each change at the same launch geometry across both checkpoint projections. [Prepared-forward timings](feed-steps.md)

Lesson 12 also has R9700 deployment schedules for all 88 shapes from AITER PR 8835. [Tuned configurations, timings, and verification](../../../../../../../experiments/rdna4-w4a8-prefetch/aiter8835-gfx1201/README.md)
