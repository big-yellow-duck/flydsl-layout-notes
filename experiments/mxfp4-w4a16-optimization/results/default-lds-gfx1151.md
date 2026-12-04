# Default MXFP4 LDS layout on gfx1151

The historical lesson 05 default in this capture pads B by eight BF16 values per row and swaps K32 physical row bits 0 and 2 in the LDS view. The ordinary staging lane assignments feed both operand views. K64 uses linear padded rows. The archived `lds_layout="auto"` control selects this layout on K32 and K64 when the padded allocation fits. [Layout walkthrough](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/05-lds-bank-conflicts/README.md)

**All 360 profiled default dispatches recorded zero LDS bank-conflict cycles with positive indexed LDS activity.** Three dispatches per setting cover 120 settings across both projections. At down M=512, the K32 and K64 variants retain the same `ds_load_b128` and `ds_store_b128` site counts as the previous padded kernel. The K64 path at M=512 uses zero scratch bytes on both projections. [Raw samples and ISA counts](default-lds-gfx1151.json)

The lesson 05 launcher reproduced the zero-conflict result after the layout moved into that lesson. The replay matched the LDS instruction count and the LDS, VGPR, and scratch allocations for every default and padded-control dispatch in this capture. [Lesson 05 staging code](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/05-lds-bank-conflicts/solution.py)

## Fused graph timings

The default lowered the paired median in 10 of 12 matched K32 cases. Changes ranged from -7.39% to +0.64%. The K64 configurations selected in the previous tuning pass ranged from -1.29% to +0.61% with the current default. The K64 baseline geometries ranged from -1.29% to -0.01%.

The test uses Radeon 8060S (`gfx1151`), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. Down uses `(N,K) = (5120,17408)` and gate/up uses `(34816,5120)`. Both layouts read the same BF16 activations and Quark packed weights and scales from revision `93245f7c00f1a8964b66a97c6e02e2fd09080be4`, and produce BF16 output. The matched configurations use the previous lesson 04 fused settings. The selected configurations use the previous padded experiment's K64 winners. Geometry, cache settings, and K splits are fixed within each pair. [Previous padded experiment](padded-lds-gfx1151.md)

Four verification seeds each run five shuffled timing batches, with two fused calls recorded in each GPU graph and two graph replays per batch. Correctness checks cover the full FP32-accumulated reference and sign-flipped and restored graph replays. Times are medians of seed medians. Paired deltas use within-batch latency ratios. Negative values favor the current default.

| Projection | M | Matched stage K | Padded matched ms | Default matched ms | Paired Δ | Padded selected K64 ms | Default selected K64 ms | Paired Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 64 | 0.418 | 0.412 | -1.29% | 0.418 | 0.412 | -1.29% |
| Down | 16 | 64 | 0.433 | 0.434 | -0.58% | 0.433 | 0.434 | -0.58% |
| Down | 32 | 64 | 0.493 | 0.493 | -0.01% | 0.493 | 0.493 | -0.01% |
| Down | 64 | 32 | 0.540 | 0.545 | +0.37% | 0.492 | 0.488 | -0.31% |
| Down | 128 | 32 | 0.955 | 0.889 | -7.39% | 0.820 | 0.816 | -0.69% |
| Down | 256 | 32 | 1.468 | 1.421 | -2.89% | 1.392 | 1.383 | -1.00% |
| Down | 512 | 32 | 2.812 | 2.781 | -0.75% | 2.682 | 2.665 | -0.76% |
| Down | 513 | 32 | 4.353 | 4.300 | -1.64% | 3.578 | 3.581 | +0.61% |
| Down | 768 | 64 | 3.970 | 3.964 | -0.38% | 3.970 | 3.964 | -0.38% |
| Down | 1024 | 32 | 5.674 | 5.739 | +0.64% | 5.402 | 5.379 | -0.41% |
| Down | 2048 | 32 | 11.629 | 11.486 | -1.79% | 10.793 | 10.734 | -0.55% |
| Gate/up | 1 | 64 | 0.849 | 0.847 | -0.10% | 0.849 | 0.847 | -0.10% |
| Gate/up | 16 | 64 | 0.903 | 0.893 | -0.47% | 0.903 | 0.893 | -0.47% |
| Gate/up | 32 | 64 | 0.943 | 0.937 | -0.65% | 0.943 | 0.937 | -0.65% |
| Gate/up | 64 | 64 | 0.995 | 0.999 | -0.09% | 0.995 | 0.999 | -0.09% |
| Gate/up | 128 | 64 | 1.593 | 1.597 | -0.38% | 1.593 | 1.597 | -0.38% |
| Gate/up | 256 | 32 | 3.074 | 2.887 | -6.32% | 2.773 | 2.775 | -0.00% |
| Gate/up | 512 | 32 | 5.841 | 5.579 | -5.11% | 5.529 | 5.523 | -0.66% |
| Gate/up | 513 | 64 | 7.123 | 7.100 | -0.21% | 7.123 | 7.100 | -0.21% |
| Gate/up | 768 | 32 | 8.871 | 8.260 | -6.54% | 8.302 | 8.314 | +0.10% |
| Gate/up | 1024 | 32 | 11.705 | 11.118 | -5.23% | 11.106 | 11.076 | +0.18% |
| Gate/up | 2048 | 32 | 23.276 | 22.157 | -4.84% | 21.926 | 21.941 | -0.09% |

## Reproduce

Use the checkpoint byte dumps from the [tile tuning lesson](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-tune-matmul/README.md). Use the profiler and benchmark commands in the [padded experiment](padded-lds-gfx1151.md#reproduce), adding `--layout auto` to each Python driver invocation.
