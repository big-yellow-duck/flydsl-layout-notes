# Dense MXFP4 on gfx1151 · Lesson 07 and the three branches

For repeated inference with a loaded layer, start with the prepared table.
For a single call from checkpoint tensors, use the second table. Both give
median microseconds per graph replay on an AMD Radeon 8060S with N = K = 5120.
The speedup divides the faster lesson 07 median by the branch median.

## Prepared words and scales through BF16 output

| M | 07 one slot | 07 two slots | 08 | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 · [Dot2](../small/08-packed-dots/README.md) | 48.75 | 62.84 | 29.60 | 1.65× |
| 80 · [General](../medium/08-shared-scales/README.md) | 131.68 | 164.39 | 115.40 | 1.14× |
| 256 · [Pipeline](../large/08-prefetched-words/README.md) | 362.94 | 383.46 | 331.89 | 1.09× |

## Checkpoint bytes through repacking and BF16 output

| M | 07 one slot | 07 two slots | 08 | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1617.64 | 1634.81 | 1578.41 | 1.025× |
| 80 | 1675.09 | 1706.71 | 1655.08 | 1.012× |
| 256 | 1879.76 | 1946.03 | 1870.19 | 1.005× |

At M=1 the prepared Dot2 kernel finishes in about 30 µs. Rebuilding the
word-major layout on every call brings the total to about 1.58 ms. Keep
the prepared weight for subsequent calls. The small differences in the
checkpoint table apply to this device and run.

## How the comparison works

- PyTorch 2.13.0+rocm10.1.0 and FlyDSL 0.4.1 in the course environment.
  The examples specialize [AITER's three kernels](https://github.com/ROCm/aiter/tree/fa5432ae07ffd5029c1231da826e2327b00ca155/aiter/ops/flydsl/kernels/gemm/mxfp4_w4a16/kernel)
  for three fixed shapes. These numbers measure the lesson implementations.
- In each branch, all three schedules use the same seeded BF16 activations,
  random packed E2M1 bytes and E8M0 bytes 124 through 129. Check each replayed
  output against an FP32 matmul of independently decoded weights rounded to
  BF16 at output. Relative tolerance is 0.016 and absolute tolerance is 0.03125.
- Lesson 07 uses a 16 × 32 WMMA tile with four K partitions at M=1, an
  80 × 32 tile at M=80 and a 256 × 128 tile at M=256. The large two-slot
  case uses K32 because two padded K64 stages exceed 64 KiB. The one-slot
  large case uses K64. All other cases use K32. This compares complete
  schedules, so the differences cannot be attributed to a single instruction.
- Warm up and capture each graph on the same stream. Time 40 replays per
  sample with GPU events. Rotate and reverse the order across 12 rounds.
  Both boundaries include reduction and output stores. The checkpoint graph
  also runs the full repack. Compilation, capture and reference checks are
  outside both timers. Each branch beat both matched baselines in 12 of 12
  rounds at each boundary. These three sample points do not establish
  crossover thresholds.

[Raw samples](gfx1151-dense-branches.json) · [Benchmark source](../../../../../../../experiments/mxfp4-w4a16-optimization/benchmark_dense_branches.py) · [Selector decisions](../README.md)

From the repository root with the course environment installed, run

```bash
export PATH="$PWD/.pixi/envs/default/bin:$PATH"
export ROCM_PATH="$(rocm-sdk path --root)"
export PATH="$ROCM_PATH/lib/llvm/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export FLYDSL_GPU_ARCH=gfx1151
python experiments/mxfp4-w4a16-optimization/benchmark_dense_branches.py
```
