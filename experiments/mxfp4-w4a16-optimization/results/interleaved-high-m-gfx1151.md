# MXFP4 decode interleaving from M=512 to M=4096

Fenced interleaving beat publication-time decode in seven of eight tuned cases, with all four verification seeds agreeing on the winner at every shape. Down changed from a 3.16% penalty at M=512 to reductions of 0.98%, 3.29%, and 3.07% at M=1024, 2048, and 4096. Gate/up gained 2.79–4.78%, with the largest gain at M=512.

The best launch settings for both schedules kept the `256×128×32` tile and `2×4` waves at every tested M. The two-launch path was faster than both fused schedules on all four seeds at M=1024, 2048, and 4096 on both projections. Its paired latency advantage over tuned fencing ranged from 5.4% to 14.9%.

The run used a Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. Each comparison started with the original Quark checkpoint packed weights and E8M0 scales at revision `93245f7c00f1a8964b66a97c6e02e2fd09080be4` and shared synthetic BF16 activations. Down uses `(N,K) = (5120,17408)` and merged gate/up uses `(34816,5120)`. [Earlier M16–512 sweep](interleaved-retune-gfx1151.md)

## Fixed tile as M grows

Both modes run the lesson 04 `256×128×32` tile with `2×4` waves, one K split, both operands through LDS, K unroll 1, and B cache modifier 2. Fencing splits the two lane-local words with boundaries `(0,1,2)`. Negative paired changes favor fencing. TFLOP/s uses `2 × M × N × K` divided by GPU latency.

| Projection | M | Publish ms | Fence ms | Paired Δ | Fenced seeds | Publish TFLOP/s | Fence TFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 512 | 3.195 | 3.276 | +2.56% | 1/4 | 28.57 | 27.86 |
| Down | 1024 | 6.621 | 6.610 | -1.16% | 4/4 | 27.57 | 27.61 |
| Down | 2048 | 13.288 | 12.729 | -3.21% | 4/4 | 27.47 | 28.68 |
| Down | 4096 | 25.921 | 24.371 | -5.99% | 4/4 | 28.17 | 29.96 |
| Gate/up | 512 | 6.645 | 6.238 | -5.97% | 4/4 | 27.47 | 29.26 |
| Gate/up | 1024 | 13.085 | 12.456 | -5.18% | 4/4 | 27.90 | 29.31 |
| Gate/up | 2048 | 25.677 | 24.308 | -4.91% | 4/4 | 28.44 | 30.04 |
| Gate/up | 4096 | 50.458 | 48.134 | -4.76% | 4/4 | 28.94 | 30.34 |

### Toggle the fence on the same decode placement

A separate timing run holds the tile and the `(0,1,2)` word boundaries fixed and toggles only the compiler fence. It uses the same four activation seeds and five shuffled batches per seed. Publication-time decode runs alongside both interleaved variants as a control. The fence alone raised down M=512 latency by 4.60% and lowered down M=4096 latency by 5.66%.

| Projection | M | Publication ms | Unfenced ms | Fenced ms | Paired Δ vs unfenced | Fenced seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 512 | 3.108 | 3.088 | 3.207 | +4.60% | 0/4 |
| Down | 1024 | 6.352 | 6.521 | 6.257 | -3.68% | 4/4 |
| Down | 2048 | 13.001 | 13.067 | 12.610 | -4.44% | 4/4 |
| Down | 4096 | 25.554 | 25.490 | 24.111 | -5.66% | 4/4 |
| Gate/up | 512 | 6.414 | 6.411 | 6.009 | -5.87% | 4/4 |
| Gate/up | 1024 | 12.878 | 12.803 | 12.228 | -5.12% | 4/4 |
| Gate/up | 2048 | 25.426 | 25.440 | 24.260 | -4.75% | 4/4 |
| Gate/up | 4096 | 50.932 | 50.963 | 48.539 | -4.60% | 4/4 |

## Independently selected configurations

The search keeps the previous M=512 winners and screens `128–512`-row tiles with N64 or N128, K32 or K64, and multiple eight-wave layouts. K64 candidates include both the balanced and midpoint placements. A second pass varies M traversal, K unroll, and the B cache modifier around the leader of each schedule. 196 of 196 screening trials passed full reference and sign-flipped graph-replay checks. Two fresh seeds select the finalists, and four other seeds each supply five shuffled timing batches. Each timed graph captures two calls and replays twice per batch. Every call starts from the packed weights and runs through BF16 output. The two-launch path decodes to a preallocated dense BF16 matrix and calls `torch.mm` on every replay.

The times are medians of seed medians. Paired Δ is the median of the seed-wise median percentage changes calculated within each batch. The final column reruns publication-time decode on the selected fenced launch settings. [Raw trials, controls, and profiler samples](interleaved-high-m-gfx1151.json)

| Projection | M | Tuned publish ms | Tuned fence ms | Paired Δ | Fenced seeds | Fenced batches | Two launches ms | Publish on fenced config ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 512 | 3.123 | 3.225 | +3.16% | 0/4 | 3/20 | 3.512 | 3.123 |
| Down | 1024 | 6.621 | 6.538 | -0.98% | 4/4 | 16/20 | 5.771 | 6.602 |
| Down | 2048 | 13.146 | 12.661 | -3.29% | 4/4 | 18/20 | 10.846 | 13.096 |
| Down | 4096 | 25.222 | 24.413 | -3.07% | 4/4 | 19/20 | 21.238 | 25.828 |
| Gate/up | 512 | 6.476 | 6.187 | -4.78% | 4/4 | 19/20 | 6.813 | 6.622 |
| Gate/up | 1024 | 12.848 | 12.271 | -3.74% | 4/4 | 20/20 | 11.580 | 13.158 |
| Gate/up | 2048 | 25.262 | 24.308 | -3.16% | 4/4 | 19/20 | 21.818 | 25.677 |
| Gate/up | 4096 | 49.430 | 48.134 | -2.79% | 4/4 | 19/20 | 41.869 | 50.458 |

### Selected tiles

Tile dimensions are M×N×stage K. The wave dimensions are M×N. Every selected configuration uses one K split and both operands through LDS.

| Projection | M | Publish tile / waves / unroll / traversal / B cache | Fence tile / waves / unroll / traversal / B cache | Fenced decode boundaries |
| --- | ---: | --- | --- | --- |
| Down | 512 | 256×128×32 / 2×4 / 1 / 4 / 0 | 256×128×32 / 2×4 / 1 / 4 / 0 | `(0, 1, 2)` |
| Down | 1024 | 256×128×32 / 2×4 / 1 / 1 / 2 | 256×128×32 / 2×4 / 1 / 1 / 0 | `(0, 1, 2)` |
| Down | 2048 | 256×128×32 / 2×4 / 2 / 1 / 2 | 256×128×32 / 2×4 / 1 / 4 / 0 | `(0, 1, 2)` |
| Down | 4096 | 256×128×32 / 2×4 / 2 / 1 / 0 | 256×128×32 / 2×4 / 1 / 1 / 0 | `(0, 1, 2)` |
| Gate/up | 512 | 256×128×32 / 2×4 / 2 / 1 / 0 | 256×128×32 / 2×4 / 1 / 4 / 0 | `(0, 1, 2)` |
| Gate/up | 1024 | 256×128×32 / 2×4 / 2 / 1 / 2 | 256×128×32 / 2×4 / 1 / 4 / 0 | `(0, 1, 2)` |
| Gate/up | 2048 | 256×128×32 / 2×4 / 2 / 1 / 2 | 256×128×32 / 2×4 / 1 / 1 / 2 | `(0, 1, 2)` |
| Gate/up | 4096 | 256×128×32 / 2×4 / 2 / 1 / 0 | 256×128×32 / 2×4 / 1 / 1 / 2 | `(0, 1, 2)` |

## Endpoint profiles

Each arrow goes from publication-time decode to fenced interleaving. Seven `rocprofv3` dispatches supply the medians. The profiler samples resources and issue waiting separately from the GPU graph benchmarks. The LDS issue-wait counter sums quad-cycles across active waves.

### Fixed tile

| Projection | M | ROCprofiler ms | Allocated VGPRs | Scratch bytes | Mean waves/CU | LDS issue-wait (million quad-cycles) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 512 | 3.084 → 3.281 | 192 → 216 | 0 → 0 | 15.88 → 9.27 | 523.31 → 103.02 |
| Down | 4096 | 26.436 → 24.883 | 192 → 216 | 0 → 0 | 14.78 → 11.50 | 4277.22 → 1204.49 |
| Gate/up | 512 | 6.754 → 6.182 | 192 → 216 | 0 → 0 | 14.89 → 11.25 | 1029.15 → 344.81 |
| Gate/up | 4096 | 49.094 → 46.653 | 192 → 216 | 0 → 0 | 15.59 → 11.89 | 8740.06 → 2868.69 |

### Independently selected configurations

| Projection | M | ROCprofiler ms | Allocated VGPRs | Scratch bytes | Mean waves/CU | LDS issue-wait (million quad-cycles) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 512 | 3.012 → 3.118 | 192 → 216 | 0 → 0 | 15.92 → 9.43 | 552.53 → 106.76 |
| Down | 4096 | 24.771 → 23.964 | 200 → 216 | 0 → 0 | 11.47 → 11.50 | 1674.90 → 1222.44 |
| Gate/up | 512 | 6.721 → 6.242 | 200 → 216 | 0 → 0 | 11.48 → 11.20 | 461.09 → 330.22 |
| Gate/up | 4096 | 49.627 → 47.872 | 200 → 216 | 0 → 0 | 11.91 → 11.90 | 3616.00 → 2924.81 |

On the fixed tile, M=4096 has eight times as many M tiles as M=512. Wave count, LDS instructions, and tracked load instructions all scaled by exactly 8× on both projections. Each additional M tile stages and decodes its own B slice. The fixed-tile comparison changes grid size while preserving the instruction mix per tile.

The fixed fenced down kernel's mean occupancy rose from 9.27 to 11.50 waves per CU, and its gap to publication narrowed from 6.61 to 3.28 waves per CU. At M=4096, fencing reduced the count of LDS issue-wait quad-cycles by 72% for down and 67% for gate/up at the fixed launch settings. At the independently tuned M=4096 settings, mean occupancy was nearly identical within each pair, and fenced LDS issue-wait fell by 27% for down and 19% for gate/up.

The captured counters characterize residency and LDS issue waiting. AMD describes the profiler's WMMA coverage on gfx115x as limited, so matrix-core utilization and a transition to compute saturation remain open. [AMD RDNA 3.5 profiler performance model](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-10.1.0/conceptual/rdna/rdna-performance-model.html)

## Reproduce

Use the checkpoint byte dumps from the [tile tuning lesson](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-tune-matmul/README.md).

```bash
experiment=experiments/mxfp4-w4a16-optimization
pixi run --locked python "$experiment/benchmark_high_m_interleaved.py" \
  --weights /tmp/qwen38-quark-weights --work /tmp/mxfp4-high-m-cache \
  --output /tmp/mxfp4-high-m.json --workers 12 \
  --projection mlp_gate_up --projection mlp_down --m 512 4096 1024 2048
```

The [profiler worker](../profile_interleaved_dequant.py) takes the same output with `--tuned /tmp/mxfp4-high-m.json --m 512 4096`. For the fixed pairs, use the `fixed_publish` and `fixed_fenced` entries as the two selected configurations. The profiler counter groups match the [M16–512 investigation](interleaved-retune-gfx1151.md#reproduce).

For the fence-only comparison, call `benchmark()` from the [schedule benchmark](../benchmark_interleaved_dequant.py) with the fixed config for each shape, `stage_k=(32,)`, `schedule=("publish", "interleave", "fenced_interleave")`, activation seeds 8131–8134, five batches, and two replays per batch. The three columns come from the same shuffled batches.
