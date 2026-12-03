# Profile and retune interleaved MXFP4 decode

Fenced interleaving won on all four held-out seeds for **down at M=32 and M=256** and **gate/up at M=256 and M=512**. The paired latency reductions ranged from 3.0% to 5.0%. Each of those four schedules also beat publication-time decode on its own geometry and on the lesson 04 settings on every held-out seed. Gate/up at M=32 was near parity. The largest penalty was 15.3% on down at M=128.

The three repeatable wins at M=256 and M=512 used `256×128×32`, `2×4` waves, one K split, and K unroll 1. Down M=32 used `32×64×64`, `1×4` waves, two K splits, and K unroll 2. Its midpoint schedule decodes half of each lane's next-stage words after the second WMMA step and half after the fourth. All selected settings and word boundaries are in the raw report.

Both schedules in each comparison used the same synthetic BF16 activations and the original Quark packed weights and E8M0 scales from checkpoint revision `93245f7c00f1a8964b66a97c6e02e2fd09080be4`. The down projection uses `(N,K) = (5120,17408)` and merged gate/up uses `(34816,5120)`. The Radeon 8060S (`gfx1151`) used FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. [Archived interleaving lesson](../interleave-dequant/README.md)

## Held-out GPU timing

The geometry search varies the M and N tile, K32 or K64 staging, and wave arrangement. The refinement tests split-K, cache modifiers, A staging, K unroll, M traversal, and fewer fences for K64. Publication and fenced interleaving select finalists independently after screening the same geometry pool. 677 of 677 screening trials compiled and passed the full reference and graph-replay checks. Two fresh seeds select the winners. Four additional seeds verify them in seven shuffled batches per seed, with four graph replays of two matmuls per batch. GPU events inside the graphs time both variants through BF16 output.

Each tile is `M×N×stage K`, and waves are `M×N` within a compute group. B uses LDS throughout. The archive records A staging, cache modifiers, traversal, unroll, and every decode boundary. The times are medians of seed medians. Paired Δ is the median of the four seed-wise median latency changes, with negative values favoring fenced interleaving. [All trial, verification, and profiler samples](interleaved-retune-gfx1151.json)

| Projection | M | Publication tile / waves / splits | Fenced tile / waves / splits | Publication ms | Fenced ms | Paired Δ | Fenced seeds | Fenced batches |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Down | 16 | 16×64×64 / 1×4 / 2 | 16×64×64 / 1×4 / 4 | 0.466 | 0.477 | +2.42% | 0/4 | 4/28 |
| Down | 32 | 32×64×64 / 1×4 / 2 | 32×64×64 / 1×4 / 2 | 0.503 | 0.491 | -3.02% | 4/4 | 21/28 |
| Down | 64 | 64×32×32 / 1×1 in 1×2 groups / 1 | 64×32×32 / 1×1 in 1×2 groups / 1 | 0.572 | 0.599 | +4.33% | 0/4 | 1/28 |
| Down | 128 | 128×128×32 / 1×4 / 1 | 128×64×32 / 2×2 / 1 | 0.858 | 0.982 | +15.30% | 0/4 | 0/28 |
| Down | 256 | 256×128×32 / 2×4 / 1 | 256×128×32 / 2×4 / 1 | 1.683 | 1.586 | -5.04% | 4/4 | 28/28 |
| Down | 512 | 256×128×32 / 2×4 / 1 | 256×128×32 / 2×4 / 1 | 3.152 | 3.214 | +2.25% | 0/4 | 2/28 |
| Gate/up | 16 | 16×32×64 / 1×1 / 2 | 16×64×64 / 1×4 / 2 | 0.915 | 0.932 | +1.69% | 0/4 | 2/28 |
| Gate/up | 32 | 32×64×64 / 1×2 / 2 | 32×64×64 / 1×4 / 4 | 0.976 | 0.980 | +0.33% | 1/4 | 10/28 |
| Gate/up | 64 | 64×64×64 / 1×2 / 4 | 64×64×64 / 1×2 / 4 | 1.161 | 1.273 | +9.34% | 0/4 | 0/28 |
| Gate/up | 128 | 128×128×64 / 1×4 / 1 | 128×128×64 / 1×4 / 1 | 1.892 | 2.032 | +7.80% | 0/4 | 0/28 |
| Gate/up | 256 | 256×128×32 / 2×4 / 1 | 256×128×32 / 2×4 / 1 | 3.382 | 3.217 | -4.81% | 4/4 | 27/28 |
| Gate/up | 512 | 256×128×32 / 2×4 / 1 | 256×128×32 / 2×4 / 1 | 6.387 | 6.139 | -4.42% | 4/4 | 27/28 |

### Same-geometry checks

Publication on fenced geometry runs the selected fenced launch settings with publication-time decode. Fenced on publication geometry uses the balanced decode schedule on the selected publication launch settings. The lesson 04 columns use its settings for both schedules.

| Projection | M | Lesson 04 publication ms | Lesson 04 fenced ms | Publication on fenced geometry ms | Fenced on publication geometry ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 16 | 0.466 | 0.472 | 0.528 | 0.472 |
| Down | 32 | 0.503 | 0.500 | 0.595 | 0.500 |
| Down | 64 | 0.572 | 0.596 | 0.602 | 0.596 |
| Down | 128 | 0.858 | 0.983 | 1.166 | 0.983 |
| Down | 256 | 1.669 | 1.646 | 1.648 | 1.642 |
| Down | 512 | 3.189 | 3.285 | 3.152 | 3.214 |
| Gate/up | 16 | 0.962 | 0.975 | 0.930 | 0.956 |
| Gate/up | 32 | 1.026 | 1.008 | 1.013 | 0.996 |
| Gate/up | 64 | 1.173 | 1.479 | 1.143 | 1.403 |
| Gate/up | 128 | 1.904 | 2.032 | 1.904 | 2.044 |
| Gate/up | 256 | 3.525 | 3.212 | 3.527 | 3.470 |
| Gate/up | 512 | 6.406 | 6.210 | 6.451 | 6.514 |

## ROCprofiler results

Each arrow goes from publication to fenced interleaving. The entries are medians of seven marked dispatches per case from `rocprofv3 1.4.1`. The LDS issue-wait counter sums wave quad-cycles, and its magnitude depends on how many waves run. The matched profiles hold the launch settings fixed. The tuned profiles use each mode's independently selected settings. The archive also includes the publication-time profile on the selected fenced geometry. [RDNA 3.5 profiler model](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-10.1.0/conceptual/rdna/rdna-performance-model.html)

### Matched lesson 04 geometry

| Projection | M | Dispatch ms | Allocated VGPRs | Scratch bytes | Mean waves/CU | LDS issue-wait M quad-cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 128 | 0.809 → 0.944 | 224 → 248 | 0 → 0 | 3.96 → 3.96 | 0.43 → 3.02 |
| Down | 512 | 3.133 → 3.265 | 192 → 216 | 0 → 0 | 15.88 → 9.28 | 528.64 → 104.49 |
| Gate/up | 128 | 1.787 → 1.993 | 256 → 256 | 68 → 108 | 5.32 → 5.38 | 20.06 → 12.51 |
| Gate/up | 512 | 6.679 → 6.062 | 192 → 216 | 0 → 0 | 15.08 → 11.30 | 1042.59 → 343.00 |

Both M=512 pairs issued the same LDS and TEX load instruction counts across their two schedules. Fencing increased allocated VGPRs from 192 to 216. Mean occupancy and aggregate LDS issue wait fell on both workloads. Gate/up improved in the timing runs. Down took longer. At M=128, gate/up's matched K64 allocation grew from 68 to 108 bytes of scratch per lane. The profiler captures resources, issue waiting, and elapsed dispatch time separately.

### Independently selected geometry

| Projection | M | Dispatch ms | Allocated VGPRs | Scratch bytes | Mean waves/CU | LDS issue-wait M quad-cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 16 | 0.395 → 0.414 | 144 → 120 | 0 → 0 | 15.54 → 19.85 | 200.29 → 205.19 |
| Down | 32 | 0.561 → 0.551 | 184 → 184 | 0 → 0 | 15.67 → 15.67 | 120.58 → 74.85 |
| Down | 64 | 0.495 → 0.544 | 216 → 256 | 0 → 0 | 3.80 → 3.90 | 0.09 → 0.03 |
| Down | 128 | 0.822 → 0.890 | 224 → 168 | 0 → 0 | 3.96 → 7.83 | 0.42 → 107.64 |
| Down | 256 | 1.643 → 1.566 | 200 → 224 | 0 → 0 | 7.93 → 7.96 | 24.18 → 18.96 |
| Down | 512 | 3.119 → 3.274 | 192 → 216 | 0 → 0 | 15.87 → 9.29 | 514.17 → 102.89 |
| Gate/up | 16 | 1.065 → 1.110 | 200 → 120 | 0 → 0 | 12.87 → 22.25 | 635.78 → 695.00 |
| Gate/up | 32 | 1.149 → 1.181 | 248 → 192 | 0 → 0 | 9.05 → 15.41 | 239.87 → 126.70 |
| Gate/up | 64 | 1.045 → 1.177 | 256 → 256 | 8 → 104 | 9.62 → 9.66 | 22.67 → 3.58 |
| Gate/up | 128 | 1.795 → 1.984 | 256 → 256 | 68 → 108 | 5.31 → 5.39 | 20.13 → 12.91 |
| Gate/up | 256 | 3.294 → 3.000 | 200 → 224 | 0 → 0 | 10.57 → 10.46 | 225.91 → 152.13 |
| Gate/up | 512 | 6.566 → 6.115 | 200 → 216 | 0 → 0 | 11.45 → 10.70 | 468.59 → 323.84 |

On the winning M=256 configurations, holding the geometry fixed shows similar occupancy and less LDS issue waiting. Down moves from 7.81 to 7.96 mean waves per CU and from 44.33 to 18.96 million LDS issue-wait quad-cycles. Gate/up moves from 10.73 to 10.46 waves per CU and from 293.74 to 152.13 million wait quad-cycles. On the winning down M=32 configuration, the midpoint fence lowers allocated VGPRs from 200 to 184 and raises mean occupancy from 9.94 to 15.67 waves per CU. The associated LDS issue wait goes from 119.27 to 74.85 million quad-cycles. In the steady-state ISA, each K64 stage changes from eight WMMA sites followed by 32 scale sites to four WMMA, 16 scale, four WMMA, and 16 scale sites.

## Reproduce

Use the checkpoint dumps from the tile-tuning lesson.

```bash
experiment=experiments/mxfp4-w4a16-optimization
pixi run --locked python "$experiment/tune_interleaved_dequant.py" \
  --weights /tmp/qwen38-quark-weights --work /tmp/mxfp4-tune-cache \
  --output /tmp/mxfp4-interleaved-tuned.json --workers 12 \
  --projection mlp_gate_up --projection mlp_down --m 512 128 256 64 32 16
```

Use the following command for the matched dispatch traces. For the tuned schedules, add `--tuned /tmp/mxfp4-interleaved-tuned.json --m 16 32 64 128 256 512` to the Python arguments. For hardware counters, replace `--kernel-trace` with the `--pmc` groups shown below.

```bash
pixi run --locked rocprofv3 --selected-regions --kernel-rename --marker-trace \
  --kernel-trace --output-format csv --output-directory /tmp/mxfp4-trace \
  -- python "$experiment/profile_interleaved_dequant.py" --weights /tmp/qwen38-quark-weights

# Counter groups for a separate pass.
# --pmc 'SQ_WAVES_sum SQ_INSTS_VALU_sum SQ_INSTS_LDS_sum SQ_INSTS_TEX_LOAD_sum'
# --pmc 'MeanOccupancyPerCU SQ_WAIT_INST_LDS_sum GL2C_EA_RDREQ_32B_sum GL2C_EA_RDREQ_64B_sum'
```
