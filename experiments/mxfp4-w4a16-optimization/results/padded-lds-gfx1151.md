# MXFP4 padded LDS on gfx1151

The padded layout recorded **zero LDS bank-conflict cycles in all 360 dispatches**. After screening the same family of launch settings with padding enabled, the selected fused kernels lowered paired latency by 5.10–41.89% across all 22 shapes. Each of the four verification seeds favored the selected padded setting at every shape.

Down M=128 illustrates the role of stage size. Padding the matched K32 configuration raised latency by 12.15%. The selected padded K64 configuration lowered it by 5.10% versus lesson 04. Both padded stages recorded zero bank-conflict cycles.

The Radeon 8060S (`gfx1151`) used FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. The test used BF16 activations and the original packed Quark weights and E8M0 scales from revision `93245f7c00f1a8964b66a97c6e02e2fd09080be4`. Down uses `(N,K) = (5120,17408)` and gate/up uses `(34816,5120)`. [Lesson 05 layout walkthrough](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/05-lds-bank-conflicts/README.md) · [Raw profiles and timings](padded-lds-gfx1151.json)

## Bank-conflict counters

Three ROCprofiler dispatches per shape and configuration recorded 360 samples at 120 padded settings. Every padded dispatch had a positive indexed LDS count and **zero bank-conflict cycles**. All 66 baseline dispatches had positive bank-conflict cycles. The baseline raw conflict, indexed-cycle, and instruction counters matched the earlier lesson 04 profile at every shape. The matched padded kernels retained the same dynamic LDS instruction count in 22 of 22 cases. [Lesson 04 counters](lesson04-lds-gfx1151.md)

B rows gain eight BF16 elements. K32 exchanges the row bits of the A and B staging lane indices to keep 128-bit stores on disjoint banks. K64 stages eight words from one row per group of eight lanes. The down M=512 ISA contains `ds_load_b128` and `ds_store_b128` in both layouts and stage sizes. On the `256×128` eight-wave tile, B padding adds 2 KiB of LDS per workgroup.

| Down at M=512 | Raw conflict cycles | Indexed LDS cycles | LDS instructions | LDS bytes | VGPRs | Scratch bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lesson 04 K32 | 38,993,920 | 103,055,360 | 16,015,360 | 28,672 | 192 | 0 |
| Padded K32 | 0 | 64,061,440 | 16,015,360 | 30,720 | 192 | 0 |
| Padded K64 | 0 | 64,061,440 | 16,015,360 | 55,296 | 256 | 0 |

## Fused graph latency

Through M=512, the baseline uses the lesson 04 dispatcher settings. Above M=512, it uses the fastest fused configuration from the archived lesson 04 sweep. The matched comparison adds padding and the lane permutation to the same configuration. A three-batch screen picks a second padded configuration from the previously tested settings. Four additional seeds each verify five shuffled batches. Each graph captures two fused calls and replays twice per batch. Every graph checks the entire output against the FP32 reference and checks replay with sign-flipped and restored weights.

Times are medians of seed medians in milliseconds per call. Deltas are medians of the seed-wise median latency ratios from paired batches. Negative values favor the padded layout. The selected wins column counts verification seeds with lower paired latency.

| Projection | M | Lesson 04 ms | Padded matched ms | Matched Δ | Padded selected ms | Selected Δ | Selected wins | Selected tile / waves / splits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Down | 1 | 0.581 | 0.430 | -25.67% | 0.430 | -25.67% | 4/4 | 16×64×64 / 1×4 / 2 |
| Down | 16 | 0.637 | 0.432 | -32.08% | 0.432 | -32.08% | 4/4 | 16×64×64 / 1×4 / 2 |
| Down | 32 | 0.670 | 0.451 | -33.80% | 0.451 | -33.80% | 4/4 | 32×64×64 / 1×4 / 2 |
| Down | 64 | 0.609 | 0.584 | -4.19% | 0.506 | -16.48% | 4/4 | 64×64×64 / 1×2 / 2 |
| Down | 128 | 0.858 | 0.956 | +12.15% | 0.818 | -5.10% | 4/4 | 128×128×64 / 1×4 / 1 |
| Down | 256 | 1.790 | 1.485 | -17.59% | 1.356 | -21.89% | 4/4 | 256×128×64 / 2×4 / 1 |
| Down | 512 | 3.239 | 2.922 | -9.63% | 2.802 | -13.60% | 4/4 | 256×128×64 / 2×4 / 1 |
| Down | 513 | 4.569 | 4.527 | -0.50% | 3.699 | -18.20% | 4/4 | 128×128×64 / 1×4 / 1 |
| Down | 768 | 4.950 | 3.917 | -21.40% | 3.917 | -21.40% | 4/4 | 256×128×64 / 2×4 / 1 |
| Down | 1024 | 6.355 | 5.544 | -10.46% | 5.265 | -16.33% | 4/4 | 256×128×64 / 2×4 / 1 |
| Down | 2048 | 12.813 | 11.561 | -10.22% | 10.732 | -16.91% | 4/4 | 256×128×64 / 2×4 / 1 |
| Gate/up | 1 | 1.329 | 0.843 | -36.47% | 0.843 | -36.47% | 4/4 | 16×128×64 / 1×4 / 2 |
| Gate/up | 16 | 1.401 | 0.850 | -39.55% | 0.850 | -39.55% | 4/4 | 16×128×64 / 1×4 / 2 |
| Gate/up | 32 | 1.522 | 0.828 | -41.89% | 0.828 | -41.89% | 4/4 | 32×64×64 / 1×4 / 2 |
| Gate/up | 64 | 1.127 | 0.985 | -12.30% | 0.985 | -12.30% | 4/4 | 64×64×64 / 1×2 / 2 |
| Gate/up | 128 | 1.918 | 1.557 | -17.67% | 1.557 | -17.67% | 4/4 | 128×128×64 / 1×4 / 1 |
| Gate/up | 256 | 3.478 | 3.041 | -13.17% | 2.741 | -21.44% | 4/4 | 256×128×64 / 2×4 / 1 |
| Gate/up | 512 | 6.471 | 5.827 | -10.24% | 5.440 | -16.43% | 4/4 | 256×128×64 / 2×4 / 1 |
| Gate/up | 513 | 8.474 | 6.974 | -17.80% | 6.974 | -17.80% | 4/4 | 128×128×64 / 1×4 / 1 |
| Gate/up | 768 | 9.694 | 8.749 | -9.68% | 8.269 | -15.55% | 4/4 | 256×128×64 / 2×4 / 1 |
| Gate/up | 1024 | 12.819 | 11.641 | -8.90% | 10.987 | -14.35% | 4/4 | 256×128×64 / 2×4 / 1 |
| Gate/up | 2048 | 25.427 | 23.163 | -8.84% | 21.846 | -14.00% | 4/4 | 256×128×64 / 2×4 / 1 |

## Reproduce

Use the checkpoint byte dumps from the [tile tuning lesson](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-tune-matmul/README.md).

```bash
experiment=experiments/mxfp4-w4a16-optimization
weights=/tmp/qwen38-quark-weights
pixi run --locked rocprofv3 --selected-regions --kernel-rename --marker-trace \
  --output-format csv --output-directory /tmp/mxfp4-padded-profile \
  --pmc 'SQC_LDS_BANK_CONFLICT_sum SQC_LDS_IDX_ACTIVE_sum SQ_INSTS_LDS_sum LDSBankConflict' \
  -- python "$experiment/benchmark_padded_lds.py" --mode profile \
  --weights "$weights" --output /tmp/mxfp4-padded-profile.json
pixi run --locked python "$experiment/benchmark_padded_lds.py" --mode time \
  --weights "$weights" --output /tmp/mxfp4-padded-timings.json
```
