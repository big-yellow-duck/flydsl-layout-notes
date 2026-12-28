# Stage 3 tuning results on Radeon 8060S

**Tuning snapshot, 28 December 2026.** The selected schedules cleared 85% of the calibrated roofline on all 540 common cases and 351 additional cases in the tuning data. These are in-sample measurements. The independent paired benchmark and end-to-end reruns are pending. The [draft PR](https://github.com/vllm-project/vllm/pull/78384) includes these schedules. Its initial model throughput numbers used the earlier table.

[Per-shape timings, schedules and seed results](stage3.csv) · [Candidate samples](candidates.json.gz) · [Earlier paired comparison](interim/README.md) · [Models and methodology](../README.md)

## Sensitivity to the ceiling

| Checkpoint | ≥85% calibrated | Calibrated mean | Calibrated min | Hardware mean |
| --- | ---: | ---: | ---: | ---: |
| qad | 60/60 | 99.02% | 92.05% | 82.13% |
| q38 | 80/80 | 100.16% | 91.17% | 83.06% |
| q35 | 80/80 | 97.24% | 89.62% | 80.72% |
| gran | 80/80 | 95.58% | 88.46% | 79.34% |
| g26 | 120/120 | 95.27% | 86.58% | 79.31% |
| g31 | 120/120 | 99.70% | 85.86% | 82.65% |
| Common grid | 540/540 | 97.71% | 85.86% | 81.12% |
| Extra sizes | 351/351 | 97.66% | 87.50% | 72.01% |

Each case uses the median of 27 timings across seeds 3517, 6037 and 7753. Means are geometric with equal weight per projection and row count. The common grid contains 27 projections × 20 row counts, with 480 unique M, N, K triples. The extra group covers M=33 and twelve intermediate prefill sizes. The selected schedule also passed 85% on each seed's median for every case.

The [calibration](calibration.json) fixes the reference at 245.00 GB/s and 42.85 BF16 TFLOP/s. Some kernels exceed the measured BF16 library rate. The hardware estimate uses 256 GB/s and 59.392 TFLOP/s. The [calibration repeat](calibration-stage3.json) did not change the denominator. The earlier paired comparison used a different run and selector, so it cannot establish a paired Stage 3 speedup.

## Numerical checks

The [standalone checks](checks.json) passed on all 24 weight shapes at 83 row counts, checking 48,773,243,136 one-hot output values exactly and replaying 782 dense graphs eight times each. The [vLLM draft commit](https://github.com/big-yellow-duck/vllm/commit/4e2aa078927778b2c3c484b2e788beac06ae8e62) passed 76 tests with 12 skips. Its additional direct GPU probes finished six of 24 weight shapes before the pause. See [which branch to test](../README.md#which-vllm-branch-to-test) for the native and mixed-model checkouts.
