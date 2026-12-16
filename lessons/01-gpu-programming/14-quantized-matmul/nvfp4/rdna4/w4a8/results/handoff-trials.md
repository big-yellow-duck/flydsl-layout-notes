# R9700 · Timing the M=64 alternatives

[Experiment notes](../../../../../../../experiments/nvfp4-rdna4/README.md#64-row-wmma-and-activation-trials-in-vllm) · [Per-candidate CSV](gfx1201-vllm-handoff-trials.csv) · [Graph samples and build data](gfx1201-vllm-handoff-search.json.gz)

Every row compares full BF16 layer times against the [two-buffer checkout](reuse.md). Each individual measurement uses the median of paired time ratios. Aggregates are geometric means over the timed comparisons. A negative change indicates a latency reduction. Sweep means include the losing candidates.

| FlyDSL | Sweep | Builds | Rejected | Faster / timed | Mean time change | Best | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5.5 | a · LDS barrier placement | 72 | 0 | 11/72 | +2.83% | -1.20% | +13.14% |
| 0.5.5 | q · Activation stripes | 90 | 0 | 60/180 | +0.48% | -1.37% | +3.06% |
| 0.5.5 | p · Padded activation rows | 108 | 0 | 45/108 | +0.11% | -1.51% | +1.71% |
| 0.5.5 | b · Activation panels | 108 | 0 | 29/108 | +2.40% | -1.37% | +39.86% |
| 0.5.5 | c · Two K partitions per workgroup | 224 | 0 | 0/224 | +14.98% | +0.37% | +56.57% |
| 0.5.5 | w · Activation width | 108 | 0 | 118/324 | +1.49% | -2.06% | +43.92% |
| 0.5.5 | d · Read cache combinations | 255 | 0 | 70/255 | +2.97% | -2.93% | +27.36% |
| 0.5.5 | e · Weight cache hint by depth | 156 | 0 | 225/312 | -0.42% | -2.54% | +0.90% |
| 0.4.1 | e · Weight cache hint by depth | 156 | 0 | 220/312 | -0.41% | -2.32% | +0.76% |
| 0.5.5 | f · Weight cache hint near boundaries | 168 | 0 | 301/336 | -0.82% | -2.55% | +0.63% |
| 0.4.1 | f · Weight cache hint near boundaries | 168 | 0 | 287/336 | -0.82% | -2.69% | +0.71% |

## 0.5.5 · Weight cache hint by depth

| K | Faster / tested | Mean time change | Best | Worst |
| ---: | ---: | ---: | ---: | ---: |
| 6144 | 9/24 | +0.07% | -0.48% | +0.85% |
| 7168 | 12/24 | -0.01% | -0.47% | +0.67% |
| 8192 | 15/24 | -0.07% | -0.95% | +0.90% |
| 10240 | 16/24 | -0.12% | -0.77% | +0.56% |
| 12288 | 19/24 | -0.49% | -2.18% | +0.36% |
| 14336 | 20/24 | -0.98% | -2.23% | +0.27% |
| 16384 | 21/24 | -0.96% | -2.54% | +0.48% |
| 17408 | 20/24 | -0.82% | -2.48% | +0.30% |
| 18432 | 20/24 | -0.62% | -2.44% | +0.28% |
| 20480 | 21/24 | -0.48% | -1.50% | +0.31% |
| 24576 | 20/24 | -0.39% | -1.55% | +0.11% |
| 28672 | 18/24 | -0.23% | -1.51% | +0.48% |
| 32768 | 14/24 | -0.31% | -1.35% | +0.33% |

## 0.4.1 · Weight cache hint by depth

| K | Faster / tested | Mean time change | Best | Worst |
| ---: | ---: | ---: | ---: | ---: |
| 6144 | 9/24 | +0.07% | -0.58% | +0.61% |
| 7168 | 12/24 | +0.00% | -0.61% | +0.76% |
| 8192 | 10/24 | +0.07% | -0.71% | +0.67% |
| 10240 | 15/24 | -0.08% | -0.55% | +0.60% |
| 12288 | 18/24 | -0.48% | -2.05% | +0.40% |
| 14336 | 19/24 | -0.93% | -2.32% | +0.58% |
| 16384 | 21/24 | -1.00% | -2.16% | +0.33% |
| 17408 | 20/24 | -0.86% | -2.11% | +0.53% |
| 18432 | 21/24 | -0.66% | -2.11% | +0.48% |
| 20480 | 23/24 | -0.52% | -1.44% | +0.65% |
| 24576 | 19/24 | -0.48% | -1.36% | +0.51% |
| 28672 | 16/24 | -0.20% | -1.02% | +0.63% |
| 32768 | 17/24 | -0.30% | -1.82% | +0.33% |

## 0.5.5 · Weight cache hint near boundaries

| K | Faster / tested | Mean time change | Best | Worst |
| ---: | ---: | ---: | ---: | ---: |
| 11264 | 11/12 | -0.51% | -1.45% | +0.03% |
| 12288 | 21/24 | -0.80% | -1.96% | +0.27% |
| 13312 | 32/36 | -0.81% | -2.13% | +0.42% |
| 14336 | 40/40 | -1.17% | -2.38% | -0.09% |
| 15360 | 43/44 | -1.12% | -2.26% | +0.38% |
| 16384 | 44/48 | -1.06% | -2.55% | +0.51% |
| 17408 | 41/48 | -0.69% | -1.90% | +0.46% |
| 18432 | 40/48 | -0.60% | -1.82% | +0.63% |
| 20480 | 29/36 | -0.29% | -1.29% | +0.54% |

## 0.4.1 · Weight cache hint near boundaries

| K | Faster / tested | Mean time change | Best | Worst |
| ---: | ---: | ---: | ---: | ---: |
| 11264 | 6/12 | -0.18% | -1.57% | +0.49% |
| 12288 | 19/24 | -0.68% | -2.13% | +0.70% |
| 13312 | 30/36 | -0.91% | -2.19% | +0.32% |
| 14336 | 40/40 | -1.24% | -2.59% | -0.19% |
| 15360 | 42/44 | -1.17% | -2.39% | +0.08% |
| 16384 | 41/48 | -1.00% | -2.53% | +0.71% |
| 17408 | 41/48 | -0.79% | -2.09% | +0.48% |
| 18432 | 40/48 | -0.56% | -2.69% | +0.41% |
| 20480 | 28/36 | -0.26% | -1.22% | +0.55% |
