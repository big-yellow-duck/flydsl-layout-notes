# R9700 · Reusing KV-A activation storage

[Method and conclusions](reuse.md) · [All 89 sizes](gfx1201-vllm-reuse.csv) · [Samples and ISA metadata](gfx1201-vllm-reuse.json.gz)

Each graph comparison pairs the two-buffer path with the eight-wave selector using a separate initial buffer. Negative changes mean lower time. The workspace columns count the temporary FP8 activations and token scales. Peak allocation also includes the BF16 output and allocator rounding.

| FlyDSL | Storage | Faster / tested | Geomean time change | Worst change | Max workspace MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | Reused | 40/52 | -0.21% | +0.61% | 36.77 → 24.51 |
| 0.4.1 | Two chunks | 13/37 | +0.06% | +0.43% | 24.51 → 24.51 |
| 0.5.5 | Reused | 46/52 | -0.35% | +0.28% | 36.77 → 24.51 |
| 0.5.5 | Two chunks | 23/37 | +0.00% | +0.54% | 24.51 → 24.51 |

## Graph and eager times

| FlyDSL | M | Trials | Graph µs | Paired graph change | Eager change | Peak allocated MiB | Ideal | Fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 2048 | 4 | 183.22 → 183.30 | -0.05% | +0.31% | 16.26 → 16.26 | 29.0% | 64.4% |
| 0.4.1 | 4096 | 4 | 342.44 → 342.53 | -0.02% | -0.10% | 32.52 → 25.51 | 30.0% | 69.0% |
| 0.4.1 | 6144 | 4 | 477.81 → 476.67 | -0.22% | -0.15% | 36.52 → 32.26 | 32.0% | 74.3% |
| 0.4.1 | 8192 | 4 | 629.66 → 630.06 | -0.06% | +0.44% | 44.52 → 33.51 | 32.0% | 75.1% |
| 0.4.1 | 12288 | 4 | 915.88 → 914.32 | -0.16% | -0.03% | 48.52 → 38.01 | 32.9% | 77.5% |
| 0.4.1 | 16384 | 4 | 1203.41 → 1202.79 | -0.14% | -0.10% | 47.77 → 42.51 | 33.3% | 78.6% |
| 0.4.1 | 32768 | 1 | 2372.00 → 2375.94 | +0.01% | -0.11% | 68.27 → 60.51 | 33.5% | 77.6% |
| 0.5.5 | 2048 | 4 | 181.86 → 181.40 | -0.07% | +0.16% | 16.26 → 16.26 | 29.3% | 65.1% |
| 0.5.5 | 4096 | 4 | 336.87 → 336.30 | -0.13% | -0.28% | 32.52 → 25.51 | 30.6% | 70.2% |
| 0.5.5 | 6144 | 4 | 473.31 → 472.28 | -0.17% | -0.21% | 36.52 → 32.26 | 32.3% | 75.0% |
| 0.5.5 | 8192 | 4 | 624.06 → 622.14 | -0.30% | -1.30% | 44.52 → 33.51 | 32.4% | 76.0% |
| 0.5.5 | 12288 | 4 | 907.03 → 905.66 | -0.09% | -0.21% | 48.52 → 38.01 | 33.2% | 78.1% |
| 0.5.5 | 16384 | 4 | 1190.21 → 1186.71 | -0.23% | -0.07% | 47.77 → 42.51 | 33.7% | 79.5% |
| 0.5.5 | 32768 | 1 | 2337.73 → 2332.65 | -0.03% | +0.06% | 68.27 → 60.51 | 34.2% | 79.1% |

## Combined change against the four-wave selector

The 21 catalog sizes for this projection were rerun on GPU 0. Three sizes take the overlap path. These comparisons include both the eight-wave schedule and buffer reuse. All changes use median paired graph ratios.

| FlyDSL | M | Graph µs | Change vs four waves | Change vs draft | Ideal | Fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 2048 | 185.23 → 181.42 | -2.03% | -17.71% | 29.3% | 62.2% → 63.5% |
| 0.4.1 | 4096 | 344.05 → 338.65 | -1.65% | -16.11% | 30.3% | 67.0% → 68.1% |
| 0.4.1 | 8192 | 661.23 → 615.02 | -7.06% | -23.01% | 32.8% | 69.7% → 75.0% |
| 0.5.5 | 2048 | 183.49 → 180.08 | -1.83% | -15.95% | 29.5% | 62.8% → 64.0% |
| 0.5.5 | 4096 | 338.99 → 333.42 | -1.67% | -16.34% | 30.8% | 68.0% → 69.1% |
| 0.5.5 | 8192 | 652.40 → 609.12 | -6.63% | -22.82% | 33.1% | 70.7% → 75.7% |

## Additional workspace trials

Six new inputs for each size on GPU 1. These results are separate from the 89-size comparison.

| FlyDSL | M | Faster / trials | Median paired change |
| --- | ---: | ---: | ---: |
| 0.4.1 | 4096 | 6/6 | -0.18% |
| 0.4.1 | 4608 | 4/6 | -0.15% |
| 0.4.1 | 8192 | 6/6 | -0.48% |
| 0.4.1 | 8193 | 5/6 | -0.16% |
| 0.5.5 | 4096 | 6/6 | -0.24% |
| 0.5.5 | 4608 | 4/6 | -0.22% |
| 0.5.5 | 8192 | 6/6 | -0.21% |
| 0.5.5 | 8193 | 6/6 | -0.37% |
