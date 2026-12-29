# RDNA 4 · Full-layer timings

Each row includes routing preparation, both FP8 conversions, both projections, activation, weighting and reduction. Times use HIP graph medians in microseconds. Savings use the paired median against the fastest screened lesson 04 configuration. The 85% column gives the maximum latency for the primary target.

The primary roof uses streaming bandwidth and dense FP8 or dot4 throughput. The K16 column replaces only the WMMA compute rate with the measured register loop including weight expansion and block scaling. [Calibration and protocol](README.md) · [All fields and layouts](grid.csv) · [Named presets](presets.json)

The Kernels column counts GPU kernel nodes in a [captured HIP graph](results/graph_nodes.jsonl) for one layer call. The preset lists the submission order. A separate memory clear, if present, appears under `memsets` in the CSV.

The **Keep** column compares the selector with the earlier specialist on the same inputs. A lesson number keeps the specialist for that case. An equals sign marks reuse. The table shows the measured selector latency even when the specialist won. See [the paired results](results/qualified.jsonl) for all rounds.

## Coverage by token count

The first three counts split the cases by median latency. The last column counts cases where even the 90th percentile latency meets the 85% budget. [The CSV](grid.csv) gives the number of rounds meeting each threshold and the remaining time to save at both cutoffs.

| Tokens | Below 85% | 85–95% | Above 95% | ≥85% at p90 |
| --- | ---: | ---: | ---: | ---: |
| 1–16 | 0 | 2 | 23 | 25/25 |
| 32–128 | 0 | 0 | 15 | 15/15 |
| 256–512 | 0 | 1 | 9 | 10/10 |
| 1,024–2,048 | 8 | 1 | 1 | 2/10 |
| 4,096–8,192 | 10 | 0 | 0 | 0/10 |
| All 70 | 18 | 4 | 48 | 52/70 |

## Qwen4

H = 2048, I = 512, E = 256, top-8. 11 of 14 cases reached at least 85%.

| M | Active | Gate / down | Kernels | Tuned 04 µs | Selector µs | Keep | Saved | 85% µs | Roof | K16 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | quant_dot / quant_sum | 2 | 61.48 | 25.40 | 05 | 58.7% | 26.37 | 88.24% | 88.24% |
| 2 | 15 | quant_dot / quant_sum | 2 | 109.60 | 43.24 | 05 | 60.5% | 49.45 | 97.21% | 97.21% |
| 4 | 32 | quant_dot / quant_sum | 2 | 233.62 | 85.21 | PR | 63.5% | 105.49 | 105.23% | 105.23% |
| 8 | 59 | quant_dot / quant_sum | 2 | 378.02 | 154.67 | PR | 59.1% | 194.50 | 106.89% | 106.89% |
| 16 | 105 | panel / panel | 5 | 626.12 | 282.45 | PR | 54.9% | 346.17 | 104.18% | 104.18% |
| 32 | 154 | panel / panel | 5 | 863.85 | 403.73 | PR | 53.3% | 507.85 | 106.92% | 106.92% |
| 64 | 222 | panel / panel | 5 | 1,147.42 | 572.55 | PR | 50.0% | 732.36 | 108.73% | 108.73% |
| 128 | 254 | panel / panel | 5 | 1,285.30 | 657.46 | PR | 48.9% | 838.77 | 108.44% | 108.44% |
| 256 | 256 | panel / panel | 5 | 1,310.38 | 668.69 | PR | 48.9% | 847.33 | 107.71% | 107.71% |
| 512 | 256 | panel / panel | 5 | 1,251.45 | 714.19 | PR | 42.9% | 851.26 | 101.31% | 101.31% |
| 1024 | 256 | panel / panel | 5 | 1,223.15 | 805.98 | = | 34.5% | 859.13 | 90.61% | 90.61% |
| 2048 | 256 | panel / panel | 3 | 1,907.49 | 1,177.01 | PR | 37.9% | 874.87 | 63.18% | 63.18% |
| 4096 | 256 | panel / panel | 3 | 3,273.48 | 1,962.06 | PR | 40.0% | 1,077.48 | 46.68% | 66.90% |
| 8192 | 256 | panel / panel | 3 | 6,158.89 | 3,798.80 | PR | 38.4% | 2,154.96 | 48.22% | 69.11% |

## Qwen3

H = 2048, I = 768, E = 128, top-8. 10 of 14 cases reached at least 85%.

| M | Active | Gate / down | Kernels | Tuned 04 µs | Selector µs | Keep | Saved | 85% µs | Roof | K16 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | quant_dot / quant_sum | 2 | 79.68 | 35.56 | 05 | 55.4% | 39.55 | 94.54% | 94.54% |
| 2 | 15 | quant_dot / quant_sum | 2 | 182.11 | 62.85 | 05 | 65.5% | 74.16 | 100.30% | 100.30% |
| 4 | 29 | quant_dot / quant_sum | 2 | 307.92 | 123.11 | 05 | 60.0% | 143.37 | 98.99% | 98.99% |
| 8 | 50 | panel / panel | 5 | 457.29 | 210.51 | PR | 54.0% | 247.21 | 99.82% | 99.82% |
| 16 | 79 | panel / panel | 5 | 663.39 | 316.71 | PR | 52.3% | 390.64 | 104.84% | 104.84% |
| 32 | 110 | panel / panel | 5 | 893.15 | 430.61 | PR | 51.8% | 544.08 | 107.40% | 107.40% |
| 64 | 126 | panel / panel | 5 | 992.65 | 491.46 | PR | 50.5% | 623.64 | 107.86% | 107.86% |
| 128 | 128 | panel / panel | 5 | 1,045.48 | 501.10 | PR | 52.1% | 634.51 | 107.63% | 107.63% |
| 256 | 128 | panel / panel | 5 | 967.70 | 508.15 | PR | 47.5% | 636.48 | 106.47% | 106.47% |
| 512 | 128 | panel / panel | 5 | 929.13 | 547.37 | PR | 41.1% | 640.41 | 99.45% | 99.45% |
| 1024 | 128 | panel / panel | 3 | 1,298.25 | 826.45 | PR | 35.5% | 648.29 | 66.68% | 66.68% |
| 2048 | 128 | panel / panel | 3 | 2,347.57 | 1,425.60 | PR | 39.3% | 808.11 | 48.18% | 69.05% |
| 4096 | 128 | panel / panel | 3 | 4,322.71 | 2,634.16 | PR | 39.1% | 1,616.22 | 52.15% | 74.74% |
| 8192 | 128 | panel / panel | 3 | 8,198.88 | 5,054.79 | PR | 38.4% | 3,232.45 | 54.36% | 77.90% |

## Qwen3.8

H = 2560, I = 640, E = 512, top-10. 11 of 14 cases reached at least 85%.

| M | Active | Gate / down | Kernels | Tuned 04 µs | Selector µs | Keep | Saved | 85% µs | Roof | K16 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | quant_dot / quant_sum | 2 | 78.29 | 44.47 | PR | 43.2% | 51.50 | 98.44% | 98.44% |
| 2 | 20 | quant_dot / quant_sum | 2 | 156.48 | 83.36 | PR | 46.7% | 102.99 | 105.01% | 105.01% |
| 4 | 40 | quant_dot / quant_sum | 2 | 319.94 | 162.31 | PR | 49.3% | 205.98 | 107.87% | 107.87% |
| 8 | 76 | quant_dot / quant_sum | 2 | 555.23 | 321.95 | PR | 42.0% | 391.38 | 103.33% | 103.33% |
| 16 | 137 | striped / panel | 5 | 980.45 | 591.85 | PR | 39.7% | 705.54 | 101.33% | 101.33% |
| 32 | 247 | striped / panel | 5 | 1,732.76 | 1,063.10 | PR | 38.7% | 1,272.09 | 101.71% | 101.71% |
| 64 | 367 | striped / panel | 5 | 2,565.79 | 1,572.67 | PR | 38.7% | 1,890.42 | 102.17% | 102.17% |
| 128 | 458 | striped / panel | 7 | 3,201.51 | 1,973.86 | PR | 38.3% | 2,360.09 | 101.63% | 101.63% |
| 256 | 508 | panel / panel | 7 | 3,548.74 | 2,210.08 | PR | 37.8% | 2,619.93 | 100.76% | 100.76% |
| 512 | 512 | panel / panel | 5 | 3,670.85 | 2,281.11 | PR | 37.9% | 2,645.44 | 98.58% | 98.58% |
| 1024 | 512 | panel / panel | 7 | 3,356.60 | 2,347.57 | PR | 30.2% | 2,655.28 | 96.14% | 96.14% |
| 2048 | 512 | panel / panel | 11 | 3,971.51 | 2,680.75 | PR | 32.4% | 2,674.95 | 84.82% | 84.82% |
| 4096 | 512 | panel / panel | 12 | 6,365.60 | 4,063.46 | PR | 36.3% | 2,714.30 | 56.78% | 63.09% |
| 8192 | 512 | panel / panel | 3 | 11,568.71 | 7,391.57 | PR | 36.1% | 4,208.92 | 48.40% | 69.37% |

## Inkling

H = 2304, I = 1152, E = 128, top-8. 10 of 14 cases reached at least 85%.

| M | Active | Gate / down | Kernels | Tuned 04 µs | Selector µs | Keep | Saved | 85% µs | Roof | K16 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | quant_dot / quant_sum | 2 | 92.72 | 56.53 | PR | 39.0% | 66.73 | 100.34% | 100.34% |
| 2 | 16 | quant_dot / quant_sum | 2 | 201.71 | 106.75 | PR | 47.1% | 133.46 | 106.27% | 106.27% |
| 4 | 32 | quant_dot / quant_sum | 2 | 376.26 | 207.81 | PR | 44.8% | 266.92 | 109.18% | 109.18% |
| 8 | 55 | panel / panel | 5 | 626.54 | 376.94 | PR | 39.9% | 458.79 | 103.46% | 103.46% |
| 16 | 88 | panel / panel | 5 | 993.51 | 578.65 | PR | 41.8% | 734.13 | 107.84% | 107.84% |
| 32 | 113 | panel / panel | 5 | 1,255.73 | 741.20 | PR | 41.0% | 942.88 | 108.13% | 108.13% |
| 64 | 126 | panel / panel | 5 | 1,390.16 | 843.58 | PR | 39.4% | 1,051.85 | 105.98% | 105.98% |
| 128 | 128 | panel / panel | 5 | 1,401.79 | 878.97 | PR | 37.3% | 1,069.63 | 103.44% | 103.44% |
| 256 | 128 | panel / panel | 5 | 1,340.24 | 912.87 | PR | 31.9% | 1,071.84 | 99.80% | 99.80% |
| 512 | 128 | panel / panel | 5 | 1,378.91 | 988.98 | PR | 27.8% | 1,076.26 | 92.50% | 92.50% |
| 1024 | 128 | panel / panel | 3 | 2,233.02 | 1,328.68 | PR | 40.0% | 1,085.11 | 69.42% | 69.42% |
| 2048 | 128 | panel / panel | 3 | 3,828.67 | 2,364.16 | PR | 38.4% | 1,363.69 | 49.03% | 70.27% |
| 4096 | 128 | panel / panel | 3 | 7,218.17 | 4,341.35 | PR | 39.9% | 2,727.38 | 53.40% | 76.53% |
| 8192 | 128 | panel / panel | 3 | 13,973.09 | 8,334.75 | PR | 40.4% | 5,454.75 | 55.63% | 79.73% |

## Gemma4

H = 2816, I = 704, E = 128, top-8. 10 of 14 cases reached at least 85%.

| M | Active | Gate / down | Kernels | Tuned 04 µs | Selector µs | Keep | Saved | 85% µs | Roof | K16 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | quant_dot / quant_sum | 2 | 76.89 | 43.54 | 05 | 43.4% | 49.85 | 97.31% | 97.31% |
| 2 | 16 | quant_dot / quant_sum | 2 | 197.91 | 82.53 | 05 | 58.3% | 99.70 | 102.68% | 102.68% |
| 4 | 31 | quant_dot / quant_sum | 2 | 492.59 | 153.92 | PR | 68.7% | 193.17 | 106.68% | 106.68% |
| 8 | 53 | panel / panel | 5 | 837.42 | 273.99 | PR | 67.3% | 330.29 | 102.46% | 102.46% |
| 16 | 78 | panel / panel | 5 | 1,225.57 | 399.51 | PR | 67.4% | 486.17 | 103.44% | 103.44% |
| 32 | 111 | panel / panel | 5 | 1,731.97 | 542.91 | PR | 68.7% | 692.06 | 108.35% | 108.35% |
| 64 | 128 | panel / panel | 5 | 2,022.11 | 625.28 | PR | 69.1% | 798.62 | 108.56% | 108.56% |
| 128 | 127 | panel / panel | 5 | 2,032.42 | 623.64 | PR | 69.3% | 793.74 | 108.18% | 108.18% |
| 256 | 128 | panel / panel | 7 | 2,185.09 | 652.97 | PR | 70.1% | 802.67 | 104.49% | 104.49% |
| 512 | 128 | panel / panel | 7 | 2,254.07 | 720.87 | PR | 68.0% | 808.07 | 95.28% | 95.28% |
| 1024 | 128 | panel / panel | 3 | 2,057.24 | 1,024.19 | PR | 50.0% | 818.87 | 67.96% | 67.96% |
| 2048 | 128 | panel / panel | 3 | 2,943.31 | 1,815.12 | PR | 38.3% | 1,018.56 | 47.70% | 68.36% |
| 4096 | 128 | panel / panel | 3 | 5,398.34 | 3,233.27 | PR | 40.1% | 2,037.12 | 53.55% | 76.75% |
| 8192 | 128 | panel / panel | 3 | 10,538.50 | 6,459.02 | PR | 38.6% | 4,074.23 | 53.62% | 76.84% |
