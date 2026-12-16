# R9700 · Split-K read hint measurements

[Selector decision](hints.md) · [All 198 shapes per compiler](gfx1201-vllm-hints.csv) · [Paired graph samples and ISA metadata](gfx1201-vllm-hints.json.gz)

Changes are computed within pairs before aggregating. A negative change means lower latency. The worst shape uses the median over four trials. Each trial has 13 paired rounds.

| FlyDSL | Group | Faster shapes | Faster trials | Mean change | Worst shape |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | All changed shapes | 163/164 | 650/656 | -1.05% | +0.01% |
| 0.4.1 | Three MLPs, M=33–64 | 96/96 | 383/384 | -0.98% | -0.22% |
| 0.4.1 | Additional changed shapes | 67/68 | 267/272 | -1.14% | +0.01% |
| 0.4.1 | Unchanged controls | 16/34 | 62/136 | +0.04% | +0.41% |
| 0.5.5 | All changed shapes | 164/164 | 636/656 | -1.00% | -0.03% |
| 0.5.5 | Three MLPs, M=33–64 | 96/96 | 372/384 | -0.91% | -0.05% |
| 0.5.5 | Additional changed shapes | 68/68 | 264/272 | -1.12% | -0.03% |
| 0.5.5 | Unchanged controls | 12/34 | 60/136 | +0.03% | +0.38% |

## Changed shapes by card and capture order

Each row uses one trial per changed shape. The replay order is shuffled independently of capture order.

| FlyDSL | GPU | Captured first | Faster trials | Mean change |
| --- | ---: | --- | ---: | ---: |
| 0.4.1 | 0 | Previous | 162/164 | -1.09% |
| 0.4.1 | 0 | New | 163/164 | -1.08% |
| 0.4.1 | 1 | Previous | 162/164 | -1.00% |
| 0.4.1 | 1 | New | 163/164 | -1.04% |
| 0.5.5 | 0 | Previous | 158/164 | -1.00% |
| 0.5.5 | 0 | New | 163/164 | -1.01% |
| 0.5.5 | 1 | Previous | 157/164 | -0.99% |
| 0.5.5 | 1 | New | 158/164 | -1.00% |

## Catalog projections at the tile boundaries

| FlyDSL | Projection | M | Graph µs | Paired change | Ideal | Fused | µs to 85% fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Llama 3.1 8B MLP down | 33 | 64.40 → 63.78 | -0.76% | 83.1% → 83.9% | 84.0% → 84.9% | 0.23 |
| 0.4.1 | Llama 3.1 8B MLP down | 48 | 65.56 → 64.90 | -0.87% | 82.9% → 83.8% | 83.9% → 84.7% | 0.20 |
| 0.4.1 | Llama 3.1 8B MLP down | 49 | 68.54 → 67.62 | -1.35% | 79.4% → 80.5% | 80.3% → 81.4% | 2.85 |
| 0.4.1 | Llama 3.1 8B MLP down | 64 | 70.47 → 69.44 | -1.51% | 78.5% → 79.6% | 79.4% → 80.5% | 3.65 |
| 0.4.1 | Mistral NeMo MLP down | 33 | 78.24 → 77.61 | -0.89% | 85.0% → 85.7% | 86.0% → 86.7% | 0.00 |
| 0.4.1 | Mistral NeMo MLP down | 48 | 80.21 → 79.06 | -1.35% | 84.1% → 85.3% | 85.0% → 86.3% | 0.00 |
| 0.4.1 | Mistral NeMo MLP down | 49 | 84.07 → 82.42 | -1.93% | 80.3% → 81.9% | 81.2% → 82.8% | 2.11 |
| 0.4.1 | Mistral NeMo MLP down | 64 | 86.58 → 85.01 | -1.75% | 79.0% → 80.5% | 79.9% → 81.4% | 3.62 |
| 0.4.1 | Qwen3.8-27B MLP down | 33 | 93.34 → 93.01 | -0.22% | 86.4% → 86.7% | 87.4% → 87.7% | 0.00 |
| 0.4.1 | Qwen3.8-27B MLP down | 48 | 95.67 → 95.32 | -0.41% | 85.4% → 85.7% | 86.4% → 86.7% | 0.00 |
| 0.4.1 | Qwen3.8-27B MLP down | 49 | 99.92 → 99.93 | -0.47% | 81.9% → 81.9% | 82.8% → 82.8% | 2.62 |
| 0.4.1 | Qwen3.8-27B MLP down | 64 | 103.52 → 103.37 | -0.34% | 80.0% → 80.1% | 80.9% → 81.1% | 4.80 |
| 0.5.5 | Llama 3.1 8B MLP down | 33 | 63.94 → 63.50 | -0.62% | 83.7% → 84.3% | 84.6% → 85.2% | 0.01 |
| 0.5.5 | Llama 3.1 8B MLP down | 48 | 64.70 → 64.02 | -0.99% | 84.0% → 84.9% | 85.0% → 85.9% | 0.00 |
| 0.5.5 | Llama 3.1 8B MLP down | 49 | 68.69 → 67.54 | -1.08% | 79.3% → 80.6% | 80.2% → 81.5% | 2.77 |
| 0.5.5 | Llama 3.1 8B MLP down | 64 | 70.46 → 69.21 | -1.47% | 78.5% → 79.9% | 79.4% → 80.8% | 3.42 |
| 0.5.5 | Mistral NeMo MLP down | 33 | 78.64 → 77.91 | -0.93% | 84.6% → 85.4% | 85.6% → 86.4% | 0.00 |
| 0.5.5 | Mistral NeMo MLP down | 48 | 80.14 → 78.99 | -1.39% | 84.1% → 85.4% | 85.0% → 86.3% | 0.00 |
| 0.5.5 | Mistral NeMo MLP down | 49 | 84.85 → 82.69 | -1.59% | 79.6% → 81.6% | 80.5% → 82.5% | 2.39 |
| 0.5.5 | Mistral NeMo MLP down | 64 | 86.78 → 85.26 | -1.51% | 78.8% → 80.2% | 79.8% → 81.1% | 3.87 |
| 0.5.5 | Qwen3.8-27B MLP down | 33 | 93.54 → 93.24 | -0.38% | 86.2% → 86.5% | 87.2% → 87.5% | 0.00 |
| 0.5.5 | Qwen3.8-27B MLP down | 48 | 95.55 → 95.66 | -0.05% | 85.5% → 85.4% | 86.5% → 86.4% | 0.00 |
| 0.5.5 | Qwen3.8-27B MLP down | 49 | 101.00 → 100.71 | -0.11% | 81.0% → 81.2% | 81.9% → 82.1% | 3.40 |
| 0.5.5 | Qwen3.8-27B MLP down | 64 | 104.21 → 103.65 | -0.28% | 79.5% → 79.9% | 80.4% → 80.8% | 5.09 |

## Estimated coverage across 399 shapes

Only three catalog entries use the new hint. This estimate replaces their times with the new measurements and keeps the [prior KV-A](reuse.md) and [other catalog](mixed.md) measurements. The control column uses the archived times from those earlier runs.

| FlyDSL | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: |
| 0.4.1 | 178 → 178 | 296 → 296 |
| 0.5.5 | 180 → 180 | 296 → 296 |

## Compiled WMMA checks and output error

| FlyDSL | Builds | Max VGPRs | Max LDS bytes | Spills and scratch operations | Max relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 170 | 212 | 16896 | 0 | 0.001774 |
| 0.5.5 | 170 | 209 | 16896 | 0 | 0.001774 |
