# Review: tuned RDNA 3 NVFP4 MoE vs native vLLM baseline

Measured on 2026-12-24 on the current Radeon 8060S (`gfx1151`, 40 CU,
wave32) using the synced lesson 12 launcher (production selector
`d2b8e09f98`) against the native vLLM Triton baselines. Raw paired samples are
in [vllm-baseline-review.json.gz](vllm-baseline-review.json.gz).

Environment: PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, FlyDSL 0.5.5,
Triton 3.8.0, vLLM 0.1.dev92+gc99f1a285. The vLLM NVFP4 emulation kernel hash is
`115e08c47f8549fab9e286e39346f0f4e73622528cc1e3b263f9aa338e9f84b5`, the same
kernel used for the original `591087e9` comparison. The run used
`experiments/nvfp4-moe-rdna3/compare.py 12 triton bf16 --rounds 12` over all
125 recorded Qwen4-35B-A3B calls (`queue1` 45, `small` 27, `int4` 53). Each
call uses the same checkpoint, hidden states, route IDs/coefficients and copied
weight addresses for every backend; timing covers the complete routed layer
graph. Outputs are checked against the PyTorch reference.

## Overall result

| Baseline | Median speedup | Mean | Range | All-round wins |
| --- | ---: | ---: | --- | ---: |
| vLLM Triton NVFP4 (packed/emulated) | **3.46×** | 3.54× | 2.27–6.11× | 125/125 cases (12/12 rounds each) |
| vLLM BF16 Triton experts | **4.67×** | 4.98× | 1.46–12.10× | 125/125 cases (12/12 rounds each) |

The earlier lesson-11 replay table (`results/replays.csv`) had a 3.32× median
vs vLLM Triton and 4.68× vs BF16. The prefill/selector update raises the packed
baseline median to 3.46×; the BF16 median stays similar because decode and
long-batch decode cases dominate the BF16 distribution, while prefill cases
improved.

## By workload suite

| Suite | Entries | Triton median | Triton range | BF16 median | BF16 range |
| --- | ---: | ---: | --- | ---: | --- |
| `queue1` | 45 | 3.35× | 2.35–6.11× | 5.01× | 1.49–12.06× |
| `small` | 27 | 3.03× | 2.38–5.11× | 5.64× | 1.95–12.10× |
| `int4` | 53 | 3.61× | 2.27–5.53× | 2.46× | 1.46–12.09× |

## By token bucket

| Tokens | Entries | Triton median | BF16 median |
| --- | ---: | ---: | ---: |
| 1–3 | 10 | 3.49× | 9.66× |
| 4–12 | 23 | 3.08× | 8.10× |
| 13–128 | 44 | 2.67× | 5.01× |
| 129–512 | 6 | 4.50× | 4.28× |
| 513–1,536 | 9 | 5.39× | 3.19× |
| 1,537+ | 33 | 3.62× | 1.84× |

The smallest margin is 2.27× against Triton at a larger decode/prefill entry;
the largest is 6.11×. All paired rounds favored the tuned FlyDSL path for both
baselines.

## Representative entries (`queue1`)

| Recording | T | Tuned FlyDSL µs | vLLM Triton µs | BF16 µs | Triton speedup | Old Triton speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode-m1-p50` | 1 | 76.7 | 286.9 | 925.2 | 3.74× | 3.74× |
| `decode-m16-p50` | 16 | 655.2 | 1,763.6 | 3,671.8 | 2.69× | 2.78× |
| `decode-m64-p50` | 64 | 1,574.2 | 6,180.8 | 7,233.4 | 3.93× | 3.94× |
| `mixed-129-512-p50` | 316 | 2,543.9 | 11,318.0 | 10,679.2 | 4.45× | 4.21× |
| `mixed-513-1023-p50` | 632 | 3,316.0 | 19,767.0 | 11,618.3 | 5.96× | 5.11× |
| `mixed-1024-2048-p50` | 1,224 | 4,697.8 | 23,569.4 | 13,401.1 | 5.02× | 4.47× |
| `prefill-4097-8192-p50` | 8,027 | 19,028.0 | 60,201.9 | 28,355.8 | 3.16× | 2.95× |
| `prefill-4097-8192-p95` | 8,027 | 18,449.9 | 59,242.0 | 27,715.0 | 3.21× | 3.00× |

The medium/long prefill improvements come from lesson 12 row reuse and the
selector retune (48-row wave gate through 2,048 tokens on Qwen4, 128-row
cooperative gate through 36,608 routes, then 96 rows). Absolute microsecond
numbers are from this live run; the saved baseline files use the same inputs and
kernel hashes.
