# gfx1151 dense NVFP4 performance after the v_dot cleanup

[Comparison with the original ready-for-review PR](gfx1151-vllm-pr-ready.md)

This replay compares the [frozen pre-dot selector](gfx1151-vllm-dot-wmma.md)
with the cleaned selector based on vLLM commit `c4e86a0`. The baseline already
includes tuned Triton GEMV, WMMA and decoded matmul. Changes at larger M
come from prefill tuning. The dot count tracks BF16 pair-dot launches.
[Paired samples, configurations and source hashes](gfx1151-vllm-post-dot.json.gz)

## Latency by token count

Negative changes mean faster execution. Each shape gets equal weight.
The catalog and crossover sweeps independently measure M=1.

| Sweep or M | Cases | Using dot | Latency change | ≥85% of roof before → after |
| --- | ---: | ---: | ---: | ---: |
| Catalog | 95 | 19 | -1.3% | 79 → 79 |
| 1 | 19 | 19 | -1.9% | 15 → 15 |
| 128 | 19 | 0 | -1.6% | 13 → 13 |
| 512 | 19 | 0 | -1.5% | 16 → 16 |
| 2048 | 19 | 0 | -0.8% | 17 → 17 |
| 8192 | 19 | 0 | -0.9% | 18 → 18 |
| M=1 repeat, 31 rounds | 19 | 19 | -1.1% | 15 → 15 |
| Crossover | 228 | 108 | -4.9% | 33 → 50 |
| 1 | 19 | 19 | -4.3% | 12 → 16 |
| 2 | 19 | 19 | -7.9% | 2 → 7 |
| 3 | 19 | 17 | -7.6% | 2 → 7 |
| 4 | 19 | 15 | -6.4% | 2 → 4 |
| 5 | 19 | 14 | -5.9% | 2 → 4 |
| 6 | 19 | 14 | -4.5% | 3 → 3 |
| 7 | 19 | 5 | -3.5% | 2 → 2 |
| 8 | 19 | 1 | -3.9% | 2 → 2 |
| 9 | 19 | 1 | -3.9% | 2 → 2 |
| 12 | 19 | 1 | -2.6% | 1 → 1 |
| 13 | 19 | 1 | -4.3% | 2 → 1 |
| 16 | 19 | 1 | -3.6% | 1 → 1 |
| Crossover, dot only | 108 | 108 | -6.6% | 23 → 41 |

## What repeated

The biggest average gains were at M=2–4. Decode at M=1 was more variable.
The [initial dot sweep](gfx1151-vllm-dot-wmma.md) measured 5.6% lower M=1
latency and 9.9% lower crossover latency. This replay found 1.9% and 4.9%
respectively against the same frozen source. The cleanup preserved the
selector decisions. These separate runs cannot isolate its timing effect.

* Qwen3.8-27B BA at M=1 improved by 8.5% in both the catalog and the
  31-round repeat. Its attention output took 8.1% and 5.0% longer,
  respectively, but was nearly flat (+0.1%) in the crossover sweep.
* Qwen3 30B-A3B QKV at M=1 improved by 11.9% in the catalog and only
  0.4% on repeat.
* None of the six largest crossover slowdowns exceeded 1% on a 31-round
  recheck. All six used WMMA. Llama 3.1 8B QKV at M=12 went from
  15.9% slower to 4.5% faster. Repeats use a second seed and are excluded
  from the original sweep totals.

## Projection timings

M=1 shows catalog median microseconds before and after. Percentages are
paired latency changes. The repeat column uses the separate 31-round run.

| Projection | N × K | M=1 µs | M=1 repeat | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 12.73 → 12.59 | -1.7% | -1.0% | -0.6% | -7.4% | -5.5% | -5.7% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 46.94 → 46.32 | +0.1% | +2.2% | -6.0% | -0.1% | -1.3% | -4.9% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 122.70 → 124.26 | -3.4% | +0.7% | -0.1% | +0.2% | -1.2% | +0.6% |
| Mistral NeMo MLP down | 5120 × 14336 | 183.74 → 182.87 | 0.0% | -1.5% | +0.2% | -1.8% | +2.5% | -1.1% |
| Llama 3.1 8B QKV | 6144 × 4096 | 64.79 → 70.03 | -2.3% | -0.1% | 0.0% | -0.1% | -2.1% | +1.3% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 293.63 → 294.42 | -0.3% | -0.1% | +0.4% | +0.1% | -0.4% | 0.0% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 146.09 → 146.04 | -0.4% | +0.2% | -4.0% | -4.4% | -4.3% | +1.1% |
| Qwen3 14B QKV | 7168 × 5120 | 92.45 → 92.38 | +0.9% | -2.3% | 0.0% | 0.0% | +0.4% | -0.3% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 30.62 → 27.16 | -0.4% | -11.9% | -6.8% | +0.1% | -0.9% | 0.0% |
| Gemma 3 12B text QKV | 8192 × 3840 | 80.94 → 80.96 | +7.6% | -0.1% | -2.0% | 0.0% | 0.0% | -0.1% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 421.46 → 419.21 | -0.5% | -0.2% | +0.1% | 0.0% | -2.4% | +1.5% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 666.13 → 624.73 | -1.2% | -6.1% | -1.6% | +0.5% | 0.0% | 0.0% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 582.43 → 583.18 | 0.0% | 0.0% | -0.1% | -2.2% | +0.6% | -1.0% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 220.23 → 219.92 | -0.1% | -3.9% | +0.1% | 0.0% | 0.0% | -0.1% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 423.96 → 423.54 | -7.9% | -8.8% | -0.1% | 0.0% | -0.5% | 0.0% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 216.99 → 213.98 | -5.3% | -0.8% | -0.7% | 0.0% | 0.0% | -0.2% |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 4.50 → 4.11 | -8.5% | -8.5% | -8.1% | -11.9% | 0.0% | -8.9% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 78.52 → 81.14 | +5.0% | +8.1% | -0.1% | -0.1% | +0.5% | +0.4% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 184.24 → 184.26 | -0.4% | +0.1% | 0.0% | +0.3% | 0.0% | +0.1% |

## Measurement and checks

Radeon 8060S, 20 reported CUs, FlyDSL 0.5.5 and PyTorch 2.13.0+rocm10.1.0.
These W4A16 timings cover warmed HIP graph matmuls with BF16 activations.
They exclude weight preparation, compilation, W4A4 activation quantization
and serving overhead. Six Qwen3.8-27B projections use the pinned QUASAR
checkpoint. The other 13 use seeded weights. See the
[shape catalog and roof calibration](gfx1151-vllm-model-shapes.md).

Each catalog and crossover case rotates at least 64 MiB of prepared weights over 13 paired rounds.
We take the median of paired after/before ratios per case, then the geometric
mean across cases. Separate median times can therefore give a slightly
different ratio. The roof uses 244.71 GB/s and 33.90 BF16 TFLOP/s.

The harness compared up to 32 leading and trailing rows against the frozen
implementation. The cleanup removed unused dot operand staging and inter-block
split-K paths while keeping the reduction between waves. The selector matched
the pre-cleanup schedules in 61,560 checks across 20 and 32 CU inputs and
both alignment settings. Only gfx1151 was timed.
