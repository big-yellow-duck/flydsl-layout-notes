# Native transposed-B BF16 LM head on gfx1201

This experiment computes `hidden @ weight.T` from the BF16 weight already loaded by vLLM. Each block writes 32 vocabulary columns. There is no weight copy, split-K workspace, output transpose or reduction kernel.

```python
from skinny import matmul_bf16

with torch.inference_mode():
    logits = matmul_bf16(hidden, weight)
```

Use contiguous, 16-byte aligned BF16 inputs on one gfx1201. Hidden states have shape [M, 2048] for 1–32 rows. The weight has shape [N, 2048] with N a multiple of 32 for the defaults. The result is contiguous BF16 [M, N] with FP32 accumulation. This is an inference experiment. No vLLM dispatch is installed.

## Why use LDS here?

The [lesson 16](../../lessons/01-gpu-programming/13-matmul/16-right-register-staging/) register path gathers B one BF16 value at a time along K from a row-major [K, N] matrix. The checkpoint already places adjacent K values together. The new kernel fetches eight at a time with a 128-bit buffer load. Threads cooperate across a K row and stage both operands in LDS with eight BF16 values of padding per row. Each wave then reads the WMMA layout for 16 output columns. The block prefetches the next K stage while computing the current one.

| M | Tile M × N × K | Waves | A / B load modifiers | Output store modifier |
|---|---|---|---|---|
| 1–16 | 16 × 32 × 512 | 2 | 0 / 1 | 3 |
| 17–32 | 32 × 32 × 256 | 2 | 0 / 5 | 3 |

These are the two default configurations of the same kernel. Bounded buffers suppress out-of-range M rows. N and K always use whole tiles. The store modifier was selected by timing repeated projections and checking the result with a separate logits conversion.

## Reproduce

Run in this directory with PyTorch, ROCm and FlyDSL installed. The benchmark also needs a built ROCm vLLM environment and the Qwen3 checkpoint shard containing the BF16 head.

```bash
python check.py
weights=/model/model-00004-of-00004.safetensors
python benchmark.py "$weights" --rows {1..17} 24 32 --output paired.jsonl
python benchmark.py "$weights" --rows 1 5 7 16 32 --cast --output cast.jsonl
```

Expose one gfx1201 at a time with ROCR_VISIBLE_DEVICES. The paired benchmark alternates native and vLLM HIP graphs and records GPU event timings in microseconds. The cast option includes reading the projection and converting all local logits to FP32. It uses a separate graph for each implementation. Neither benchmark includes tensor-parallel communication, sampling, or the rest of the model.

## R9700 measurements

Both R9700s independently ran the full Qwen3-30B-A3B head and its first local TP2 shard. We used the BF16 head of nvidia/Qwen3-30B-A3B-NVFP4, synthetic BF16 hidden states, FlyDSL 0.5.5, Torch 2.14.0+rocm10.1.0 and vLLM b263ff52. The [measured grid](results.csv) covers every M from 1 through 17, plus 24 and 32. Each entry averages the two GPU medians from 50 interleaved HIP graph samples per implementation per card. Lower latency is better. Positive savings and all win counts favor the native kernel. A pass requires lower median latency, positive median paired savings and a majority of wins on each card.

- The five-way comparison includes vLLM's unquantized linear method, direct PyTorch, two lesson 16 paths and the native projection. The checkpoint path includes the activation and output transposes. The pretransposed path uses a separate weight prepared before timing. The latter is a steady-state comparison only.
- Keep vLLM's wvSplitK at M=1. For all other sampled rows the native projection beat vLLM in every timed round on both cards. At TP1 M=2, the comparison with lesson 16's checkpoint path was tied on win count in the five-way run. A separate two-way comparison at three replay counts gave the native kernel 598 wins out of 600 paired samples, reducing median latency by 1.4–1.5%. This experiment stays separate from the numbered progression.
- The maximum relative L2 error against a full FP32 projection was below 0.00167. We changed the input and poisoned the output before the second correctness check.
- The useful-byte reference is 2 × (MK + NK + MN) divided by measured streaming bandwidth, approximately 632 GB/s on each GPU. Small values above 100% reflect the different cache behavior of the graph and the calibration kernel. They do not measure physical DRAM utilization.
- [Paired timings including FP32 conversion](consumer.csv) independently check the store hint with a downstream consumer. [rocprofv3 counters](profile.csv) are medians of six isolated dispatches on GPU 0, collected separately from timings. Blank entries indicate unavailable or inapplicable measurements.

The LDS conflict percentage divides SQC_LDS_BANK_CONFLICT by SQC_LDS_IDX_ACTIVE. The SDK marks these counters as emulated. It is not a percentage of elapsed kernel time and says nothing about VGPR bank conflicts. For M=5 the lesson 16 LDS path measured 40%. Four extra BF16 elements per LDS row with narrower stores removed the conflicts but left latency near 995 µs. The register-only path had no LDS accesses and fetched 1,126.5 MiB. The native path fetched 593.5 MiB, used no scratch and recorded zero LDS conflicts.
