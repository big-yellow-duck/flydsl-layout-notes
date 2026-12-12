# Dense NVFP4 model shapes and roofline on gfx1151

[Post-cleanup performance by projection and token count](gfx1151-vllm-post-dot.md)

[Earlier vLLM crossover and roofline measurements](gfx1151-vllm-prefill-crossover.md)

[vLLM prefill tiling and decoded GEMM measurements](gfx1151-vllm-prefill-tiling.md)

[vLLM crossover and K-stage scheduling measurements](gfx1151-vllm-k-stage-scheduling.md)

[Earlier crossover and narrow prefill measurements](gfx1151-vllm-prefill-followup.md)

[Retuned vLLM selector measurements for these shapes](gfx1151-vllm-selector-tuning.md)

[vLLM BF16 dot and WMMA crossover measurements](gfx1151-vllm-dot-wmma.md)

These are per-device GEMM dimensions for tensor parallel size 1. `N` is the output
width, `K` is the input width, and `M` is the token count. For merged projections,
`N` sums the Q, K and V widths or the gate and up widths. All timings use
BF16 activations. The Qwen3.8-27B section uses checkpoint weights. The other
shape comparisons use seeded NVFP4 data. W4A4 serving also runs activation
quantize–dequantize. The backend applies to dense NVFP4 layers on ROCm
`gfx1151`. Routed MoE experts
use a separate backend. [vLLM kernel documentation](https://github.com/big-yellow-duck/vllm/blob/8894199edd0e5456a34e68893424ac230e2436ff/docs/features/quantization/kernels.md#nvfp4-on-radeon-8060s)

## Qwen3.8-27B shapes from the vLLM PR

The PR's end-to-end serving comparison used the QUASAR Compressed Tensors W4A4
checkpoint with Octave Compact. The six distinct `(N,K)` pairs below are the
dense NVFP4 projection shapes after vLLM merges checkpoint weights. The
roofline gaps come from separate W4A16 HIP graph measurements using the same
checkpoint's packed weights and BF16 inputs. [vLLM PR](https://github.com/vllm-project/vllm/pull/73263) · [Pinned checkpoint](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4/tree/a07bf63ed441cfa8b58731c2ad1ff60fe243ce91)

| vLLM projection | N × K | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlp.down_proj` | 5120 × 17408 | 1.21× | 1.14× | 1.04× | 1.08× | 1.05× |
| `mlp.gate_up_proj` | 34816 × 5120 | 1.14× | 0.98× | 1.08× | 1.06× | 1.07× |
| `linear_attn.in_proj_qkvz` | 16384 × 5120 | 1.23× | 1.00× | 1.19× | 1.15× | 1.03× |
| `linear_attn.in_proj_ba` | 96 × 5120 | 5.05× | 2.59× | 1.79×† | 1.30×† | 1.57×† |
| `linear_attn.out_proj` and `self_attn.o_proj` | 5120 × 6144 | 1.35× | 1.25× | 1.07× | 1.13× | 1.09× |
| `self_attn.qkv_proj` | 14336 × 5120 | 1.27× | 1.02× | 1.18× | 1.16× | 1.05× |

† The `96 × 5120` BA projection uses the repacked dequant-plus-matmul fallback
at the three marked token counts. The output-projection row uses layer 0
linear-attention weights. Full attention uses the same dimensions. The earlier
lesson also measured the standalone `17408 × 5120` gate projection.
[Checkpoint-native lesson results](README.md#checkpoint-native-fused-versus-unfused)

## Previously measured shapes

The first shape sweep compared the fixed vLLM selector with stock Triton weight
dequantization plus BF16 matmul at powers of two from `M=1` to `8192` and at
`M=257`. The fused route won 55 of 60 point medians. The
second seed confirmed the DeepSeek standalone KV-A slowdown at `M≥1024` and
near parity for Phi-3.5 at `M=4096` and `8192`. The table gives the fused roofline
gaps from the expanded-rotation roofline study below.

| Projection | N × K | M=1 | M=128 | M=512 | M=2048 | M=8192 | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 2.34× | 2.00× | 1.68× | 1.74× | 1.58× | [Config](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 1.59× | 1.78× | 1.39× | 1.36× | 1.24× | [Config](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/blob/main/config.json) |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 1.27× | 1.09× | 1.13× | 1.08× | 1.02× | [Config](https://huggingface.co/microsoft/Phi-3.5-mini-instruct/blob/main/config.json) |
| Mistral NeMo MLP down | 5120 × 14336 | 1.28× | 1.25× | 1.07× | 1.15× | 1.13× | [Config](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/blob/main/config.json) |

## Additional checkpoint shapes

Each row comes from a checkpoint with NVFP4 weights for the named dense
projection. For Qwen3 30B-A3B the measured projection is QKV attention.

| Projection | N × K | Checkpoint scheme | M=1 | M=128 | M=512 | M=2048 | M=8192 | Source |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Llama 3.1 8B QKV | 6144 × 4096 | ModelOpt W4A4 | 1.34× | 1.12× | 1.14× | 1.17× | 1.14× | [Config](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-NVFP4/blob/bdb54e24298451af785c0ac63c1b485e9b7400a2/config.json) |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | ModelOpt W4A4 | 1.25× | 1.04× | 1.07× | 1.05× | 1.03× | [Config](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-NVFP4/blob/bdb54e24298451af785c0ac63c1b485e9b7400a2/config.json) |
| Llama 3.1 8B MLP down | 4096 × 14336 | ModelOpt W4A4 | 1.24× | 1.40× | 1.21× | 1.22× | 1.11× | [Config](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-NVFP4/blob/bdb54e24298451af785c0ac63c1b485e9b7400a2/config.json) |
| Qwen3 14B QKV | 7168 × 5120 | ModelOpt W4A16 | 1.28× | 1.12× | 1.07× | 1.07× | 1.04× | [Config](https://huggingface.co/raoashish10/Qwen3-14B-NVFP4-W4A16/blob/1e96381bbe5a8eac7c341be46f1129d7b37b43de/config.json) |
| Qwen3 30B-A3B QKV | 5120 × 2048 | ModelOpt W4A4 | 1.86× | 1.59× | 1.23× | 1.36× | 1.35× | [Config](https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4/blob/2538ded2a4edb247b4d2b4a8ba24e44bd4c017c3/config.json) |
| Gemma 3 12B text QKV | 8192 × 3840 | Compressed Tensors W4A4 | 1.18× | 1.10× | 1.20× | 1.07× | 0.99× | [Config](https://huggingface.co/NeoChen1024/gemma-3-12b-it-NVFP4/blob/90152908233cae111ec85f78f3d69bdcbd1c6ffd/config.json) |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | Compressed Tensors W4A16 | 1.19× | 1.37× | 1.03× | 1.26× | 1.25× | [Config](https://huggingface.co/gratex/mistral-small-3.2-24b-Instruct-2506-NVFP4A16/blob/370c6f800609e549a170c551cc5d9fdd0ed1cece/config.json) |
| Qwen3 32B MLP gate/up | 51200 × 5120 | ModelOpt W4A4 | 1.11× | 1.11× | 1.06× | 1.01× | 1.05× | [Config](https://huggingface.co/nvidia/Qwen3-32B-NVFP4/blob/16426c6eb87be9e27c14cc9fb318f9c7a5f8588c/config.json) |
| Llama 3.3 70B MLP down | 8192 × 28672 | ModelOpt W4A4 | 1.36× | 1.12× | 1.18× | 1.15× | 1.16× | [Config](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-NVFP4/blob/f792b707002f2c613e0729c6b37bbcedc4efa94e/config.json) |

## Roofline and results

On Radeon 8060S, the fastest median from the streaming-memory controls was
**244.7 GB/s**, using a Triton streaming read plus block reduction on 128 MiB
inputs. The fastest BF16 `torch.mm` control reached **33.90 TFLOP/s**
at `M=N=K=8192`. Each table entry is measured fused latency divided by
`max(payload bytes / bandwidth, 2MNK / BF16 throughput)`. A value of `1.25×`
means 80% of the empirical roof. The payload counts packed weights, K16 scales,
and BF16 input and output once. Tile rereads, split-K work and other intermediates
are outside the ideal payload. The empirical roof uses measured controls, so
values near 1.00× can move to either side with clocks and kernel geometry.

The benchmark used HIP events around warmed graph replays at vLLM
`8894199`, FlyDSL 0.5.5, PyTorch `2.13.0+rocm10.1.0`
and HIP `7.16.26385`. Every comparison used nine paired timing rounds and at
least 64 MiB of rotating packed weights and scales, sized beyond the GPU's 32 MiB
Infinity Cache. Five projections already reached that footprint with two weight
buffers in the initial synthetic sweep. The remaining synthetic projections
were rerun with more buffers. The Qwen checkpoint graphs rotate enough weight
buffers to meet the same footprint and reuse two BF16 input buffers. Weight
repacking ran before timing and the output checks passed against stock emulation. [AMD GPU specifications](https://rocm.docs.amd.com/en/docs-10.1.0/reference/gpu-specs.html) · [Raw timings, configurations and calibrations](gfx1151-vllm-model-shapes.json.gz)

At `M=1`, the bandwidth-reference gaps span **1.11×–2.34×**.
At `M=8192`, generic emulation still leads on DeepSeek standalone KV-A
(`2.348 ms` versus `3.148 ms` fused)
and Qwen3 30B-A3B QKV
(`5.654 ms` versus `6.859 ms` fused).
At the same `M`, fusion speeds up Mistral Small 24B MLP down by
**2.13×** and Llama 3.3 70B MLP down by **2.13×**.
