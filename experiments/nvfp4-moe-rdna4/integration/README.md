# vLLM · gfx1201 NVFP4 with W8A8 compute

[Draft PR #78656](https://github.com/vllm-project/vllm/pull/78656) · [Pinned selector](https://github.com/big-yellow-duck/vllm/blob/db44ef655f1a3db8906917568b3240aa53601f85/vllm/model_executor/layers/fused_moe/experts/rdna4_nvfp4/selector.py) · [Standalone measurements](../timings.md)

The [lesson 08 solution](../../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/08-selector/solution.py) follows the single-rank integration at `db44ef65`. The 70 schedules include 17 direct and 53 grouped calls. [Check the mapping](../check_integration.py) for every token count from 1 through 8,192 on all five geometries. This check compares both projections, routing flags, encoding and reduction. It accounts for fields folded into the vLLM kernels. The lesson uses (M, H, E, I, top-k) and the vLLM selector takes M and (H, I, E, top-k).

vLLM splits larger requests into chunks and warms the selected kernels at startup. The lesson exposes a generic path for teaching and a `config=` argument for pinning a preset. Unsupported geometries are outside the vLLM fast path. Neither the prepared palette nor a prepacked copy of the expert bank is required.

## Single-GPU serving

One R9700, TP=1, [Qwen3-30B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4/tree/2538ded2a4edb247b4d2b4a8ba24e44bd4c017c3), BF16 inputs, checkpoint FP8 KV cache. Median output tokens/s over three runs of `vllm bench serve` with seed 42, two warmups, fixed output length and prefix caching disabled. Each run used a concurrency cap and the prompt count shown. Startup time is excluded.

| Concurrency | Input / output tokens | Prompts | Stock auto | FlyDSL | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 / 128 | 16 | 67.09 | 98.18 | 1.46× |
| 8 | 128 / 128 | 32 | 224.66 | 427.97 | 1.90× |
| 8 | 2048 / 64 | 24 | 89.85 | 223.86 | 2.49× |

[Individual runs](serve-runs.csv) and [medians with TTFT and TPOT](serve-medians.csv) use `main` for stock `30d694bd`, `warm` for `db44ef65` with startup warmup and `fly` for an earlier revision (`bcc821db`). Compare `main` with `warm`. The [PR](https://github.com/vllm-project/vllm/pull/78656) gives the commands and environment. The vLLM runs used Python 3.14.10, PyTorch 2.14.0+rocm10.1.0 and FlyDSL 0.5.5. The course uses a separate Pixi lock. These measurements exclude expert parallelism.

## What the layer comparisons measure

- With [checkpoint layer 3 scales and routing](checkpoint-layer3.csv), FlyDSL beat the default `auto` backend on 14/14 token counts with 4.05× geometric mean speedup.
- In [vLLM’s per-token emulation benchmark](layer-latencies.csv) it won 70/70 synthetic comparisons with 4.37× geometric mean speedup. [The summary](layer-summary.csv) includes a separate run using layer 3 weights with that benchmark's scaling policy.
- The [standalone roofline](../README.md#which-roof) uses calibrated memory and math rates. Its paired timing control is tuned lesson 04. These baselines answer different questions.

## Numerical checks

Dynamic FP8 activations can change the answer. Against a full-matmul FP8 reference, layer 3 had three elements outside the pointwise tolerance at M=4,096 and three at M=8,192. [Recomputing in K16 order](checkpoint-k16.csv) removed those mismatches. A BF16 rounding boundary before requantization can change multiple FP8 codes in one row. An additional synthetic Qwen3 draw at M=8,192 also had eight pointwise misses in 16,777,216 outputs. The measured grid does not guarantee agreement on every draw.

[Five-shot GSM8K](gsm8k.csv) counted 1,202/1,319 correct on stock and 1,209/1,319 on FlyDSL using the last numeric answer. The 512-token cap was reached 14 and 56 times respectively. [Counting length-limited answers as wrong](gsm8k-stop.csv) gives 1,196 and 1,169. The conclusion depends on the stopping rule.
