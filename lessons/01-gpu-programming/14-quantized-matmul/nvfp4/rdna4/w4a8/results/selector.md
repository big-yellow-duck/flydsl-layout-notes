# R9700 · RDNA 4 selector tuning

[Latest BF16 layer results and roofline coverage](geometry.md)

[Fused dot and dynamic activation dispatch](dispatch.md)

[Paired results by model and batch](tuned.md) · [Both FlyDSL versions in CSV](gfx1201-vllm-tuned.csv) · [Paired samples and final ISA audits](gfx1201-vllm-tuned.json.gz) · [Candidate measurements](gfx1201-vllm-search.json.gz)

The control uses the exact schedule saved for each shape at [10a409c](https://github.com/big-yellow-duck/vllm/commit/10a409cac671068e54a0090070dcba89dcbcfc3d). The candidate uses the tuned WMMA schedules in the local `rdna4-nvfp4-emulation` worktree, before activation dispatch. Both call the same WMMA kernel with the same prepared weights. The BF16 measurement includes dynamic per-token activation quantization. This measures one projection at TP=1. It excludes weight preparation, W4A4 activation rounding, model execution and serving.

## How much did tuning help?

The BF16-input layer took **12.8% less time** across 399 cases on FlyDSL 0.4.1. The prepared FP8 core took **16.2% less time**. These are geometric means of paired time ratios. The largest full-layer slowdown was below 0.4%. On FlyDSL 0.5.5 the layer and core took 12.1% and 15.4% less time, respectively. The largest layer slowdown was 0.78%.

| FlyDSL | Path | Median / theoretical | Median / measured fused | At least 85% of measured fused, before → after |
| --- | --- | ---: | ---: | ---: |
| 0.4.1 | BF16 input | 75.0% | 87.2% | 177 → 234 |
| 0.4.1 | FP8 core | 82.9% | 93.1% | 265 → 312 |
| 0.5.5 | BF16 input | 73.5% | 87.7% | 204 → 238 |
| 0.5.5 | FP8 core | 82.2% | 93.4% | 279 → 309 |

**The 85% goal remains open for individual shapes.** With FlyDSL 0.4.1, 134 layers and 189 cores reached 85% of theoretical peak. The layer at M=64 improved by 24.2% but still reached only 74.0% of the measured fused reference at the median. At M=8192 the corresponding median was 93.1% of the fused reference and 35.2% of theoretical peak. The pure matrix throughput excludes the per-group work that NVFP4 needs.

The largest percentage improvements came from reducing idle waves on small grids. At M=1, Qwen BA went from 18.62 to 7.21 µs and DeepSeek KV-A from 23.61 to 10.36 µs. For Qwen BA the theoretical layer time is 0.448 µs. Reaching 85% would require 0.527 µs for the entire operation. [Per-token FP8 quantization by itself](activation.json) took 3.62 µs, before WMMA could start. The [conversion probe](activation.py) timed 128 calls per HIP graph with alternating BF16 inputs and 13 measured rounds. Changing the WMMA tile cannot remove that separate operation.

Both environments used the same PyTorch and ROCm versions as the baseline. The 0.4.1 run used Python 3.12.16 to reproduce the original lesson environment. The 0.5.5 run used Python 3.13.18. Comparisons are within each environment. All 399 shapes passed in each run. The two outputs agreed exactly for each schedule and the maximum sampled relative L2 error was 0.2041%. Both compiler versions emitted 99 selected WMMA variants with zero VGPR and SGPR spills, zero private bytes and no scratch instructions.

## What changed

- Narrow grids use 16-column register tiles. For Qwen BA, each of the six workgroups splits K across 16 waves and reduces through LDS. For DeepSeek KV-A, eight waves share the tile and advance by K128. Larger M supplies row parallelism, so the selector reduces the number of K slices.
- At intermediate M the choice of 32 or 64 columns changes how much work each group owns. A 64-row tile can use four column waves when there are few output columns. For deep K, two or four independent workgroups publish their FP32 partials and the last arrivals reduce them. The shorter K stage remains useful on Phi-3.5 Mini at M=64.
- Most aligned prefill shapes share both operands through swizzled LDS and use 128 × 64 × 128 tiles. The selector changes the cache policy on weight reads at large M. It handles merged gate/up using the actual merged output width.
- Both dot and WMMA were screened for small M. At M=1 on Qwen BA, a standalone dot prototype saved about 0.5 µs over the tuned WMMA core. That advantage diminished as M grew. A separate Triton quantizer lost on narrow prefill. A separate fused Triton dot experiment reduced Qwen BA from 7.38 to 6.34 µs at M=1 but lost on DeepSeek KV-A. It requires an additional kernel implementation. This first pass kept the original per-token quantizer. The [follow-up](dispatch.md) measures a FlyDSL version and the fused dot path.

## Correctness checks

The vLLM run passed 21 focused kernel tests, including eight new cases for aligned tiles, partial tiles and split-K reductions. A dynamic-shape integration check also exercised both M=8196 row splits. For a small model check we quantized 252 Qwen3-4B transformer projections and evaluated 16 sequences of 256 tokens. Next-token accuracy was 68.19% on the tuned W4A8 path and 68.01% on vLLM emulation. Mean token negative log likelihood was 1.5777 and 1.5705 respectively. This sample measures the two arithmetic paths and is too small to establish model-wide quality.

## Measurement details

The two R9700s split projections by catalog index. Trials rotated at least 128 MiB of distinct weights and scales and alternated two activation buffers. Four HIP graphs ran in shuffled order for each case, covering the draft and tuned core and the corresponding BF16-input layers. We recorded 13 rounds after three warm rounds. Each sample averages three rotations through M=128 and one rotation above it. The CSV gives individual medians and the median paired latency ratio. The tables aggregate these ratios by geometric mean. The roofline values use the [same fixed references as the initial run](README.md#roofline-definitions) for both software versions. A value above 100% of the register-loop reference means a shape beat that particular probe.

The seven scheduling sweeps covered 1,553 distinct shape and configuration combinations. We excluded 28 spill-producing trials. The [search log](gfx1201-vllm-search.json.gz) groups candidates by sweep. Index `i` joins the timing rows to the compiled schedule within each sweep. Index −1 is the draft control. Each candidate records its VGPR, SGPR and LDS use. Each timing row contains seven warmed samples from rotating-weight HIP graphs, in microseconds per projection. The complete comparison reused measurements only for cases whose full configuration stayed identical across selector revisions.

To regenerate the tables and validate both result archives, run `python tuning.py` from this directory. For a new comparison, follow the [baseline setup](README.md#reproduce), run `audit.py` on the candidate and replace `benchmark.py "$run"` with `compare.py "$run" "$run"` in the two-device loop. Use a separate directory for each environment. After both finish, run

```bash
python tuning.py --data "$run041" "$run055" --config "$vllm/vllm/model_executor/kernels/linear/nvfp4/rdna4/config.py"
```
