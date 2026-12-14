# BF16 MoE benchmarks

## vLLM 0.35.0 versus adaptive FlyDSL

**Triton recorded the lower graph median in 13 of 15 Qwen-shaped cases**, including all balanced batches from 1 through 512 tokens. FlyDSL led on two smaller one-token workloads. Its 1,024-token lead on the larger shape reversed in a longer run. The 256-token skewed result differed by less than 1%, so treat it as a tie.

We compared [lesson 06](../06-adaptive-dispatch/solution.py) with the [vLLM 0.35.0 Triton `fused_experts` entry point](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/fused_moe.py). Both consume the same contiguous BF16 weights, hidden states, FP32 coefficients and int32 IDs. Each timing includes assignment preparation, both expert projections, SwiGLU, weighting and the final reduction. The upstream router, model serving, compilation and input generation are outside the timing window. FlyDSL reuses output and scratch buffers. The vLLM entry point manages its own output. We check that tensor directly. Direct launches include allocation overhead, while graph replay reuses captured memory.

**Hardware caveat.** This is a Radeon 860M (physical gfx1152). The official ROCm container failed on a basic PyTorch tensor operation with `hipErrorInvalidKernelFile` under native detection. Both implementations ran in the same process with `HSA_OVERRIDE_GFX_VERSION=11.5.1`, so the runtime reports gfx1151. Keep these results separate from the native gfx1152 sweep and the older Radeon 8060S measurements.

The image supplied vLLM 0.35.0+rocm101, Triton 3.8.0 and PyTorch 2.13.0+rocm10.1.0. We added FlyDSL 0.4.1. vLLM used its default configuration heuristic in every case. It found no tuned file or override for these workloads. The raw samples include the resolved tile parameters.

All 21 paired cases passed. For the original assignments, both graph outputs also met the same elementwise bound against the PyTorch expert reference, `abs(error) <= 0.008 + 0.018 * abs(reference)`. Maximum absolute error was 0.0078125 for both. The harness separately checks replay with invalid expert IDs on FlyDSL only.

### Qwen3.5-35B-A3B dimensions

Synthetic H=2048, I=512, E=256, top-8. Balanced assignments cycle through all experts. In the skewed cases roughly four tokens in five share the same eight experts. Expert IDs are permuted with seed 15. Times are median **microseconds per expert-layer call** over five rounds of three iterations. Each graph replay contains two calls. Direct timings include gaps between host enqueues. [Raw Qwen-shaped samples](gfx1152-vllm-035-qwen.json)

| Tokens | Routing | FlyDSL graph | Triton graph | Graph winner | FlyDSL direct | Triton direct |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 1 | balanced | 1,580.5 | 902.2 | Triton 1.75× | 1,478.3 | 881.0 |
| 2 | balanced | 2,917.2 | 1,764.1 | Triton 1.65× | 2,458.4 | 1,888.1 |
| 4 | balanced | 5,430.5 | 3,772.5 | Triton 1.44× | 5,618.7 | 4,047.4 |
| 8 | balanced | 8,137.9 | 5,857.8 | Triton 1.39× | 9,053.4 | 7,655.2 |
| 16 | balanced | 21,713.0 | 16,156.5 | Triton 1.34× | 20,896.0 | 17,197.2 |
| 32 | balanced | 46,133.4 | 30,484.0 | Triton 1.51× | 26,611.5 | 22,403.4 |
| 64 | balanced | 42,838.0 | 29,419.2 | Triton 1.46× | 42,886.2 | 25,657.1 |
| 128 | balanced | 45,409.4 | 31,529.9 | Triton 1.44× | 39,745.1 | 30,592.8 |
| 256 | balanced | 45,534.0 | 28,767.4 | Triton 1.58× | 36,327.9 | 28,735.1 |
| 512 | balanced | 50,134.3 | 31,843.0 | Triton 1.57× | 26,377.3 | 27,036.1 |
| 1024 | balanced | 27,062.4 | 47,769.4 | FlyDSL 1.77× | 26,981.2 | 46,607.1 |
| 2048 | balanced | 78,516.9 | 59,863.8 | Triton 1.31× | 86,866.1 | 59,353.1 |
| 16 | skewed | 3,111.0 | 2,039.2 | Triton 1.53× | 4,607.5 | 2,912.4 |
| 256 | skewed | 27,722.4 | 27,935.6 | FlyDSL 1.01× | 34,261.5 | 29,122.9 |
| 2048 | skewed | 96,598.2 | 79,003.7 | Triton 1.22× | 101,153.1 | 79,102.3 |

### Repeatability at 512 and 1,024 tokens

The five FlyDSL graph samples at 1,024 tokens ranged from 27 to 67 ms. A second process repeated both balanced cases in reverse order, using 11 rounds of five iterations with two calls per graph. At 1,024 tokens, FlyDSL took **65.18 ms** versus **49.29 ms** for Triton. At 512 tokens, FlyDSL took **47.70 ms** versus **32.31 ms** for Triton. The original 1,024-token win did not reproduce. The measurements do not establish the cause of the variability. [Repeat samples](gfx1152-vllm-035-recheck.json)

### Does dispatch explain the one-token result?

Top-8 already creates eight routes for one token. Lesson 06 caps the sparse path at four, so every Qwen-shaped case uses grouped WMMA. In a [separate one-token run](gfx1152-vllm-035-paths.json), we compared the current dispatch (1,556.1 µs), lesson 03 GEMV (11,874.0 µs), lesson 02 direct WMMA (1,708.5 µs) and vLLM (901.2 µs). These graph medians use seven rounds of eight replays with three calls per graph. Switching to either of the other tested paths would have widened the gap. A useful follow-up is comparing tile sizes within the grouped kernel. For this shape FlyDSL uses 16×32×32 tiles (M×N×K), while vLLM selects 16×64×128. The timings alone cannot isolate the effect of that choice.

### Smaller course workloads

H=512, I=384, E=32, top-2 except for the wide row, which uses H=1024, I=768, E=64, top-4. Times are in µs with five rounds of eight iterations and three calls per graph. [Raw course samples](gfx1152-vllm-035-course.json)

| Tokens | Routing | FlyDSL graph | Triton graph | Graph winner | FlyDSL direct | Triton direct |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 1 | balanced | 64.8 | 78.3 | FlyDSL 1.21× | 204.9 | 164.1 |
| 8 | balanced | 582.0 | 294.5 | Triton 1.98× | 662.7 | 317.4 |
| 64 | balanced | 1,028.5 | 626.3 | Triton 1.64× | 1,060.4 | 752.5 |
| 256 | balanced | 1,138.9 | 821.9 | Triton 1.39× | 1,071.4 | 748.2 |
| 256 | skewed | 1,208.2 | 890.9 | Triton 1.36× | 1,198.8 | 860.9 |
| 1 | wide | 318.0 | 334.3 | FlyDSL 1.05× | 339.1 | 346.5 |

### Reproduce the paired sweeps

In the official `vllm/vllm-openai-rocm:v0.35.0` image, expose the GPU and make the project and FlyDSL 0.4.1 available to Python 3.14. From the repository root run these Bash commands. The override below reproduces this specific 860M compatibility test.

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
bench=lessons/01-gpu-programming/15-bf16-moe/benchmark.py
common=(--vllm --only adaptive vllm-triton --seed 15 --rounds 5)
cases=()
for t in 1 2 4 8 16 32 64 128 256 512 1024 2048; do
    cases+=(--case "$t,2048,256,512,8,balanced")
done
for t in 16 256 2048; do
    cases+=(--case "$t,2048,256,512,8,skewed")
done
python "$bench" "${common[@]}" --nodes 2 --iterations 3 "${cases[@]}" > qwen.json
python "$bench" "${common[@]}" --nodes 3 --iterations 8 \
    --case 1,512,32,384,2,balanced --case 8,512,32,384,2,balanced \
    --case 64,512,32,384,2,balanced --case 256,512,32,384,2,balanced \
    --case 256,512,32,384,2,skewed --case 1,1024,64,768,4,balanced > course.json
python "$bench" --vllm --only adaptive decode direct-wmma vllm-triton \
    --case 1,2048,256,512,8,balanced --rounds 7 --nodes 3 --iterations 8 > paths.json
python "$bench" --vllm --only adaptive vllm-triton --nodes 2 --rounds 11 --iterations 5 \
    --case 1024,2048,256,512,8,balanced --case 512,2048,256,512,8,balanced > recheck.json
```

## Seven-lesson comparison

These synthetic runs use the current five-input interface on Radeon 860M Graphics (gfx1152), FlyDSL 0.4.1 and PyTorch 2.13.0+rocm10.1.0. Each row uses identical BF16 inputs and fixed assignments across implementations. GPU events measure the expert call through the final BF16 token sum, including any worklist construction. The upstream router, compilation and scratch allocation sit outside the timing window.

Each number is the median in **microseconds per call** over five shuffled rounds of eight graph replays with three calls per graph. The harness checks the Torch result before timing and replays each graph with changed IDs, including invalid slots. [Download graph and direct-launch samples](gfx1152-course.json).

The first four cases use H=512, E=32, I=384 and top-2. The wide case uses H=1024, E=64, I=768 and top-4. Lesson 02 uses forced grouped execution here to isolate the effect of fusion.

| Tokens and routing | 00 Naive | 01 Grouped | 02 Fused | 03 Decode | 04 Prefill | 05 Schedule | 06 Adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 balanced | 69.1 | 96.3 | 92.6 | 73.6 | 88.9 | 89.9 | 74.3 |
| 8 balanced | 3,984.1 | 702.5 | 679.6 | 3,040.0 | 644.7 | 608.6 | 627.6 |
| 256 balanced | 52,307.8 | 1,327.4 | 1,228.2 | 25,722.2 | 1,224.1 | 1,217.8 | 1,212.7 |
| 256 skewed | 25,581.4 | 1,624.3 | 1,455.6 | 16,475.4 | 1,562.4 | 1,556.2 | 1,554.4 |
| 1 wide | 3,112.4 | 724.9 | 718.7 | 332.6 | 674.3 | 613.9 | 344.8 |

### What changes the result?

- **Decode.** For one narrow token, GEMV costs 73.6 µs compared with 92.6 µs for fused grouped execution. Worklist setup is expensive at this size. For the wide token, adjacent-lane GEMV takes 332.6 µs versus 749.2 µs for lesson 02’s direct WMMA.
- **Prefill.** At 256 balanced tokens, grouping is 39.4× as fast as the scalar path. Fusing the epilogues and enabling prefetch bring the time to 1228.2 and 1224.1 µs respectively. Forcing one GEMV per route repeatedly reads weights.
- **Scheduling.** At 256 skewed tokens, switching from row-major traversal to groups of four row tiles changes 1562.4 to 1556.2 µs. The order changes possible cache reuse, while the number of padded rows stays fixed. Small differences can reflect timing noise.
- **Dispatch.** Lesson 02’s original automatic rule chooses GEMV for eight tokens and takes 3,100.1 µs. Lesson 06 selects grouped WMMA and takes 627.6 µs (4.9× speedup). The four-route cap and width cutoff are heuristics informed by these cases. The sweep does not establish a universal crossover or a speedup over vLLM.

### Reproduce the measurements

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/benchmark.py \
  --only direct-wmma naive grouped fused-grouped fused-auto decode prefill schedule adaptive \
  --case 1,512,32,384,2,balanced --case 8,512,32,384,2,balanced \
  --case 256,512,32,384,2,balanced --case 256,512,32,384,2,skewed \
  --case 1,1024,64,768,4,balanced --rounds 5 --iterations 8 --nodes 3
```

[Back to BF16 MoE](../README.md)

## Archived BF16 MoE measurements on gfx1151

These archived measurements use the pre-alignment lesson from commit `9779887`. Its weight tensors had the contraction dimension first within each expert, and its epilogues used different intermediate rounding. The current benchmark uses the [shared vLLM BF16 contract](../README.md).

Measured on the Radeon 8060S with FlyDSL 0.4.1, ROCm SDK 10.1.0 and PyTorch 2.13.0+rocm10.1.0. The harness warms and checks each implementation, captures six MoE invocations per graph, and shuffles the timing order in each round. The graph check changes expert IDs in place and includes a replay with invalid routes. GPU events measure complete invocations including GPU worklist construction. Direct launches also include the gaps between Python enqueues on the measured stream.

The per-expert Torch control uses BF16 GEMMs with FP32 output and the lesson's rounding points. It builds the fixed expert index plan before timing. Weight initialization, compilation, reference checks, and FlyDSL scratch allocation take place before timing.

## Decode and prefill

All rows use H=512, I=384, E=32 and top-2. Padding describes the fraction of unused rows in the default 16-row grouped tiles. Values are median graph-replay microseconds per MoE invocation.

| Tokens | Routing | Mean routes per active expert | Padding | Torch per expert | Naive | Grouped WMMA | Fused grouped | Fused auto |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | balanced | 1 | 94% | 60.57 | 48.16 | 28.44 | 26.52 | **13.26** |
| 8 | balanced | 1 | 94% | 382.23 | 48.63 | 43.71 | 41.52 | **29.18** |
| 64 | balanced | 4 | 75% | 959.46 | 174.75 | 146.46 | 137.64 | 141.09 |
| 256 | balanced | 16 | 0% | 1014.81 | 540.66 | 171.81 | 152.38 | 151.84 |
| 256 | skewed | 16 | 43% | 1023.37 | 432.27 | 180.93 | 164.78 | 164.59 |

At one token, eight K lanes per output column gave 13.31 µs versus 16.38 µs for direct WMMA. At eight tokens, two K lanes gave 29.11 µs versus 33.30 µs for direct WMMA. At 64 tokens, direct WMMA took 244.53 µs. The grouped layout reads an expert's weight tile once for several routes and amortizes its worklist.

The matched 256-token balanced case drops from 171.81 to 152.38 µs when SwiGLU and the routing weight move into the projection epilogues. The atomic variant took 149.15 µs while shrinking the down scratch by top-k. The slot reduction remains the default for its fixed summation order. Prefetch and wider tiles helped some small cases. The default 16×32×32 geometry held up on both 256-token cases. The skewed case showed similar times with and without expert-local M traversal at the default geometry. [Raw samples and direct-launch timings](gfx1151-sweep.json)

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/benchmark.py \
  --tune --rounds 5 --iterations 12 --seed 31 > /tmp/moe-sweep.json
```

## Wider projections

The H=1024, I=768, E=64, top-4 sweep changes the decode choice. With one token, direct WMMA took 36.11 µs, versus 47.40 µs for GEMV with two K lanes and 92.99 µs with eight. On a fresh seed the released automatic path took 36.02 µs and direct WMMA took 36.08 µs. At eight tokens the two paths measured 691.59 and 688.96 µs, with grouped WMMA at 702.20 µs. The width cutoff is a shape heuristic based on these measured regimes.

At 128 balanced tokens, fused grouped WMMA took 1.40 ms versus 10.53 ms for the naive path. At 192 skewed tokens it took 1.42 ms versus 4.02 ms. Prefetch with a 64-column tile reached 1.37 and 1.39 ms on those cases. [Wide sweep before selecting the width cutoff](gfx1151-wide-sweep.json) · [Wide decode verification using the final dispatch](gfx1151-wide-decode-verification.json)

## Individual GPU phases

Profiled 12 direct invocations at T=256, H=512, I=384, E=32 and balanced top-2. Values are median GPU kernel durations in microseconds under the profiler. The worklist column sums its four kernels per invocation. The atomic path also spent 1.80 µs clearing the FP32 output scratch.

| Variant | Worklist | Gate/up | Separate activation | Down | Finalize |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grouped WMMA | 5.32 | 97.94 | 5.26 | 52.22 | 4.20 |
| Fused grouped | 5.68 | 91.60 | — | 48.86 | 3.48 |
| Fused atomic | 5.98 | 82.78 | — | 47.50 | 2.56 |

The trace shows seven kernels for fused group-and-reduce and eight for the separate activation path. Use the graph-replay table to compare end-to-end times. [Per-phase samples](gfx1151-phase-profile.json)

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/benchmark.py \
  --case 256,512,32,384,2,balanced --only grouped fused-grouped fused-atomic \
  --rounds 2 --iterations 12 --trace /tmp/moe-traces > /tmp/moe-phase-profile.json
```

## vLLM Triton comparison

Both backends ran in `vllm/vllm-openai-rocm:v0.32.0` with FlyDSL 0.4.1 and the image's PyTorch 2.13.0+git733fca1. vLLM used its default Triton MoE configuration. Weight transposition was done before timing. The vLLM callback includes a copy from its returned tensor to the shared output buffer. It was checked using a looser tolerance for its different intermediate rounding.

| Tokens | Routing | FlyDSL fused auto, graph µs | vLLM Triton, graph µs | FlyDSL fused auto, direct µs | vLLM Triton, direct µs |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | balanced | 13.40 | 20.41 | 219.65 | 150.78 |
| 8 | balanced | 29.56 | 67.45 | 225.03 | 169.47 |
| 64 | balanced | 166.87 | 255.80 | 379.31 | 283.38 |
| 256 | balanced | 157.19 | 292.17 | 379.91 | 316.09 |
| 256 | skewed | 167.50 | 271.74 | 378.19 | 296.98 |

The FlyDSL timings include its Python validation and launch overhead in direct mode. The same runs show lower FlyDSL latency during graph replay. [Raw samples](gfx1151-vllm-triton.json)

Run the following command in the image with FlyDSL 0.4.1 on the import path.

```bash
python lessons/01-gpu-programming/15-bf16-moe/benchmark.py --vllm \
  --only naive grouped fused-grouped fused-auto vllm-triton \
  --rounds 5 --iterations 16 --seed 43 > /tmp/moe-vllm-triton.json
```
