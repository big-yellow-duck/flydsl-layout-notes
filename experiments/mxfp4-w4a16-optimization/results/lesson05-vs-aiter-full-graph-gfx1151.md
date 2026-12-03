# Lesson 05 and AITER PR #8835 on gfx1151

**From checkpoint weights to BF16 output, the tuned lesson beat AITER PR #8835 on all 22 shapes, by 2.06× to 40.12×.** This held on all three fresh activation seeds at each shape. At M=2,048 the lesson still led on both projections, taking 10.17 ms versus 20.99 ms on down and 20.86 ms versus 47.88 ms on gate/up.

**Reusing prepared weights changes the result.** With the repack paid once, AITER had the lower median on 10 shapes and the lesson on 12. AITER led on both projections at M = 1, 16 and 32. The lesson led on both at M = 256, 512, 768, 1,024 and 2,048. Down at M=513 was effectively tied (3.575 ms lesson, 3.568 ms AITER), and the ordering changed across seeds. Across shapes, the difference between the two measured AITER graphs was 8.6–9.0 ms on down and 25.0–25.7 ms on gate/up.

The tuner timed **486 lesson configurations**. It selected `padding` for 16 shapes, `padding_swizzle` for five and `baseline` for one. Keep padding as the general default and retain the three modes for per-shape tuning on this GPU. The following tables report held-out times for the selected schedules.

### Down projection

| M | Lesson (ms) | AITER full (ms) | Full-graph speedup | AITER reuse (ms) | Lesson tile M×N×K | Selected LDS mode |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 0.444 | 9.149 | 20.60× | 0.317 | 16×64×64 | `padding_swizzle` |
| 16 | 0.424 | 9.212 | 21.72× | 0.395 | 16×64×64 | `baseline` |
| 32 | 0.424 | 9.325 | 22.00× | 0.367 | 32×64×64 | `padding` |
| 64 | 0.477 | 9.600 | 20.12× | 0.699 | 64×64×64 | `padding` |
| 128 | 0.795 | 9.721 | 12.23× | 0.749 | 128×128×64 | `padding` |
| 256 | 1.272 | 10.338 | 8.13× | 1.553 | 256×128×64 | `padding` |
| 512 | 2.563 | 11.912 | 4.65× | 3.176 | 256×128×64 | `padding` |
| 513 | 3.575 | 12.290 | 3.44× | 3.568 | 256×128×32 | `padding_swizzle` |
| 768 | 3.725 | 13.553 | 3.64× | 4.939 | 256×128×32 | `padding_swizzle` |
| 1,024 | 5.080 | 14.645 | 2.88× | 5.925 | 256×128×64 | `padding` |
| 2,048 | 10.173 | 20.992 | 2.06× | 12.135 | 256×128×64 | `padding` |

### Gate/up projection

| M | Lesson (ms) | AITER full (ms) | Full-graph speedup | AITER reuse (ms) | Lesson tile M×N×K | Selected LDS mode |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 0.687 | 25.581 | 37.23× | 0.624 | 16×64×64 | `padding_swizzle` |
| 16 | 0.748 | 25.632 | 34.26× | 0.613 | 16×128×64 | `padding` |
| 32 | 0.643 | 25.816 | 40.12× | 0.535 | 32×64×64 | `padding` |
| 64 | 0.908 | 26.008 | 28.66× | 0.869 | 64×64×64 | `padding` |
| 128 | 1.525 | 26.565 | 17.42× | 1.484 | 128×128×64 | `padding` |
| 256 | 2.646 | 27.844 | 10.52× | 2.831 | 256×128×64 | `padding` |
| 512 | 5.316 | 30.802 | 5.79× | 5.539 | 256×128×64 | `padding` |
| 513 | 6.811 | 32.407 | 4.76× | 7.409 | 128×128×64 | `padding` |
| 768 | 7.933 | 34.327 | 4.33× | 8.947 | 256×128×64 | `padding` |
| 1,024 | 10.533 | 36.651 | 3.48× | 10.997 | 256×128×32 | `padding_swizzle` |
| 2,048 | 20.856 | 47.876 | 2.30× | 22.193 | 256×128×64 | `padding` |


## What each graph runs

Both operators start with the same device-resident BF16 activations, channel-first checkpoint E2M1 bytes and E8M0 scale bytes, and write a contiguous BF16 output. The down projection has `(N,K) = (5120,17408)`. Gate/up has `(34816,5120)` and concatenates layer zero’s gate and up weights in checkpoint order. The benchmark verifies the four input-file SHA-256 hashes. [Checkpoint revision](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4/tree/93245f7c00f1a8964b66a97c6e02e2fd09080be4)

| Graph | Work replayed for one output |
| --- | --- |
| Lesson 05 | The public launcher decodes the original weights and scales in the tuned matmul. |
| AITER full | `prepare_gemm_mxfp4_w4a16_weight` transposes and repacks the weight nibbles and transposes the scales. `flydsl_gemm_mxfp4_w4a16` consumes that result in the same graph. |
| AITER reuse | A separate graph runs the public matmul on weights prepared once before capture. This measures a request against a resident, prepacked model. |

The full-graph columns measure one invocation from original checkpoint bytes every time. Both include any GPU work the public launcher captures for split-K workspace setup. Timing starts and ends with GPU events inside each graph. Model loading, host-to-device transfer, compilation, graph capture and CPU dispatch are outside the interval. The operator boundary is the W4A16 matmul. A model-level activation quantize/dequantize, bias, gating and other transformer operations are outside this comparison. [PR implementation at the measured commit](https://github.com/ROCm/aiter/blob/fefed2a4dc1e533cdea5e3cc7ad6e1fc2c4c7c33/aiter/ops/flydsl/gemm_mxfp4_w4a16.py)

## Tuning and validation

- Both implementations ran in one process on the 40-CU AMD Radeon 8060S with FlyDSL 0.5.3, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. The comparison used the PR’s FlyDSL version for both sides. The lesson’s standalone checks also ran in the repository’s pinned 0.4.1 environment.
- For each shape, the search tried the three LDS modes across the lesson defaults, the archived per-shape lesson 04 candidates, and the PR-selected geometry wherever lesson 05 supports it. The lesson stages B through LDS. The PR uses its public dispatcher and can keep B in registers. The search selects the lowest median of five shuffled batches with two replays each using activation seed 4701. The search covers this finite set of recorded schedules. [Candidate schedules](lesson04-lds-gfx1151.json)
- On this 40-CU GPU, the PR had exact tuned down rows for M = 1, 32, 128 and 512 among the tested shapes. For gate/up it had exact rows at every tested M except 513 and 768. The remaining shapes used the PR’s built-in heuristic. [Down dispatch table](https://github.com/ROCm/aiter/blob/fefed2a4dc1e533cdea5e3cc7ad6e1fc2c4c7c33/aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16/GEMM-MXFP4-W4A16-N%3D5120-K%3D17408.json) · [Gate/up dispatch table](https://github.com/ROCm/aiter/blob/fefed2a4dc1e533cdea5e3cc7ad6e1fc2c4c7c33/aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16/GEMM-MXFP4-W4A16-N%3D34816-K%3D5120.json)
- The sweep ran in two passes, first M = 1, 16, 64, 128, 512 and 513, then M = 32, 256, 768, 1,024 and 2,048. For each shape, the chosen lesson schedule and both PR paths ran on three fresh BF16 activation tensors (seeds 4801–4803). After three warmup replays, each seed used seven shuffled batches of three replays per graph. Each replay produced one output. Table latencies are medians of the three per-seed medians. Speedup divides the AITER full latency by the lesson latency.
- The reference decodes the checkpoint independently, accumulates in FP32 and rounds the result to BF16. Each graph was checked with sign-flipped weights, doubled scales, and restored inputs and an output guard. A combined sign-and-scale perturbation also had to agree with the expected output to within 0.5% relative L2 error. For both full paths, these checks modify the original checkpoint buffers after capture.

## Use a winning schedule

The results JSON records all fields, including waves, K splits and cache modifiers. With the lesson’s `Config` and launcher in scope, load the schedule for the exact projection and shape. The following example uses the gate/up projection at 512 rows.

```python
import json
from pathlib import Path

results = Path("experiments/mxfp4-w4a16-optimization/results")
run = json.loads((results / "lesson05-vs-aiter-full-graph-gfx1151.json").read_text())
case = next(c for c in run["cases"] if c["shape"] == [512, 34816, 5120])
cfg = Config(**case["trials"][case["winner"]]["config"])
out = matmul_mxfp4_padded_lds(a, packed, scales, config=cfg)
```

## Reproduce

Use the checkpoint fetcher to populate `$weights` and check out AITER commit `fefed2a4dc1e533cdea5e3cc7ad6e1fc2c4c7c33` at `$aiter`. The command uses a FlyDSL 0.5.3 installation at `$flydsl053` ahead of the repository pin. [Checkpoint fetcher](../fetch_qwen38_quark_linears.py) · [Benchmark](../benchmark_lesson05_aiter.py) · [Winning configurations, candidate timings and held-out samples](lesson05-vs-aiter-full-graph-gfx1151.json)

```bash
exp=experiments/mxfp4-w4a16-optimization
pixi run --locked env AITER_TRITON_ONLY=1 \
  PYTHONPATH="$flydsl053:$aiter:$aiter/aiter/jit/utils" \
  python "$exp/benchmark_lesson05_aiter.py" --weights "$weights" \
  --output "$exp/results/lesson05-vs-aiter-full-graph-gfx1151.json"
```
