# Inference timings for three tuned MXFP4 GEMMs on gfx1151

All three columns time a warmed GPU graph from a device-resident BF16 activation to the final BF16 output. Lesson 05 reads the checkpoint layout directly. Lesson 06 and AITER each reuse a prepared copy of the same checkpoint weights and scales. Weight preparation took place before capturing the forward graphs.

## Forward time

Median milliseconds per call. Bold marks the lowest median on each projection. Down has `(N,K)=(5120,17408)`, combined gate/up has `(34816,5120)`.

| M | Down 05 | Down 06 | Down AITER | Gate/up 05 | Gate/up 06 | Gate/up AITER |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.432 | **0.242** | 0.303 | 0.703 | **0.419** | 0.475 |
| 16 | 0.421 | **0.264** | 0.397 | 0.834 | **0.416** | 0.462 |
| 32 | 0.432 | **0.302** | 0.351 | 0.687 | 0.638 | **0.546** |
| 64 | 0.492 | **0.411** | 0.806 | 0.978 | **0.821** | 0.956 |
| 128 | 0.818 | **0.775** | 0.819 | 1.532 | **1.503** | 1.527 |
| 256 | 1.334 | **1.303** | 1.594 | 2.682 | **2.676** | 2.893 |
| 512 | 2.712 | **2.671** | 3.341 | 5.383 | **5.307** | 5.663 |
| 513 | 3.854 | **3.650** | 3.849 | **6.860** | 6.988 | 7.455 |
| 768 | **3.796** | 3.924 | 4.966 | 8.072 | **7.982** | 9.189 |
| 1,024 | 5.173 | **5.120** | 6.010 | 10.921 | **10.703** | 11.460 |
| 2,048 | 10.508 | **10.380** | 12.478 | 21.562 | **21.174** | 22.918 |

Lesson 05 had the lowest median on 2 shapes, lesson 06 on 19, and AITER on 1. Of lesson 06’s 19 wins, ten led the runner-up by more than 2% and won on all three seeds. Lesson 05 led on down M=768 and gate/up M=513. AITER led on gate/up M=32.

## One-time weight preparation

Milliseconds per layer for these checkpoint tensors. The one-time GPU work is measured directly with events around the eager preparation helper. The table shows medians of 15 shuffled measurements after warmup. These device timings exclude checkpoint I/O and transfers. Lesson 05 uses the checkpoint tensors as loaded.

| Projection | Lesson 05 | Lesson 06 | AITER PR |
| --- | ---: | ---: | ---: |
| Down | 0 | 2.016 | 9.118 |
| Gate/up | 0 | 6.180 | 24.968 |

For a layer reused across R forward calls of the same shape, the average GPU time per call is approximately `forward_ms + prepare_ms / R`. At M=1, the measured lesson 06 repack pays for itself against lesson 05 after about 11 down calls or 22 gate/up calls of the same shape.

## Measurement conditions

- Both projections use layer-zero Quark weights, verified against the archived checkpoint hashes. All implementations ran in the same process on an AMD Radeon 8060S Graphics with 40 CUs, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, and FlyDSL 0.5.3. [Checkpoint](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4/tree/93245f7c00f1a8964b66a97c6e02e2fd09080be4)
- Lesson 05 used its exact per-shape selection from its 0.5.3 sweep. Lesson 06 used the exact selection from its pinned 0.4.1 sweep through its default launcher. The head-to-head run used the PR’s 0.5.3 runtime on all paths. Compiler-version changes can affect the ranking of other possible configurations. AITER used its shipped public dispatcher, with exact tuned entries at down M=1, 32, 128 and 512, and at every tested gate/up M except 513 and 768. The remaining shapes used its standard heuristic. [Lesson 05 schedules](lesson05-vs-aiter-full-graph-gfx1151.md) · [Lesson 06 schedules](lesson06-tuned-gfx1151.md) · [AITER PR at the measured revision](https://github.com/ROCm/aiter/blob/fefed2a4dc1e533cdea5e3cc7ad6e1fc2c4c7c33/aiter/ops/flydsl/gemm_mxfp4_w4a16.py)
- Each seed (6201–6203) supplied a fresh shared activation. For each shape and seed, nine shuffled batches each averaged three replays per implementation. One replay performs one public forward, including its captured split-K workspace initialization when applicable. Events inside the graph exclude host dispatch, compilation and capture. The table gives the median of the three seed medians. The scope is W4A16 GEMM with BF16 input and output. Model-level activation quantize/dequantize, bias, gating and other model operations are outside this measurement.
- Each route passed comparison to an independent FP32 reference rounded to BF16, with output guards and changed/restored weight and scale replay checks. [Raw samples and all three configs](tuned-inference-gfx1151.json) · [Timing harness](../compare_tuned_inference.py)

## Reproduce

Use the archived checkpoint byte files in `$weights`, the pinned AITER PR checkout in `$aiter`, and a FlyDSL 0.5.3 overlay in `$flydsl053`.

```bash
exp=experiments/mxfp4-w4a16-optimization
pixi run --locked env AITER_TRITON_ONLY=1 \
  PYTHONPATH="$flydsl053:$aiter:$aiter/aiter/jit/utils" \
  python "$exp/compare_tuned_inference.py" --weights "$weights" \
  --output "$exp/results/tuned-inference-gfx1151.json"
```
