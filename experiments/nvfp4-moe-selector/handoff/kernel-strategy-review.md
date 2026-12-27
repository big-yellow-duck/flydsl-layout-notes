# Kernel strategy experiments for merged/unified variants (2026-12-25)

Environment: Radeon 8060S (`gfx1151`), FlyDSL 0.4.1, PyTorch
2.13.0+rocm10.1.0, CPython 3.14, 40 ms-equivalent interleaved wall-clock graph
batches (CUDA events remain unusable in this boot). All comparisons are paired
module-vs-module against the current production backend (`052bfa2f7e`); every
comparison also checks output against production on the original routing, and
stress checks below cover invalid/exhaustive/duplicate routings and NaN-filled
workspace buffers.

Artifacts in this directory:

- `candidate-merged-mixed.patch` — experimental merged MIXED/MEDIUM kernel
  package (prototype, not yet promoted to vLLM).
- `direct-adaptive.patch` — experimental DIRECT/STRIPS adaptive block-order
  package (prototype).
- `exp6-sweep.jsonl` — first full fixed-threshold (`routes >= 5*E`) sweep.
- `exp7-validation.jsonl` — final threshold (`routes > 5*E`) validation,
  including uniform, biased, boundary, and recorded-routing cases.
- `direct-width-and-global-thresholds.jsonl` — DIRECT→STRIPS width and global
  threshold screens.
- `direct-adaptive-full.jsonl` — full tiny-token adaptive-order validation.
- `gemma-medium-and-batched.jsonl` — Gemma4 MEDIUM range and BATCHED persistent
  grid screens.
- `stride-8-32.log` — stride 8/32 spot checks against stride 16.

## 1. Merged MIXED/MEDIUM variant with persistent dot-gate grid

### Strategy

Production `MEDIUM` and `MIXED` already share `_wave_impl` in `grouped.py`, but
`MEDIUM` keeps one 48-row descriptor list and avoids the split dot gate, while
`MIXED` splits ≤4-route experts into a `light` descriptor list and launches
`_launch_dot_gate_impl` with a worst-case grid of
`min(routes, experts) * columns` workgroups. At high token counts almost all
experts exceed four routes, so that grid is >95% empty workgroups and causes
the `MEDIUM → MIXED` merge loss.

The experimental package does three things:

1. Adds an explicit `TILE_STRIDE: fx.Constexpr` to `_dot_impl` /
   `_launch_dot_gate_impl`. When positive, each dot workgroup loops
   `for work in range(tile, total[0], TILE_STRIDE)` over light descriptors and
   launches only `TILE_STRIDE * columns` workgroups. `TILE_STRIDE=0` preserves
   the original single-descriptor grid and compiles to the old path.
2. Routes the old `MEDIUM` token range into `MIXED` by setting the tuned
   presets' limits to `(d0, d1, b1, m_upper, m_upper)`. The `MEDIUM` enum and
   fallback path remain intact, but no tuned shape selects `MEDIUM`; fallback
   configs remain unchanged (verified with the same assertions as vLLM's shape
   selection test).
3. Uses `TILE_STRIDE=16` for `MIXED` only when
   `tokens * top_k > 5 * experts` (average >5 routes per expert). Below that
   threshold the original full-capacity grid is kept, avoiding serialization
   when most experts are still in the light list.

### Why the ratio threshold is required

A fixed `TILE_STRIDE=16` on all `MIXED` cases improves high-MIXED ranges but
badly serializes low-token MIXED ranges where hundreds of experts are still
≤4-route light descriptors:

| Case | Saved by fixed stride 16 | Comment |
| --- | ---: | --- |
| Qwen4 M=129 MIXED | −1.57% | 4.0 routes/expert; protected by ratio gate |
| Qwen4 M=256 MIXED | +1.53% | 8 routes/expert |
| Qwen4 M=512 MIXED | +1.25% | 16 routes/expert |
| Qwen3 M=128 MIXED | +0.49% | 8 routes/expert |
| Qwen3 M=224 MIXED | +2.16% | 14 routes/expert |
| Qwen3.8 M=64 MIXED | −2.37% | 1.25 routes/expert |
| Qwen3.8 M=96 MIXED | −3.36% | 1.9 routes/expert |
| Qwen3.8 M=128 MIXED | −3.68% | 2.5 routes/expert |
| Qwen3.8 M=224 MIXED | −1.89% | 4.4 routes/expert |
| Qwen3.8 M=256 MIXED | +0.91% | 5 routes/expert; boundary excluded in final strict `>5E` rule |
| Gemma4 M=80 MIXED | −1.07% (24 rounds) | 5 routes/expert; boundary excluded by strict `>5E` |
| Gemma4 M=96 MIXED | −0.72% | 6 routes/expert |

Using `routes >= 5*E` left boundary regressions at Gemma4 M=80 and Qwen3.8
M=256; strict `routes > 5*E` keeps those cases on the original grid while
still enabling persistent stride for all old MEDIUM ranges and high-MIXED
points.

### Final candidate validation (strict `routes > 5*E`)

Uniform-routing paired results vs production (12–24 rounds; positive = faster):

| Model | MIXED / MEDIUM cases sampled | Result |
| --- | --- | --- |
| Qwen4 | 160 (boundary), 192, 256, 512, 513, 600, 632 | boundary −0.11%; MIXED 192 +0.80%, 256 +1.59%, 512 +1.42%; MEDIUM 513 −0.40%, 600 −0.10%, 632 −0.23% |
| Qwen3 | 128, 256, 257, 288, 319 | MIXED +1.19%/+1.22%; MEDIUM −0.65%/−0.27%/−0.13 to −0.60% (repeated runs) |
| Qwen3.8 | 256 (boundary), 257, 512, 768, 1023 | boundary −0.13%; MEDIUM +0.56%, +0.04%, −0.19%, +0.36%; earlier sweep also covered 288/320/384/640/896/1023 worst −0.34% |
| Inkling | 80 (boundary), 96, 97, 128, 224, 384, 448 | boundary +0.02%; MIXED 96 +0.17%; MEDIUM 97 +0.91%, 128 −0.22%, 224 −0.34%, 384 −0.07%, 448 +0.93% |
| Gemma4 | 80 (boundary), 96, 97, 112, 128, 144, 160, 176, 192, 224, 255 | boundary +0.18%; MIXED 96 −0.72%; MEDIUM 112 +0.97%, 144 −0.85%, 160 −0.63 to −0.89%, 176 −0.75%, 192 −0.59%, 224 −0.27%, 255 −0.20% |

The worst sampled uniform regression is Gemma4 M=160 at **−0.89%** (repeated
runs −0.50% to −0.89%, 0–2/16 wins); all other shapes stayed within −0.65%.
Gemma4 MEDIUM is therefore within the 1% bar but with a thin margin.

Biased-routing and recorded-routing validation (positive = faster):

| Tag | Model / M | Saved | Wins |
| --- | --- | ---: | ---: |
| biased | Qwen4 256 | +1.04% | 12/12 |
| biased | Qwen4 600 | +0.75% | 11/12 |
| biased | Qwen3 128 | +0.99% | 11/12 |
| biased | Qwen3 288 | +3.36% | 12/12 |
| biased | Qwen3.8 257 | +0.72% | 12/12 |
| biased | Qwen3.8 512 | +0.60% | 11/12 |
| biased | Inkling 160 | +0.18% | 7/12 |
| biased | Inkling 224 | +0.41% | 8/12 |
| biased | Gemma4 128 | +1.20% | 12/12 |
| biased | Gemma4 160 | +0.78% | 11/12 |
| recorded p50 | Qwen4 632 | +2.66% | 16/16 |
| recorded p95 | Qwen4 632 | +3.75% | 16/16 |

Correctness/stress: 17 representative cases (Qwen4 160/256/513/639, Qwen3
128/319, Qwen3.8 256/257/512, Inkling 80/97/448, Gemma4 80/97/255, plus BATCHED
Qwen4 16 and LONG Qwen4 4096) passed all-invalid, all-zero, packed, duplicate
and original routing states with finite outputs, zero output on all-invalid
input, exact valid-route counts, and agreement with production within
`rtol=0.018, atol=0.008`. The merged package also passes the vLLM shape
selection assertions in isolation (fallback shape behavior unchanged).

### Stride tuning and BATCHED screen

Stride 8/16/32 spot checks were within measurement noise of each other
(e.g., Qwen3 M=128: 8 +2.19%, 16 +1.19–+0.49%, 32 +0.38%; Gemma4 M=160:
8 −0.83%, 16 −0.59 to −0.89%, 32 −0.75%). Stride 16 was retained as the
central value. Applying the same cap to `BATCHED` was rejected: even stride 32
lost −6.6%/−4.1% on Qwen4 M=128/Qwen3.8 M=32, and stride 16 lost 1.8–6.6%
across the BATCHED screen.

### Impact and limitation

The merge eliminates tuned-shape MEDIUM selection without a >1% sampled
regression, and gives local wins on Qwen4/Qwen3 MIXED (+0.8–1.6%) plus Qwen4
recorded medium calls (+2.7/+3.8%). Because most low-roof cases in the 70-case
primary grid are LONG, the mean roof estimate moves only about +0.05 percentage
points (rough estimate ~74.52%); it is not the ~12–22% latency reduction needed
for the 85–95% roof target. Gemma4 MEDIUM's −0.89% margin and the remaining dead
`MEDIUM` branches/lesson sync are follow-ups if this prototype is promoted.

## 2. Unified DIRECT/STRIPS adaptive block order

### Width screen (DIRECT→STRIPS with a single strip width)

`STRIPS` and `DIRECT` use the same `_dot_impl` math; only the block-index
mapping differs. Sweeping the strip width on the merged tiny-token range shows
no single width beats the other schedule by ≤1% everywhere:

| Width | Direct-range worst (median) | Strip-range worst (median) |
| --- | ---: | ---: |
| 32 (prior screen) | −3.24% (−0.90%) | — |
| 64 (current STRIPS) | −1.96% (−1.03%) | baseline |
| 128 | −1.32% (−1.12%) | −0.15% (+0.49%) |
| 256 | −0.96% (−0.20%) | −3.06% (+0.87%) |
| 512 | −0.15% Qwen4 only | −1.51% Qwen4 M=8 |

### Adaptive block order in one dot variant

Adding a compile-time token cutoff to the existing `STRIPS` launch (route-major
block order when `R <= cutoff * TOP_K`, strip order otherwise, cutoff derived
from the existing `limits[0]` direct limit stored as a plan flag — no new
`ShapeConfig` field) matches production exactly across the full tiny-token
grid:

| Model | Tokens tested | Worst | Median |
| --- | --- | ---: | ---: |
| Qwen4 | 1, 2, 3, 4, 8, 12 | −0.08% | −0.01% |
| Qwen3 | 1, 2, 3, 4, 8, 12 | −0.05% | −0.01% |
| Qwen3.8 | 1, 2, 3, 4, 8, 12 | −0.00% | +0.05% |
| Inkling | 1, 2, 3, 4, 8 | −0.06% | 0.00% |
| Gemma4 | 1, 2, 3, 4, 8, 12 | −0.10% | 0.00% |

Overall worst **−0.10%**, median **+0.01%** over 29 cases, all 16-round paired
comparisons and output checks passing. A single global cutoff does not work:
cutoff 2 regresses Qwen3.8 M=3 by −1.99%; cutoff 3 regresses biased Inkling
M=3 by −6.46% (uniform +0.73%). The per-shape cutoff is already present in
`limits[0]`, so the adaptive merge can remove one selected variant without a
new tuning knob and without the width-sweep losses.
