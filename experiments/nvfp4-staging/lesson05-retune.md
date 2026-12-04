# Retuning the fused NVFP4 LDS kernel on Radeon 8060S

The original tuning pass tested three B staging modes at the single tile and wave geometry selected by lesson 04. Lesson 05 had a lower measured median than fused 04 on 12 of the original 13 buckets. Its one loss was gate M=32 (0.737 vs 0.728 ms). The earlier 8-of-13 result counted wins against **both** lesson 04 and prepared lesson 06. [Original comparison](fused-lessons.md)

The new search varied geometry and layout together. It changed 13 of 13 installed configurations, including 13 schedule changes beyond the B layout. On held-out inputs, 19 of the 19 tested sizes reduced paired latency by more than 2% in **both** runs against fused 04. These are all powers of two for which lesson 04 selects fused matmul on the two Qwen projections.

The largest gain was gate M=32. Its latency fell from 0.835 to 0.430 ms, a 48.5% paired reduction on each seed. Against the previous lesson 05, the improvement ranged from 1.4% on down M=256 to 48.4% on gate M=32.

## Held-out GPU graph latency

Both kernels take the original layer 0 checkpoint rows and E4M3FN scale bytes, read the same FP32 divisor, and compute the full BF16 output. Down has N=5120 and K=17408. Gate has N=17408 and K=5120. The controls are the actual lesson 04 dispatcher on its fused branch and lesson 05 with its previously shipped configuration explicitly supplied. New 05 uses the normal launcher with its newly installed defaults.

Times are in ms, summarized by the median of the two run medians. The two percentages against 04 are the per-seed median paired reductions in latency. Positive values favor new 05. The final column summarizes the paired change against old 05 across both seeds. M=2, 4 and 8 on each projection validate the shared M=16 configuration without participating in tuning.

| Projection | M | Fused 04, ms | Previous 05, ms | New 05, ms | Reduction vs 04, seed 877 / 881 | Reduction vs previous 05 |
|---|---:|---:|---:|---:|---:|---:|
| down | 1 | 0.520 | 0.444 | 0.436 | +14.5% / +17.2% | +2.7% |
| down | 2 | 0.523 | 0.441 | 0.394 | +23.2% / +26.5% | +11.1% |
| down | 4 | 0.539 | 0.457 | 0.397 | +25.5% / +26.8% | +13.6% |
| down | 8 | 0.510 | 0.436 | 0.410 | +17.9% / +21.1% | +6.5% |
| down | 16 | 0.539 | 0.459 | 0.410 | +24.2% / +23.4% | +10.3% |
| down | 32 | 0.823 | 0.813 | 0.469 | +43.9% / +42.7% | +42.8% |
| down | 64 | 0.861 | 0.842 | 0.577 | +33.1% / +33.5% | +31.8% |
| down | 128 | 1.096 | 0.876 | 0.849 | +21.3% / +22.3% | +2.6% |
| down | 256 | 1.855 | 1.488 | 1.461 | +21.4% / +21.3% | +1.4% |
| down | 512 | 3.437 | 3.215 | 2.851 | +15.7% / +17.4% | +10.8% |
| gate | 1 | 0.567 | 0.455 | 0.425 | +25.9% / +24.3% | +6.3% |
| gate | 2 | 0.543 | 0.426 | 0.409 | +19.1% / +29.8% | +4.0% |
| gate | 4 | 0.562 | 0.441 | 0.408 | +31.0% / +24.9% | +8.9% |
| gate | 8 | 0.558 | 0.430 | 0.417 | +23.9% / +26.8% | +3.4% |
| gate | 16 | 0.578 | 0.455 | 0.413 | +30.4% / +26.6% | +9.7% |
| gate | 32 | 0.835 | 0.838 | 0.430 | +48.5% / +48.5% | +48.4% |
| gate | 64 | 0.903 | 0.899 | 0.623 | +31.3% / +31.5% | +30.8% |
| gate | 128 | 1.076 | 0.898 | 0.866 | +17.6% / +19.7% | +3.7% |
| gate | 256 | 1.953 | 1.818 | 1.490 | +23.3% / +23.5% | +18.0% |

## How much comes from the B layout?

On two additional seeds (887 and 907), run the fused 04 kernel at the **new 05 tile, waves, split-K, unroll, A path and cache settings**. Then run lesson 05 twice at that same geometry, first with baseline B rows and then with the installed B mode. Only the B layout changes between the two 05 columns. These measurements use 11 paired batches of five replays per seed. The final two columns use the geometric mean of the two per-seed median latency ratios. Across the 13 buckets, the selected layout reduced lesson 05 latency by 10.4–41.7% against its own unpadded path at the same geometry.

| Projection | M | Fused 04 at new geometry, ms | 05 baseline B, ms | 05 selected B, ms | Reduction vs matched 04 | Reduction vs baseline B |
|---|---:|---:|---:|---:|---:|---:|
| down | 1 | 0.518 | 0.516 | 0.435 | +15.9% | +15.9% |
| down | 16 | 0.500 | 0.499 | 0.418 | +16.9% | +16.7% |
| down | 32 | 0.637 | 0.640 | 0.465 | +27.2% | +27.3% |
| down | 64 | 0.937 | 0.957 | 0.558 | +41.0% | +41.7% |
| down | 128 | 1.199 | 1.221 | 0.774 | +35.8% | +35.8% |
| down | 256 | 2.195 | 2.170 | 1.319 | +39.7% | +39.3% |
| down | 512 | 4.377 | 4.355 | 2.700 | +37.9% | +38.0% |
| gate | 1 | 0.520 | 0.516 | 0.411 | +21.1% | +20.5% |
| gate | 16 | 0.504 | 0.496 | 0.419 | +16.8% | +15.3% |
| gate | 32 | 0.536 | 0.540 | 0.429 | +20.3% | +20.3% |
| gate | 64 | 0.665 | 0.668 | 0.599 | +10.3% | +10.4% |
| gate | 128 | 1.351 | 1.393 | 0.806 | +40.7% | +41.6% |
| gate | 256 | 1.835 | 1.816 | 1.441 | +21.2% | +20.4% |

## Selected schedules and LDS measurements

The tile dimensions are M×N×K-stage. The wave dimensions are M×N within a workgroup. The counter percentage is `100 × SQC_LDS_BANK_CONFLICT_sum / SQC_LDS_IDX_ACTIVE_sum`. Every profiled kernel had positive indexed LDS activity. Three separately marked dispatches were profiled per route and shape, outside the timing runs. Every installed configuration reported zero scratch bytes per thread. The scratch column reports private bytes per thread for new 05. [Selected configurations](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/05-lds-bank-conflicts/tuned-gfx1151.json) · [Counters and resources for all three routes](lesson05-retune-counters.csv)

| Projection | M bucket | Tile | Waves | K splits / unroll | A path | B LDS mode | LDS conflict ratio, 04 → new 05 | Scratch B/thread |
|---|---:|---|---|---|---|---|---:|---:|
| down | 1 | 16×64×64 | 1×2 | 2 / 2 | registers | padding_swizzle | 83.3% → 25.0% | 0 |
| down | 16 | 16×128×64 | 1×4 | 2 / 2 | registers | padding_swizzle | 83.3% → 25.0% | 0 |
| down | 32 | 32×64×64 | 1×2 | 2 / 2 | LDS | padding_swizzle | 72.2% → 15.4% | 0 |
| down | 64 | 64×128×64 | 2×2 | 2 / 2 | registers | padding | 72.2% → 0.0% | 0 |
| down | 128 | 128×128×64 | 2×2 | 1 / 1 | LDS | padding_swizzle | 55.6% → 9.1% | 0 |
| down | 256 | 256×128×64 | 4×2 | 1 / 1 | LDS | padding_swizzle | 55.8% → 5.0% | 0 |
| down | 512 | 256×128×64 | 4×2 | 1 / 1 | LDS | padding | 39.5% → 0.0% | 0 |
| gate | 1 | 16×128×64 | 1×4 | 4 / 2 | registers | padding | 83.3% → 0.0% | 0 |
| gate | 16 | 16×64×64 | 1×2 | 4 / 2 | registers | padding | 83.3% → 0.0% | 0 |
| gate | 32 | 32×64×64 | 1×4 | 4 / 2 | registers | padding_swizzle | 72.2% → 25.0% | 0 |
| gate | 64 | 64×128×64 | 1×4 | 2 / 2 | registers | padding | 72.2% → 0.0% | 0 |
| gate | 128 | 128×128×64 | 2×2 | 1 / 1 | LDS | padding | 55.6% → 0.0% | 0 |
| gate | 256 | 256×64×64 | 2×2 | 1 / 1 | LDS | padding_swizzle | 39.5% → 3.8% | 0 |

## Search and validation

1. **Screen.** Test 414 valid shape/configuration combinations over 13 buckets. Each geometry runs with baseline, padding and padded swizzle. The screen varies tile M and N, stage K, wave arrangement, K splits and A staging. Each group of at most six candidates shares a freshly measured fused 04 control.
2. **Refine.** Advance two distinct geometries per bucket. Vary K splits, unroll, K depth, N width, wave orientation, A staging, B cache control, traversal where applicable, and B layout. This measured 363 combinations, for **670 distinct shape/configuration combinations** across screening and refinement.
3. **Select.** Remeasure the four leaders from each stage alongside the incumbent and its baseline-layout variant, deduplicated (105 finalists across buckets). Each group is timed together against fused 04 on seeds 859 and 863. A replacement must beat the incumbent on both seeds and by over 1% on the geometric mean of paired latency ratios. Among qualifying candidates, select the lowest two-seed geometric mean relative to 04. The search is bounded by these candidates.
4. **Verify.** Freeze the schedule table, then measure the original checkpoint-to-output graph on seeds 877 and 881. Each seed uses 11 randomly ordered paired batches, five replays per batch, and GPU events inside the graph. Every candidate passes a full-output check against BF16 GEMM on independently decoded weights, a sign-flipped graph replay, restoration, and an output guard. JIT compilation, allocation and reference computation are outside the timing events.

FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, Radeon 8060S (`gfx1151`). Checkpoint subset SHA-256 `9f22182a8b3783d1915cc30fe2935e2021969f929384e387be1f92c0ff0db14f`. [Qwen checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615/model.safetensors) · [Raw configurations, per-batch samples and original schedule table](lesson05-retune.json.gz) · [Tuner](tune_lds.py)

## Reproduce

From the repository root, set `checkpoint` to the layer 0 safetensors file containing the down and gate projection tensors and make `safetensors` available in the pinned environment. To repeat the timing verification using the archived search and current defaults, copy the archive to a scratch path and remove the stored verification samples. Each phase resumes completed shapes.

```bash
exp=experiments/nvfp4-staging
python - "$exp/lesson05-retune.json.gz" /tmp/nvfp4-verify.json.gz <<'PYTHON'
import gzip, json, sys
with gzip.open(sys.argv[1], "rt") as f:
    data = json.load(f)
for case in data["cases"].values():
    case.pop("verify", None)
with gzip.open(sys.argv[2], "wt") as f:
    json.dump(data, f)
PYTHON
pixi run --locked python "$exp/tune_lds.py" verify "$checkpoint" --results /tmp/nvfp4-verify.json.gz
```

For a new search, use a fresh results path. The install phase writes the selected lesson 05 schedule table into the lesson directory.

```bash
python -c 'import gzip,json,sys; print(json.dumps(json.load(gzip.open(sys.argv[1]))["previous"]))' \
  "$exp/lesson05-retune.json.gz" > /tmp/nvfp4-previous.json
for phase in screen refine select install verify match; do
  pixi run --locked python "$exp/tune_lds.py" "$phase" "$checkpoint" \
    --initial-configs /tmp/nvfp4-previous.json --results /tmp/nvfp4-new-search.json.gz || break
done
# Profile in short runs per projection and group of M values.
for projection in down gate; do
  for rows in "1 2 4" "8 16 32" "64 128" "256 512"; do
    read -ra counts <<< "$rows"
    pixi run --locked rocprofv3 --selected-regions --kernel-rename --marker-trace \
      --output-format csv --output-directory "/tmp/nvfp4-counters/$projection-${counts[0]}" \
      --output-file retune --pmc 'SQC_LDS_BANK_CONFLICT_sum SQC_LDS_IDX_ACTIVE_sum SQ_INSTS_LDS_sum' \
      -- python "$exp/tune_lds.py" profile "$checkpoint" --results /tmp/nvfp4-new-search.json.gz \
      --projection "$projection" --rows "${counts[@]}"
  done
done
```
