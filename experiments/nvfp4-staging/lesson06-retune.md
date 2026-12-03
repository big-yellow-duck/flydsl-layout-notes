# NVFP4 lesson 06 against tuned lesson 05 on Radeon 8060S

With the weights prepared once, the installed fixed-scale lesson 06 reduced latency by more than 2% on both held-out seeds at **19 of 19** tested shapes. The largest paired reduction was down M=1 (41.3%). The smallest was gate M=128 (+10.3%). These are full fused BF16-output graph measurements on the two layer 0 Qwen projections for which lesson 04 dispatches fused. Down has N=5120, K=17408. Gate has N=17408, K=5120.

## Inference and checkpoint-to-output latency

All times are milliseconds. Each latency is the mean of the two run medians. The percentages give the median paired latency reductions against 05 separately for seeds 1033 and 1039. Positive favors 06. **05** uses its installed checkpoint-native settings. **Old 06** uses the original channel-pair repack and its installed schedule. **06 at 05 schedule** and **tuned 06** share the same tiled weights and fixed-scale lookup table. **Prepare + 06** starts with the original checkpoint tensors and rebuilds everything on every replay. The final column estimates how many forwards at that M recover one preparation, using preparation time divided by the observed difference in forward latency, rounded up.

| Projection | M | 05 | Old 06 | 06 at 05 schedule | Tuned 06 | Reduction vs 05 by seed | Prepare + 06 | Forwards to recover prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| down | 1 | 0.437 | 0.585 | 0.259 | **0.259** | +41.2% / +41.5% | 0.996 | 4 |
| down | 2 | 0.408 | 0.574 | 0.268 | **0.265** | +37.4% / +33.4% | 1.053 | 5 |
| down | 4 | 0.414 | 0.573 | 0.267 | **0.265** | +38.8% / +34.6% | 1.058 | 5 |
| down | 8 | 0.413 | 0.576 | 0.268 | **0.264** | +37.9% / +34.7% | 1.043 | 5 |
| down | 16 | 0.420 | 0.579 | 0.276 | **0.263** | +38.1% / +37.0% | 1.065 | 5 |
| down | 32 | 0.457 | 0.680 | 0.289 | **0.274** | +40.1% / +39.7% | 1.077 | 4 |
| down | 64 | 0.560 | 0.685 | 0.432 | **0.401** | +28.0% / +29.3% | 1.190 | 5 |
| down | 128 | 0.792 | 1.309 | 0.661 | **0.629** | +19.8% / +20.4% | 1.393 | 5 |
| down | 256 | 1.414 | 1.597 | 1.251 | **1.241** | +12.8% / +11.9% | 1.998 | 4 |
| down | 512 | 2.829 | 3.737 | 2.485 | **2.417** | +15.0% / +13.9% | 3.203 | 2 |
| gate | 1 | 0.404 | 0.551 | 0.286 | **0.270** | +37.6% / +29.0% | 1.025 | 6 |
| gate | 2 | 0.397 | 0.567 | 0.280 | **0.269** | +35.9% / +27.0% | 1.033 | 6 |
| gate | 4 | 0.409 | 0.568 | 0.282 | **0.270** | +37.5% / +29.8% | 1.044 | 5 |
| gate | 8 | 0.405 | 0.560 | 0.283 | **0.270** | +37.1% / +27.3% | 1.034 | 6 |
| gate | 16 | 0.410 | 0.571 | 0.285 | **0.272** | +36.8% / +31.0% | 1.047 | 5 |
| gate | 32 | 0.435 | 0.604 | 0.321 | **0.305** | +30.4% / +30.1% | 1.152 | 6 |
| gate | 64 | 0.596 | 0.654 | 0.500 | **0.394** | +33.4% / +33.0% | 1.157 | 4 |
| gate | 128 | 0.795 | 1.154 | 0.779 | **0.714** | +10.8% / +9.9% | 1.490 | 9 |
| gate | 256 | 1.475 | 1.758 | 1.301 | **1.291** | +13.6% / +11.7% | 2.081 | 4 |

## What changed at load time

The original channel-pair layout makes eight output channels contiguous at one K position. Across 633 screened schedules, even the fastest observed candidate per bucket beat 05 in only 2 of 13 buckets in the short screen. The fixed-scale layout keeps one channel's 16 weights and its scale together within a 64-channel × K64 tile. A 64-bit load supplies the group's eight weight bytes. The scale byte selects one of 256 precomputed 16-byte rows. Each row holds the eight possible BF16 magnitudes after both scales have been applied. The kernel restores nibble signs, writes the selected B layout to LDS, and executes WMMA. The same prepared tensors serve every M. The same-schedule column measures the combined effect of layout and lookup. The last scheduling step changes only the launch settings.

One-time preparation took **0.686 ms for down** and **0.684 ms for gate** (median of nine GPU event measurements after warm-up). Each projection stores 44,564,480 weight bytes, 5,570,560 scale bytes, and a 4096-byte table. Inference retains four-bit weights in global memory and decodes BF16 fragments inside the fused kernel. Changing the bound tensor scale requires preparing the layer again.

## Installed schedules

The tuner measured 612 valid shape/configuration combinations in coarse search, 373 in refinement, and 115 in two-seed selection. Phases can revisit the same configuration. It varied the tile, K depth, wave geometry, split-K, unroll, A staging, cache modifiers and B layout. 12 of the 13 fixed-scale schedules differ from the corresponding lesson 05 schedule. All three B modes participated. The installed table contains 1 baseline, 11 padding, and 1 padding-plus-swizzle entries. M=2,4,8 on each projection share the M=16 entry and first appear during held-out verification.

| Projection | M bucket | Tile M × N × stage K | Waves M × N | Split-K | K unroll | A path | B LDS mode |
|---|---:|---|---|---:|---:|---|---|
| down | 1 | 16 × 64 × 64 | 1 × 2 | 2 | 2 | registers | padding_swizzle |
| down | 16 | 16 × 32 × 128 | 1 × 1 | 4 | 2 | registers | padding |
| down | 32 | 32 × 64 × 64 | 1 × 4 | 4 | 2 | registers | padding |
| down | 64 | 64 × 64 × 32 | 2 × 1 | 4 | 2 | registers | padding |
| down | 128 | 128 × 128 × 64 | 2 × 2 | 1 | 1 | LDS | padding |
| down | 256 | 256 × 128 × 64 | 4 × 2 | 1 | 1 | LDS | padding |
| down | 512 | 256 × 128 × 64 | 4 × 2 | 1 | 2 | LDS | padding |
| gate | 1 | 16 × 64 × 64 | 1 × 2 | 1 | 2 | registers | padding |
| gate | 16 | 16 × 64 × 64 | 1 × 2 | 1 | 2 | registers | padding |
| gate | 32 | 32 × 64 × 64 | 1 × 4 | 4 | 2 | registers | padding |
| gate | 64 | 64 × 64 × 32 | 1 × 2 | 1 | 2 | registers | baseline |
| gate | 128 | 128 × 256 × 64 | 2 × 4 | 1 | 1 | LDS | padding |
| gate | 256 | 256 × 64 × 64 | 2 × 2 | 1 | 1 | LDS | padding |

## Measurement and reproduction

Coarse search and refinement used the Qwen checkpoint before the table-index correction for scale bytes 128–255. The actual scale bytes are 65–126 for down and 72–126 for gate. Finalist selection and held-out verification ran on the corrected public implementation. The lesson checks all 4096 combinations of signed FP4 code and E4M3FN byte, including NaNs, with a negative tensor divisor. A channel-pair K16 candidate failed during diagnostic refinement at down M=32. Indexing its scale row directly by K stage restored agreement in all three B modes on that input. The historical archive records the rejection.

The benchmark checks the complete output against BF16 reference GEMM on the independently dequantized checkpoint, verifies the output guard, and flips and restores the input weight signs on graph replay. Installed time covers the whole graph from preallocated activation and weights to the final BF16 output, including any split-K reduction. The checkpoint-to-output graph also captures the tile copies, table construction and transient tensors. Device events inside each graph exclude compilation and host dispatch. The benchmark randomizes graph order per batch. Held-out verification uses eleven batches of five replays on each of two independent activation seeds. Selection uses two other seeds and retains the lesson 05 schedule on the new layout unless a candidate beats it on both seeds and by over 1% in their geometric mean. The 2% reporting margin is a practical comparison threshold.

Device `gfx1151`, FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385. Checkpoint subset SHA-256 `9f22182a8b3783d1915cc30fe2935e2021969f929384e387be1f92c0ff0db14f`. [Qwen checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615/model.safetensors) · [Fixed-scale search and held-out samples](lesson06-retune.json.gz) · [Channel-pair search](lesson06-channel-screen.json.gz) · [Tuner](tune_repacked.py)

From the repository root, supply the layer 0 safetensors subset and make `safetensors` available to the pinned environment. A new results path starts a new search. The install phase writes the selected fixed-scale settings to the lesson.

```bash
for phase in screen refine select install verify; do
  pixi run --locked python experiments/nvfp4-staging/tune_repacked.py \
    "$phase" "$checkpoint" --results /tmp/nvfp4-fixed-retune.json.gz || exit 1
done
```
