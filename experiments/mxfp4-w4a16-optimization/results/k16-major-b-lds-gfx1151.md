# K16-major B LDS for repacked MXFP4 on gfx1151

The row layout stores each channel's full K stage contiguously. The candidate stores one contiguous K16 fragment per channel inside each K16 plane. Both keep the same channel permutation and preserve gfx1151 WMMA's duplicate fragment across the two half-waves. The candidate places the original B padding at the end of each wave group's allocation, so both layouts reserve the same number of LDS bytes. For a K16 stage, the sole change in physical layout is the placement of the padding. [Prototype patch](../k16-major-b-lds.patch)

```text
row-major B offset = physical_channel * (stage_k + padding) + local_k
K16-major B offset = ((local_k // 16) * tile_n + physical_channel) * 16 + local_k % 16
```

## Method

The benchmark uses the 22 lesson 07 schedules on Radeon 8060S (`gfx1151`), FlyDSL 0.4.1 and PyTorch 2.13.0+rocm10.1.0. Both variants use one LDS slot, identical packed words and scales already prepared on the GPU, the same A placement, and the same launch geometry, split count, unroll and cache settings. Quark down uses `(N,K) = (5120,17408)` and gate/up uses `(34816,5120)`. The driver verifies the checkpoint hashes and requires exact agreement between layouts on each full BF16 output. Graph capture also checks an independent reference, changed inputs and output guards.

GPU events time warmed forward passes in nine shuffled batches of three graph replays for each of three synthetic activation seeds. Times are medians of seed medians. Paired changes are the median of the seed-wise medians of within-batch latency ratios. [Raw timings and confirmation](k16-major-b-lds-gfx1151.json.gz)

## Forward timings

Gate/up at M=32 was the only shape that improved by more than 1% in every seed. Its fixed 32×64×64 schedule with four waves and A in registers went from **0.682 to 0.650 ms**. A fresh run with three new seeds measured **0.685 to 0.649 ms**, with a **5.0%** paired median reduction. Twenty shapes were slower in every seed, and down at M=1 was near parity. Keep the row layout as the general baseline.

| Projection | M | Stage K | Row ms | K16-major ms | Paired Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 32 | 0.234 | 0.238 | +0.5% |
| Down | 16 | 64 | 0.265 | 0.270 | +1.9% |
| Down | 32 | 32 | 0.285 | 0.337 | +17.5% |
| Down | 64 | 32 | 0.352 | 0.357 | +1.5% |
| Down | 128 | 32 | 0.632 | 0.668 | +5.8% |
| Down | 256 | 64 | 1.083 | 1.145 | +5.8% |
| Down | 512 | 64 | 2.213 | 2.331 | +5.1% |
| Down | 513 | 32 | 3.099 | 3.258 | +3.7% |
| Down | 768 | 32 | 3.394 | 3.595 | +6.0% |
| Down | 1,024 | 64 | 4.406 | 4.638 | +5.1% |
| Down | 2,048 | 64 | 8.824 | 9.302 | +4.8% |
| Gate/up | 1 | 16 | 0.414 | 0.418 | +0.7% |
| Gate/up | 16 | 16 | 0.417 | 0.425 | +2.0% |
| Gate/up | 32 | 64 | 0.682 | 0.650 | -5.1% |
| Gate/up | 64 | 16 | 0.678 | 0.720 | +6.3% |
| Gate/up | 128 | 32 | 1.234 | 1.473 | +18.9% |
| Gate/up | 256 | 64 | 2.278 | 2.406 | +5.4% |
| Gate/up | 512 | 64 | 4.570 | 4.820 | +5.4% |
| Gate/up | 513 | 32 | 6.075 | 6.584 | +8.1% |
| Gate/up | 768 | 64 | 6.834 | 7.189 | +5.0% |
| Gate/up | 1,024 | 64 | 9.131 | 9.606 | +5.3% |
| Gate/up | 2,048 | 64 | 18.591 | 19.494 | +4.9% |

## M=32 instruction and counter checks

Both layouts still emit only 128-bit LDS loads and stores in the inspected kernels. Down has 64 load sites and 20 store sites, and gate/up has 16 load sites and 8 store sites, with identical site counts for both layouts. The instrumented dispatches likewise report the same executed LDS instruction count within each projection. Counter medians come from seven dispatches per case in separate `rocprofv3` passes.

| Projection | Layout | LDS KiB | Allocated VGPRs | Mean waves/CU | Bank conflict / indexed LDS cycles | LDS issue wait (M quad-cycles) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Down | Row | 12.5 | 176 | 13.52 | 4.5% | 26.33 |
| Down | K16-major | 12.5 | 176 | 15.12 | 38.2% | 89.14 |
| Gate/up | Row | 9 | 192 | 15.23 | 0.0% | 5.59 |
| Gate/up | K16-major | 9 | 184 | 15.20 | 50.0% | 3.42 |

On gate/up, allocated VGPRs fell from 192 to 184 and mean occupancy was nearly flat. The bank-conflict ratio rose while the aggregate LDS issue-wait counter fell. Down used the same registers and more mean resident waves, yet its LDS issue-wait counter rose sharply. These dispatch counters distinguish the two cases without assigning the elapsed-time change to a single counter.

## Reproduce

```bash
exp=experiments/mxfp4-w4a16-optimization
base=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/07-double-buffered-lds/solution.py
trial=$(mktemp -d)
cp "$base" "$trial/k16.py"
pixi run --locked patch "$trial/k16.py" "$exp/k16-major-b-lds.patch"
pixi run --locked python "$trial/k16.py"
pixi run --locked python "$exp/benchmark_b_lds_layout.py" --weights "$weights" --candidate "$trial/k16.py"
pixi run --locked python "$exp/benchmark_b_lds_layout.py" --weights "$weights" --candidate "$trial/k16.py" --rows 32 --seeds 8211 8212 8213
```
