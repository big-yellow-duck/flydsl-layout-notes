# Prepared RDNA 4 MXFP4 forwards versus FlyDSL PR 1374

This table records the earlier lesson 07 implementation with separate register and hybrid kernels. Lesson 12 uses one configurable prefetched GEMM. [Current lesson](../12-panel-waves/README.md) · [Current prepared-forward timings](unified-lane-vs-pr1374-gfx1201.json)

All three kernels consume the same prequantized E4M3FN activations and persistent four-bit checkpoint weights. Lesson 06 applies E8M0 to FP32 group sums. The historical lane kernel and the PR used losslessly folded E5M2 for both measured projections. Across all ten shapes, the historical lane kernel and the PR returned bit-identical BF16 matrices. Both lessons and the PR had 0.163–0.167% full-output relative RMS error against the same FP32 checkpoint reference. [Held-out samples and full-output checks](prepared-forwards-gfx1201.json)

## Prepared forward latency

Medians in microseconds on one Radeon AI PRO R9700 (gfx1201), FlyDSL 0.4.1. Down is N=5120, K=17408. Gate/up is N=34816, K=5120. We prepared both Qwen3.8-27B layer-0 TP1 projections before capture, supplied unit activation scales to the PR, and reused a preallocated BF16 output. Hot runs replayed the same graph immediately before timing. Evicted runs read a separate 256 MiB buffer and warmed the activations outside the events.

| Projection | M | Word-major hot | Lane-order hot | PR hot | Word-major evicted | Lane-order evicted | PR evicted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 42.0 | 30.9 | 33.6 | 90.5 | 81.5 | 81.0 |
| Down | 16 | 43.6 | 33.7 | 34.9 | 91.4 | 81.6 | 81.6 |
| Down | 64 | 139.0 | 81.5 | 81.7 | 146.1 | 89.0 | 90.2 |
| Down | 256 | 423.2 | 245.8 | 245.9 | 444.6 | 248.1 | 252.9 |
| Down | 1024 | 1,555.7 | 729.6 | 769.8 | 1,520.9 | 733.6 | 759.5 |
| Gate/up | 1 | 177.4 | 154.6 | 156.2 | 180.5 | 158.0 | 160.0 |
| Gate/up | 16 | 182.1 | 161.5 | 162.2 | 186.4 | 164.9 | 165.0 |
| Gate/up | 64 | 264.2 | 170.9 | 171.5 | 265.5 | 172.7 | 172.5 |
| Gate/up | 256 | 765.7 | 385.8 | 395.2 | 755.3 | 383.0 | 397.8 |
| Gate/up | 1024 | 3,308.9 | 1,472.8 | 1,493.1 | 3,195.0 | 1,479.9 | 1,485.8 |

The lane-order and PR hot medians were within 1% on four of the ten shapes. The largest lesson gain was single-token down projection, with an 8.1% reduction in hot latency. After eviction the same kernels took 81.5 and 81.0 µs. The gate/up projection’s packed weights alone occupy 85 MiB, compared with 42.5 MiB for down. The reported cache capacity was 64 MiB. Even a repeated gate/up forward must bring much of B back from memory.

## What changed the math

At down-projection channel 3, K=16869, checkpoint byte `0x1f` puts code 1 in the high nibble. The K32 scale byte is 117. The decoded value is `0.5 × 2⁻¹⁰ = 2⁻¹¹`. The earlier lesson correctly unpacked that value and then rounded it to zero on conversion to E4M3FN. Across the down projection, that conversion zeroed 2,643,977 nonzero weights. Across gate/up it zeroed 779,154. The previous tuned lesson’s output error was 3.18–3.21% on down and 0.84–0.85% on gate/up. [Earlier rounded-weight samples](repacked-vs-pr1374-gfx1201.json)

Lesson 06 now puts the exact, unscaled FP4 magnitudes in E4M3FN, runs WMMA and applies the scale in FP32 for each K32 group. Lesson 10 introduces folding. It records one reference exponent per channel and folds the relative exponents into E5M2 only if all weights remain representable. WMMA then accumulates through K and the epilogue restores the common channel factor. Both preserve NaN scales. [Grouped lesson](../06-repacked-weights/README.md) · [Folded lesson](../10-folded-scales/README.md)

## Where the PR saves work

A separate paired test held the PR’s own launch geometry fixed on the down projection. At M=1, its register kernel took **192.1 µs hot** with grouped scaling and **33.7 µs** with folded E5M2 and split nibbles. The grouped implementation handles per-group rescaling in the accumulator loop. The folded version can keep accumulating and restore the channel factor once. These timings compare two upstream implementations of the scale modes. They do not isolate the cost of a single multiply or predict the speed of every grouped implementation.

Keeping folding enabled but retaining the checkpoint’s alternating nibble order took **35.8 µs**. Preparing K0–3 in the low nibbles and K4–7 in the high nibbles eliminates the final two byte permutations per eight-weight word. After cache eviction the split and linear versions both took **81.2 µs**. At M=256 the hybrid path took **236.5 µs** hot with split nibbles and **244.3 µs** with linear nibbles. [Fixed-geometry samples](pr1374-layout-gfx1201.json) · [Upstream byte expansion](https://github.com/ROCm/FlyDSL/blob/0556505ab5877ba66b794f73bf1a8cbd4f36a1a3/kernels/gemm/rdna4_mxfp4/common.py)

The lesson 06 implementation measured in this table sent B through LDS. The subsequent progression restores the direct-register path and measures both choices. [Updated lesson 06 comparison](repacked-registers-vs-pr1374.md) The PR and the historical lane kernel fed B directly into the lane’s registers at M=1 and 16. At M=64, 256 and 1024 their hybrid kernels keep A in registers and share each decoded B tile across M waves using double-buffered LDS. Lesson 07 also prepares the biased scale-table index ahead of the forward, specializes the epilogue for unit activation scales, and selects schedules measured for these shapes. The comparison above measures their combined effect. It covers two checkpoint matrices and synthetic activations, with no serving or model-quality benchmark.

## Benchmark inputs and commands

The lesson 06 screen used five rounds per candidate and 16 finalist rounds. The historical lane-kernel screen used seven rounds per candidate and ranked the geometric mean of hot and evicted medians. The historical table uses a third activation seed (2026) and 31 shuffled rounds with the saved defaults and the pinned PR’s normal dispatch. Each graph also replayed with sign-flipped activations, and every output channel was checked against independent FP32 decoding on the final input. Input hashes are in the JSON. [Word-major tuning](repacked-grouped-vs-pr1374-gfx1201.json) · [Lane-order tuning](lane-weights-vs-pr1374-gfx1201.json)

```bash
git clone https://github.com/ROCm/FlyDSL.git /tmp/FlyDSL-1374
git -C /tmp/FlyDSL-1374 fetch origin refs/pull/1374/head
git -C /tmp/FlyDSL-1374 checkout --detach 0556505ab5877ba66b794f73bf1a8cbd4f36a1a3
pixi run python experiments/mxfp4-w4a16-optimization/fetch_qwen38_quark_linears.py /tmp/quark-linears
base=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8
args=(--flydsl-src /tmp/FlyDSL-1374 --weights /tmp/quark-linears)
pixi run python "$base/12-panel-waves/compare_pr1374.py" "${args[@]}" --verify-defaults --output /tmp/prepared-forwards.json
pixi run python "$base/12-panel-waves/compare_pr1374.py" "${args[@]}" --pr-ablation --projection mlp_down --m 1 256 --output /tmp/pr-layouts.json
```

These commands exercise the current lesson implementations. The updated lesson 06 also screens both-register schedules. [Word-major benchmark](../06-repacked-weights/compare_pr1374.py) · [Lane-order benchmark](../12-panel-waves/compare_pr1374.py)
