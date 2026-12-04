# Feed lane-packed MXFP4 weights through lesson 06's prefetch loop

The benchmark applies the patch to a temporary copy of lesson 06 and calls its private JIT launcher with the prepared lane operands. It uses the same global prefetch, register staging, barriers, K-loop order and split-K reduction. Each iteration loads the next stage before computing the current one and then publishes the prefetched operands. The changes are confined to how B reaches WMMA and how folded results are rescaled. [Baseline kernel](../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/06-repacked-weights/solution.py) · [Experimental kernel changes](wmma-feed.patch)

The standalone lessons have a matched seven-stage benchmark with checkpoint accuracy checks and raw timing samples. [Lessons 06–12 at fixed geometry](../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/results/feed-steps.md)

The full lesson 12 deployment sweep covers all 88 TP=1 shapes shipped in AITER PR 8835. It records the previous lesson defaults, selected schedules, hot and evicted latencies, and fresh-input verification. [R9700 tuning results and reproduction commands](aiter8835-gfx1201/README.md)

Lesson 13 tunes the LDS slot count on the same 88 shapes and compares its public dispatcher with FlyDSL PR #1374 on both R9700s. [Deployment results and per-shape timings](lesson13-gfx1201/README.md)

## Feed variants

| Series | B input and WMMA feed |
| --- | --- |
| Lesson 06 | Saved R9700 schedule. Word-major B preserves checkpoint nibble order. WMMA reads E4M3 and each K32 partial receives its own FP32 scale. |
| Lane grouped | Same schedule and operand placement. Eight weights are packed in a 16-channel panel, with K0–3 in the low nibbles and K4–7 in the high nibbles. Two byte lookups and sign insertion produce the two halves of a lane's WMMA operand. Scaling stays grouped. |
| Lane grouped + fragment LDS | Same schedule. Consecutive lanes load consecutive words in an N16 panel. Each K16 slice uses a 34-word LDS stride, a 17-word offset for the upper half-wave and one 64-bit LDS read per lane fragment. Direct-register configs bypass LDS. |
| Lane folded + fragment LDS | Same schedule and layout. Preparation checks that every relative group exponent fits E5M2 exactly. The kernel prefetches the group table indices alongside the words, decodes to E5M2, accumulates across K and applies each channel's common exponent before writing BF16. |
| Tuned | Folded B with a screened tile geometry, stage K, unroll and LUT implementation. The screen also considers ordinary row LDS and fragment LDS, and direct registers at small M. |
| FlyDSL PR | The pinned upstream dispatcher prepares and runs its selected register or hybrid kernel. Both checkpoint projections support its lossless E5M2 mode. |

Lesson 08 introduces the split-nibble layout. The experiment builds its own E5M2 table before timing the historical LUT path. The benchmark imports only its preparation and decode helpers into the experimental path. The PR runs as a separate timed control. [Weight preparation](../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/12-panel-waves/solution.py) · [Upstream implementation](https://github.com/ROCm/FlyDSL/tree/0556505ab5877ba66b794f73bf1a8cbd4f36a1a3/kernels/gemm/rdna4_mxfp4)

## Measurements

Hot medians in µs for prepared forwards. Down (N=5120, K=17408) ran on R9700 GPU 0, and gate/up (N=34816, K=5120) on R9700 GPU 1. Every comparison within a row ran on the same device. The three middle feed ablations use the baseline launch config for that shape. At gate/up M=1, B is already in registers, so both grouped columns time the same kernel.

| Projection | M | Lesson 06 | Lane grouped | + fragment LDS | + folding | Tuned | PR | Tuned / PR after eviction (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 41.0 | 38.2 | 38.7 | 38.5 | 33.4 | 32.7 | 91.2 / 82.1 |
| Down | 16 | 48.6 | 45.7 | 46.9 | 45.0 | 41.4 | 39.4 | 90.9 / 82.4 |
| Down | 64 | 125.9 | 121.3 | 123.2 | 115.8 | 99.3 | 80.9 | 107.6 / 90.5 |
| Down | 256 | 409.0 | 415.8 | 415.2 | 320.0 | 264.7 | 246.5 | 274.8 / 254.0 |
| Down | 1024 | 1,410.7 | 1,442.7 | 1,443.6 | 1,240.9 | 800.9 | 766.3 | 833.9 / 772.0 |
| Gate/up | 1 | 147.5 | 163.4 | 162.6 | 163.6 | 163.5 | 156.6 | 168.1 / 160.2 |
| Gate/up | 16 | 159.6 | 170.5 | 170.7 | 196.3 | 169.5 | 162.4 | 169.8 / 164.2 |
| Gate/up | 64 | 245.3 | 225.6 | 224.2 | 214.1 | 171.7 | 171.2 | 172.5 / 172.1 |
| Gate/up | 256 | 722.4 | 739.4 | 728.3 | 596.4 | 413.7 | 387.7 | 410.0 / 393.9 |
| Gate/up | 1024 | 3,096.1 | 3,127.8 | 3,148.3 | 2,495.4 | 1,547.8 | 1,510.3 | 1,541.7 / 1,485.4 |

Across these ten shapes, full-output relative RMS error against the FP32 checkpoint reference was 0.164–0.168%. The JSON includes every sample, config and per-variant error. Each screen label encodes `config index_fragment LDS_table lookup`, with the last two fields either 0 or 1. [Down samples](down-gfx1201.json) · [Gate/up samples](gate-up-gfx1201.json)

## Wave ownership at larger M

The second sweep tested whether giving each wave adjacent repeated 16×16 output panels helps. Lesson 06 normally interleaves those repeats across waves. This comparison also tests nearby tile widths, heights, split counts and workgroup traversal. Each row remeasures the first winner and changes only wave ownership for the “adjacent panels” control. The refined winner is selected on seed 43 and checked in 31 new paired rounds on seed 20261206.

| Projection | M | Lesson 06 | First winner | Adjacent panels only | Refined | PR | Refined / PR evicted (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 64 | 127.0 | 100.1 | 100.7 | 88.2 | 81.9 | 95.5 / 90.9 |
| Down | 256 | 427.9 | 276.9 | 271.5 | 250.1 | 251.7 | 259.7 / 257.8 |
| Down | 1024 | 1,422.6 | 813.3 | 799.4 | 809.3 | 768.6 | 819.5 / 770.8 |
| Gate/up | 64 | 243.2 | 171.7 | 171.6 | 171.5 | 171.2 | 172.6 / 172.8 |
| Gate/up | 256 | 720.3 | 420.8 | 409.8 | 410.5 | 395.7 | 411.0 / 399.7 |
| Gate/up | 1024 | 3,083.6 | 1,600.0 | 1,550.9 | 1,551.0 | 1,499.5 | 1,517.7 / 1,492.7 |

At gate/up M=1024, changing only wave ownership cut 1,600.0 µs to 1,550.9 µs. At down M=64 the same isolated change moved 100.1 µs to 100.7 µs. The best down M=64 result instead used a 64×64×128 tile, split-K=2, fragment LDS, and adjacent panels. Fragment LDS won on the three down shapes, while ordinary row LDS won on all three gate/up shapes in this sweep. At gate/up M=1 and 16, the first sweep favored the original lesson over the folded feed.

For this sweep the fourth field in a candidate label enables adjacent panels. [Down wave-layout samples](down-wave-layout-gfx1201.json) · [Gate/up wave-layout samples](gate-up-wave-layout-gfx1201.json)

The complete kernel, now in lesson 12, was also profiled with tile geometry fixed and only wave ownership toggled. The comparison covers LDS bank conflicts, vector L0 misses, L2 traffic and register spills. [Panel ownership counter measurements](panel-waves-profile.md)

## Reproduce

Use the Qwen3.8-27B Quark layer-0 weights and pinned FlyDSL checkout from the existing comparison. Run the projection commands on separate R9700s. [Checkpoint and PR setup](../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/results/repacked-vs-pr1374.md#benchmark-inputs-and-commands)

```bash
exp=experiments/rdna4-w4a8-prefetch
args=(--weights /tmp/quark-linears --flydsl-src /tmp/FlyDSL-1374)
pixi run python "$exp/benchmark.py" --check
HIP_VISIBLE_DEVICES=0 pixi run python "$exp/benchmark.py" "${args[@]}" --projection mlp_down --output /tmp/feed-down.json
HIP_VISIBLE_DEVICES=1 pixi run python "$exp/benchmark.py" "${args[@]}" --projection mlp_gate_up --output /tmp/feed-gate-up.json
HIP_VISIBLE_DEVICES=0 pixi run python "$exp/benchmark.py" "${args[@]}" --projection mlp_down --m 64 256 1024 --refine-from /tmp/feed-down.json --output /tmp/wave-down.json
HIP_VISIBLE_DEVICES=1 pixi run python "$exp/benchmark.py" "${args[@]}" --projection mlp_gate_up --m 64 256 1024 --refine-from /tmp/feed-gate-up.json --output /tmp/wave-gate-up.json
```

Each projection starts with FP8 activations and the same original packed weights and scale bytes. Weight preparation, compilation and BF16 output allocation precede the timing events. Split-K configurations use lesson 06’s capture-specific workspace, so any counter initialization recorded during capture is part of that forward timing. The screen uses five randomized hot and evicted rounds on seed 42. The schedule with the lowest geometric mean of the two medians is tested on fresh activations, seed 20261205, in 31 paired rounds alongside the baseline, fixed-config variants and PR. Evicted rounds run after a 256 MiB buffer read and activation warm-up. Graphs replay with sign-flipped activations to check input dependence. Each final candidate is checked over the complete BF16 output against a separate FP32 checkpoint decode. The identity check covers all 16 FP4 codes, normal and subnormal folded scales, a nonfoldable NaN case, partial tiles, an empty split and output guard values.
