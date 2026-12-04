# Prepared forwards from word-major weights to panel ownership

These historical step timings used scalar packed-word loads into B staging. Lessons 07–12 now derive their load width from the tile.

Each column adds the optimization taught in that lesson. Every column within a row uses the same workgroup geometry, K stage, split count, register placement and cache modifiers from lesson 06’s R9700 config. Lesson 09 selects fragment LDS where B is shared. Lessons 10 and 11 use exactly foldable checkpoint weights and change the folded decoder from table loads to integer arithmetic. Lesson 12 enables adjacent panels. At gate/up M=1, B already goes directly to registers. At several shapes the wave geometry gives identical ownership with either panel setting.

Times in microseconds are medians of 31 randomized HIP graph rounds at seed 8519 on two Radeon AI PRO R9700 boards with FlyDSL 0.4.1. Down runs on GPU 0 with N=5120 and K=17408. Gate/up runs on GPU 1 with N=34816 and K=5120. Each call starts with persistent prepared weights from the same layer-0 checkpoint, FP8 activations with unit scales and a preallocated BF16 output. All weight repacking, scale analysis, table construction and compilation finish before timing.

At down M=64, changing the global word layout alone took 126.1 → 128.8 µs hot. The split-nibble decode brought that to 121.6 µs. At gate/up M=1024, folding cut 3148.6 → 2688.4 µs, and arithmetic decoding brought it to 2494.6 µs. Gate/up M=16 favored the grouped stages on its original geometry.

## Hot weights

| Projection | M | 06 word-major | 07 lane words | 08 split nibbles | 09 fragment LDS | 10 folded table | 11 folded ALU | 12 adjacent panels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Down | 1 | 41.9 | 43.7 | 38.9 | 39.6 | 34.9 | 39.0 | 38.8 |
| Down | 16 | 43.8 | 45.1 | 41.4 | 42.3 | 40.9 | 41.3 | 40.9 |
| Down | 64 | 126.1 | 128.8 | 121.6 | 124.1 | 108.1 | 110.4 | 110.4 |
| Down | 256 | 404.6 | 424.5 | 422.8 | 403.2 | 303.2 | 311.8 | 325.5 |
| Down | 1024 | 1402.5 | 1457.5 | 1409.2 | 1446.4 | 1302.7 | 1247.7 | 1240.2 |
| Gate/up | 1 | 147.5 | 166.2 | 162.9 | 163.3 | 162.6 | 163.5 | 163.6 |
| Gate/up | 16 | 158.5 | 168.7 | 168.3 | 168.7 | 199.6 | 191.6 | 191.6 |
| Gate/up | 64 | 244.4 | 241.6 | 225.9 | 228.4 | 214.7 | 215.0 | 212.0 |
| Gate/up | 256 | 718.4 | 741.9 | 733.7 | 741.4 | 581.1 | 606.6 | 555.9 |
| Gate/up | 1024 | 3027.5 | 3185.5 | 3074.7 | 3148.6 | 2688.4 | 2494.6 | 2457.0 |

## Evicted weights

| Projection | M | 06 word-major | 07 lane words | 08 split nibbles | 09 fragment LDS | 10 folded table | 11 folded ALU | 12 adjacent panels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Down | 1 | 90.4 | 90.4 | 90.1 | 90.1 | 90.3 | 90.1 | 90.1 |
| Down | 16 | 91.3 | 90.6 | 90.3 | 90.2 | 90.4 | 90.3 | 90.3 |
| Down | 64 | 135.6 | 138.6 | 130.4 | 133.2 | 112.6 | 113.6 | 112.3 |
| Down | 256 | 430.1 | 458.0 | 449.8 | 436.8 | 293.2 | 293.4 | 306.5 |
| Down | 1024 | 1366.5 | 1427.5 | 1382.0 | 1417.6 | 1285.5 | 1251.9 | 1241.2 |
| Gate/up | 1 | 169.2 | 171.3 | 168.1 | 168.6 | 167.4 | 168.6 | 170.4 |
| Gate/up | 16 | 160.1 | 168.6 | 168.8 | 169.2 | 200.0 | 193.6 | 193.0 |
| Gate/up | 64 | 252.3 | 252.7 | 237.0 | 236.6 | 218.0 | 218.4 | 217.4 |
| Gate/up | 256 | 704.3 | 734.3 | 732.8 | 732.3 | 582.6 | 608.6 | 564.8 |
| Gate/up | 1024 | 3015.1 | 3042.3 | 2983.4 | 3051.6 | 2611.9 | 2429.4 | 2412.0 |

Hot rounds replayed the graph immediately before timing. Evicted rounds read a 256 MiB buffer and rewarmed the activations. All four grouped stages returned bit-identical full BF16 matrices on each shape. The three folded stages also matched one another bit for bit. Full-output relative RMS error against an independent FP32 checkpoint decode ranged from 0.164% to 0.166%. Each captured graph was also checked on changed activations. [Down samples and configs](feed-steps-down-gfx1201.json) · [Gate/up samples and configs](feed-steps-gate-up-gfx1201.json)

These rows isolate the implementation changes on the original geometry. For the final shape-tuned defaults, see the separate comparison and the matched wave-ownership profile. [Tuned schedules](prefetch-lane-configs-gfx1201.json) · [Large-tile cache and LDS measurements](../../../../../../../experiments/rdna4-w4a8-prefetch/panel-waves-profile.md)

## Reproduce

Use the pinned PR checkout and Qwen3.8-27B Quark weights from the existing benchmark. [Checkpoint preparation](repacked-vs-pr1374.md#benchmark-inputs-and-commands)

```bash
runner=experiments/rdna4-w4a8-prefetch/compare_feed_steps.py
args=(--weights /tmp/pr1374-weights --flydsl-src /tmp/compare-flydsl-pr1374)
HIP_VISIBLE_DEVICES=0 pixi run python "$runner" "${args[@]}" --projection mlp_down --output /tmp/feed-steps-down.json
HIP_VISIBLE_DEVICES=1 pixi run python "$runner" "${args[@]}" --projection mlp_gate_up --output /tmp/feed-steps-gate-up.json
```
