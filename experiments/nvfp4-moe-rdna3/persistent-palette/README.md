# Persistent NVFP4 palettes for small decode

[Baseline](baseline.py) is a snapshot of [column strips](../../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/08-column-strips/solution.py). It builds two lookup tables per route when routes are fewer than experts. [Persistent](persistent.py) builds both tables for every expert once at weight setup. It retains the packed weights and E4M3 block scales unchanged. Rebuild the palette if either projection's tensor scales or expert ordering change.

```python
palette = prepare_palette(w13_tensor_scale, w2_tensor_scale)
# Reuse this tensor across all forwards for the layer.
out = moe_nvfp4(x, w13, w2, w13_block_scale, w2_block_scale,
                palette, topk_weights, topk_ids)
```

## Results on AMD Radeon 8060S (gfx1151)

Median layer latency in µs. Each pair lists baseline → persistent. Wins count paired rounds where the persistent variant was faster.

| Routing trace | Active experts | Standard | Wins / 60 | Shared scratch | Wins / 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode-m1-p50 | 8 | 76.60 → 74.20 | 60 | 75.68 → 73.51 | 60 |
| decode-m2-p50 | 16 | 140.05 → 137.47 | 60 | 138.82 → 136.49 | 60 |
| decode-m2-p95 | 15 | 135.90 → 132.80 | 58 | 134.15 → 131.77 | 60 |
| answer-majority-2-8-p95 | 24 | 211.75 → 208.39 | 58 | 210.89 → 207.65 | 60 |
| decode-m4-p50 | 28 | 239.86 → 235.16 | 60 | 238.24 → 234.35 | 60 |
| decode-m4-p95 | 28 | 239.81 → 235.41 | 60 | 238.57 → 234.46 | 59 |
| reasoning-majority-2-8-p50 | 33 | 282.17 → 277.27 | 60 | 278.66 → 274.35 | 59 |
| decode-m8-p50 | 49 | 404.95 → 397.96 | 59 | 403.20 → 397.21 | 60 |
| decode-m8-p95 | 49 | 409.82 → 404.05 | 59 | 403.60 → 397.28 | 60 |
| reasoning-majority-2-8-p95 | 34 | 301.60 → 294.95 | 59 | 302.15 → 295.60 | 60 |

Persistent won all ten traces in both modes. Median one-time setup was 87.2 µs per layer in the standard run and 86.9 µs in the shared run. For repeated small decode, the latency savings favor preprocessing when 2 MiB per layer fits the memory budget. These measurements cover 1–8 tokens on one device. They do not establish end-to-end vLLM throughput or prefill performance.

## What the timing includes

The [driver](bench.py) uses the parent experiment's seeded Qwen4-shaped weights (H 2048, I 512, 256 experts, top 8), recorded routes, BF16 activations and identical input addresses for each pair. It checks every copy against a PyTorch reference and requires exact agreement between variants for changed and restored routing. The inputs are synthetic apart from routing. In particular, block scale bytes are sampled from 36 through 64.

Each of 60 rounds times both graphs in interleaved order, synchronizing the stream around each group of replays. Times are microseconds per layer from the same inputs through final reduction. Baseline includes palette generation. Persistent includes all three remaining launches and every palette lookup. One-time allocation and palette generation are timed separately with a warm compiler and allocator, including host overhead and synchronization. Graph compilation, capture and warmup are outside replay timing.

- [Standard](results.json) rotates enough separate checkpoint copies to cover at least 64 MiB of active weight and block scale storage. Each copy gets its own scratch. Each sample averages 12 graph replays.
- [Shared scratch](shared.json) rotates 16 checkpoint copies with separate persistent palettes and outputs. All copies within each variant reuse its scratch. Each sample averages three graph replays. The copies use identical data at different addresses, so this tests memory reuse without simulating a full model.

## Memory cost

Each expert uses 2 projections × 256 scale keys × 16 bytes = 8 KiB. The full table occupies 2 MiB per layer, or 32 MiB for 16 copies. The baseline uses 64–512 KiB of reusable palette scratch in these cases. With shared scratch, subtract that saving once across the layers.

Both projection kernels already read a 16-byte row for each block scale lookup. Only routed experts and requested keys are accessed. For the seeded block scales, at most 2 × 29 × 16 = 928 distinct palette bytes per active expert are selected. Repeated reads, cache lines and eviction affect actual traffic. The timings include these effects but do not measure DRAM bytes.

## Reproduce

Run from the repository root on gfx1151. Use fresh output paths to retain the recorded samples.

```bash
export OMP_NUM_THREADS=6
bench=experiments/nvfp4-moe-rdna3/persistent-palette/bench.py
pixi run --frozen python "$bench" --shared --output /tmp/shared.json
pixi run --frozen python "$bench" --output /tmp/standard.json
```

## Large M on the same column-strips kernels

The [large-M driver](large.py) tests the same two kernels outside their small-decode range. Each recorded prefill trace has 8,027 rows. We take prefixes for the smaller sizes and repeat the first 165 routing rows for M = 8,192. Each token gets a seeded activation. The p50 and p95 labels identify routing fixtures. All latencies below are medians.

Each variant uses one checkpoint, one graph replay per sample and 60 interleaved rounds after warmup. All outputs matched exactly across variants and passed the PyTorch reference check for both changed and restored routes. [Raw timings](large.json) include all rounds.

| M | Trace | Runtime (ms) | Persistent (ms) | Persistent wins / 60 | Paired saving (µs) | 95% interval (µs) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1024 | p50 | 24.828 | 24.709 | 35 | 20.2 | [-30.9, 77.8] |
| 1024 | p95 | 24.481 | 24.490 | 26 | -31.5 | [-133.9, 35.7] |
| 2048 | p50 | 51.257 | 50.962 | 28 | -23.7 | [-332.4, 405.1] |
| 2048 | p95 | 51.421 | 51.301 | 30 | -19.8 | [-513.0, 354.6] |
| 8192 | p50 | 210.469 | 212.690 | 28 | -776.3 | [-3460.2, 1561.1] |
| 8192 | p95 | 200.032 | 198.924 | 31 | 1133.3 | [-1841.1, 3088.3] |

Paired saving is the median of within-round differences (runtime minus persistent). It can differ from subtracting the two latency medians. We bootstrap adjacent pairs of rounds together to preserve balanced ordering, using 10,000 draws. All six intervals include zero. The measurements cannot resolve a consistent gain or loss. Both variants use expert indexing at these sizes. The baseline builds the full 2 MiB table on each forward.

These results apply to column strips only. The dedicated prefill kernels use different schedules.

Run from the repository root to regenerate `large.json`.

```bash
OMP_NUM_THREADS=6 pixi run --frozen python experiments/nvfp4-moe-rdna3/persistent-palette/large.py
```

## Gate/up layout refactor

The [layout run](gate-up-layout.json) compares lesson 06, the explicit gate/up views in `decode/small/08` and the preceding implementation of 08 (`before`). Both versions of 08 use the same persistent PyTorch palette. The refactor makes ownership visible and keeps the three forward launches. It beat lesson 06 in all 40 paired rounds on each of ten traces. Against `before`, medians were 0.01–1.25% slower in this run. Treat this as a readability change.

In a [second run](gate-up-words.json), `words` consumed each eight-weight word immediately. It did not consistently improve on decoding a complete K16 group first, so the lesson keeps separate dequantization and dot-product helpers. Both runs timed graph replays through final reduction using the parent comparison harness. The [separate d4 counter capture](gate-up-profile.csv) lists two calls to `before` followed by two to the refactor. Gate/up used 112 and 104 VGPRs respectively, with zero scratch bytes for both.

## Gate/up buffer loads

All four comparisons used the same ten small-decode traces with warmed graph replays. Each run includes the previous column-strips implementation as `before`. Weight preparation takes place before capture for all column-strips variants.

- [All inputs](buffer-loads.json) used bounded descriptors for activation, palette, expert IDs, packed weights and scales. Expert selection used 64-bit offsets before building the weight and scale descriptors. This variant lost to lesson 06 on two traces.
- [Expert selection](buffer-screen.json) compared activation loads alone with loading all inputs except IDs (`direct_id`) and broadcasting the loaded ID using `readfirstlane` (`uniform`).
- [Buffer subsets](buffer-subsets.json) compared activations alone, activations plus palette, and activations plus packed weights and scales.
- [Final run](buffer-final.json) uses buffers for activation and palette in `decode/small/08`. It beat lesson 06 on all ten cases in 40 paired rounds per case. Against the preceding version of 08, changes in median latency ranged from 0.75% faster to 0.02% slower.
