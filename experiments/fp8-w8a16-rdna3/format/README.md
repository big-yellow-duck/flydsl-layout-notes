# Can one-time FP8 preparation speed up repeated projections?

The [fused-only follow-up](forward.md) tests 128 × 64 panels with a decoder that skips the correction tables. It measures persistent weights and reports hardware counters for each M.

Keep the [existing dispatcher](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md) on the original rows. The panel reader passed the reuse-only speed threshold on 2 of 27 shapes. Neither layout passed with preparation included on a single forward. A separate 64-call test included one preparation and missed the threshold on all six cases.

## Two ways to move work out of the inner loop

[MoE route palettes](../../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/06-route-palettes/README.md) cache eight scaled magnitudes per relevant scale. The FP8 checkpoint has 127 finite magnitudes including zero, and a scale that can already be applied after K. We tried the panel idea from [dense NVFP4](../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/06-repacked-weights/README.md) and the change of physical order used by [MXFP4](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/06-repacked-weights/README.md).

| Layout | Bytes per K16 | What happens once | What happens per load |
| --- | ---: | --- | --- |
| Original rows | 16 | Nothing | Expand four packed words and repair special cases |
| Panels | 16 | Place each 4 × 64 panel together | Change the B view, then use the same four-word decoder |
| Planes | 24 | Compute BF16 byte fields and pack low nibbles | Load 16 high bytes and 8 bytes of nibbles, then mask and interleave |

[Preparation](prepare.py) uses one FlyDSL kernel per matrix. Both [fused readers](fused.py) retain the original launch presets, BF16 dot or WMMA compute, FP32 accumulation and epilogue. The experiment requires full N16 and K512 tiles. One prepared buffer serves all M values.

```python
from prepare import repack
from fused import matmul_fp8

prepared = repack(b, "planes")  # or "panels"
c = matmul_fp8(a, prepared, scales)
```

**Panels.** The physical axes are `[N/4,K/64,4,64]`. The reader splits local rows into groups of four and each K stage into groups of 64. The 128-bit load still reads 16 consecutive codes. The experimental tuple holds flattened panel storage reshaped to `[N,K]` and an unused one-byte tensor. Its static shape selects the panel reader at compile time. Always pass the tuple to the experimental reader.

**Planes.** Every finite E4M3FN value fits BF16 with the bottom four bits clear. Preparation also maps both NaNs to BF16 NaNs with those bits clear. For each K8, store the eight high bytes in order. Pair low bytes 0 and 4, 1 and 5, 2 and 6, 3 and 7. In each pair store `low[i] | (low[i+4] >> 4)`. For example, low bytes `C0` and `20` become `C2`. At runtime, `C2 & F0` returns `C0` and `(C2 << 4) & F0` returns `20`. Two `v_perm_b32` operations per four weights interleave these bytes with the high bytes. This removes the correction tables from the inner loop and increases weight traffic by 50%.

## Standalone decode and preparation

[Standalone results](results.json) compare [the FP16 bridge](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/01-half-bridge/solution.py) with [four-byte lookup](lookup.py) under identical K16 ownership. Both read one byte and write two per weight. The paired median stayed within 0.3% of parity on every projection. Its historical label in the samples is `02-byte-lookup`.

The [panel producer](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/02-repack-panels/solution.py) has a different output. Its control is `out.copy_(b.view(N//4,4,K//64,64).transpose(1,2))` on unsigned bytes. Both paths start from raw rows and fill identical preallocated storage. All three comparisons passed the speed threshold for the pack operation.

| Projection | N × K | FP16 bridge µs | Lookup µs | Torch pack µs | FlyDSL pack µs | Paired pack speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Output | 5,120 × 6,144 | 420 | 421 | 434 | 288 | 1.51× |
| QKV | 14,336 × 5,120 | 976 | 978 | 1,030 | 665 | 1.54× |
| QKVZ | 16,384 × 5,120 | 1,117 | 1,120 | 1,192 | 763 | 1.56× |

## Single forward and repeated use

The [27-case run](fused.json) records packing alone, reuse alone, and packing plus the fused projection in a single graph. The latter two columns below include setup on every replay. The generic packer here uses the same panel order as the lesson and assigns threads in source order. The lesson assigns them in panel order. Times are median µs per layer.

| Projection | M | Original | Reuse panels | Reuse planes | Pack + panels | Pack + planes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Output | 1 | 147.5 | 138.9 | 228.6 | 418.4 | 619.8 |
| Output | 8 | 168.7 | 151.7 | 240.3 | 431.8 | 633.4 |
| Output | 16 | 159.1 | 175.3 | 228.2 | 460.6 | 629.0 |
| Output | 32 | 166.2 | 173.7 | 230.1 | 463.2 | 624.7 |
| Output | 64 | 258.2 | 249.0 | 291.7 | 503.9 | 710.9 |
| Output | 128 | 259.2 | 282.8 | 307.1 | 543.8 | 675.2 |
| Output | 256 | 517.2 | 513.3 | 507.2 | 768.4 | 921.5 |
| Output | 512 | 1,055.4 | 1,046.5 | 1,015.2 | 1,319.0 | 1,423.3 |
| Output | 1024 | 2,256.7 | 2,226.3 | 2,202.5 | 2,531.0 | 2,655.3 |
| QKV | 1 | 313.4 | 316.3 | 480.1 | 978.7 | 1,323.7 |
| QKV | 8 | 332.8 | 331.7 | 497.1 | 990.2 | 1,338.6 |
| QKV | 16 | 325.6 | 366.8 | 487.9 | 1,033.0 | 1,343.9 |
| QKV | 32 | 354.8 | 413.6 | 524.1 | 1,122.5 | 1,402.2 |
| QKV | 64 | 388.1 | 489.1 | 576.9 | 1,175.9 | 1,411.5 |
| QKV | 128 | 654.8 | 669.6 | 692.7 | 1,294.7 | 1,468.3 |
| QKV | 256 | 1,196.7 | 1,198.5 | 1,189.4 | 1,761.7 | 1,943.6 |
| QKV | 512 | 2,544.1 | 2,528.2 | 2,462.6 | 3,038.9 | 3,091.5 |
| QKV | 1024 | 5,184.0 | 5,050.8 | 4,965.4 | 5,647.7 | 5,584.2 |
| QKVZ | 1 | 357.2 | 360.3 | 546.5 | 1,113.0 | 1,504.9 |
| QKVZ | 8 | 377.6 | 375.6 | 566.3 | 1,124.6 | 1,523.7 |
| QKVZ | 16 | 369.3 | 414.6 | 555.0 | 1,172.1 | 1,527.8 |
| QKVZ | 32 | 414.8 | 477.0 | 593.8 | 1,266.0 | 1,590.3 |
| QKVZ | 64 | 492.5 | 609.0 | 695.0 | 1,382.0 | 1,648.2 |
| QKVZ | 128 | 769.4 | 761.7 | 874.4 | 1,526.1 | 1,760.0 |
| QKVZ | 256 | 1,504.9 | 1,501.2 | 1,472.5 | 2,138.9 | 2,344.3 |
| QKVZ | 512 | 3,057.6 | 3,049.3 | 2,996.9 | 3,629.8 | 3,702.3 |
| QKVZ | 1024 | 5,774.5 | 5,749.5 | 5,637.4 | 6,372.0 | 6,321.8 |

At M = 8 on the output projection, the generic packer took 279.5 µs once and the per-call median fell from 168.7 to 151.7 µs with prepared panels. The simple estimate `ceil(279.5 / (168.7 - 151.7))` predicts 17 calls to recover setup. Separate medians do not model the whole sequence. The following [64-call run](reuse.json) measures actual reuse with the lesson packer, distinct activations and separate outputs, rotating across three layers after each call.

| Projection | M | Original µs/call | Panels including setup µs/call | Paired speedup |
| --- | ---: | ---: | ---: | ---: |
| Output | 1 | 145.8 | 141.9 | 1.026× |
| Output | 8 | 170.9 | 166.5 | 1.027× |
| QKV | 1 | 312.0 | 324.7 | 0.961× |
| QKV | 8 | 332.7 | 350.7 | 0.949× |
| QKVZ | 1 | 355.6 | 370.6 | 0.959× |
| QKVZ | 8 | 382.4 | 401.4 | 0.953× |

## Reproduce on gfx11

Run from the repository root with the [pinned checkpoint](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/fixtures.py) cached. The first command uses generated inputs and works offline. The remaining commands overwrite the corresponding sample files.

```bash
pixi run python experiments/fp8-w8a16-rdna3/format/check.py
pixi run python experiments/fp8-w8a16-rdna3/format/standalone.py
pixi run python experiments/fp8-w8a16-rdna3/format/compare.py
pixi run python experiments/fp8-w8a16-rdna3/format/reuse.py
```

The measurements used a Radeon 8060S (gfx1151), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. Each projection rotates three actual layers. The harness warms graphs, checks outputs, interleaves 11 rounds for each of three order seeds and reverses adjacent orders. Each sample uses four synchronized graph replays, or one replay of the 64-call sequence. Graph timings exclude compilation, allocation and capture. Speedups use paired ratios. The [paired test](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/benchmark.py) requires each seed median above 1.05× and the family-adjusted lower bound above 1.02×.

[Format lessons](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/README.md) · [Other FP8 experiments](../README.md)
