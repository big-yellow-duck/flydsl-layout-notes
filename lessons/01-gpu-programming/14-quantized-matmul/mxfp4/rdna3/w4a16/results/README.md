# MXFP4 W4A16 results

[Dense branches on gfx1151](dense-branches.md) compares Dot2, General and Pipeline with lesson 07 at M = 1, 80 and 256.

The [historical channel-packed experiment](../../../../../../../experiments/mxfp4-w4a16-optimization/benchmark_channel_packed.py) compares the checkpoint-native and prepared paths on six tuned Quark projection shapes and measures the one-time repack. [B load-width experiments](channel-packed-b-load-widths-gfx1151.json) · [LDS versus register-only B timings](channel-packed-right-registers-gfx1151.json) · [Lane-address timings and AITER comparison](channel-packed-lane-addresses-gfx1151.json) · [Original row-wide copy timings](channel-packed-b-staging-gfx1151.json)

[Checkpoint-to-output timings](../../../../../../../experiments/mxfp4-w4a16-optimization/README.md#independently-tuned-checkpoint-native-and-cooperative-fused-kernels) compare independently tuned checkpoint-native lesson 03 and cooperative fused paired-K across nine projection shapes. [Full GPU timings and configs](../../../../../../../experiments/mxfp4-w4a16-optimization/results/tuned-checkpoint-03-vs-05-gfx1151.json) · [Historical prepared-weight timings](../../../../../../../experiments/mxfp4-w4a16-optimization/results/paired-k-b-staging-gfx1151.json)

The archived schedule sweeps use the earlier flat-packed weights. The current fused lesson reads checkpoint tensors shaped `(N, K // 2)` and `(N, K // 32)`.

The [standalone checkpoint-style LUT exercise](../../../format/03-register-lut/README.md#measure-arithmetic-versus-lookup) measures arithmetic and lookup decoding at matched lane ownership. [Raw decode timings](standalone-lut-gfx1151.json)

## Channel-first tiled copies against raw buffer loads

The frozen raw-load kernel and the lesson kernel consume identical checkpoint tensors. Each pair uses the same launch settings, including split-K and cache modifiers. The fixed tiled copies preserve the physical channel stride. Padded channels read zero from the bounded buffer, and a partial K stage redirects padded words to the buffer end. [Raw baseline](../benchmark_fused_raw.py) · [Fused lesson](../03-fused-dequant-matmul/README.md)

On Radeon 8060S (gfx1151), each seed used 15 paired batches in shuffled order and 12 warmed graph replays per batch. Times are medians of the three seed medians. Percentages are medians of within-seed paired latency changes relative to raw. Positive values mean slower. Both implementations passed the reference, changed-weight replay and output-sentinel checks. [Original per-copy guard measurements](fused-tiled-copy-ab-gfx1151.json) · [Fixed tiled-copy measurements](fused-tiled-copy-edge-fix-gfx1151.json)

| M × N × K | Raw LDS µs | Fixed LDS µs | Guarded LDS vs raw | Fixed LDS vs raw | Fixed registers vs raw |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 × 1024 × 8192 | 48.29 | 48.41 | +0.8% | +0.31% | +0.76% |
| 32 × 1024 × 8192 | 54.45 | 54.42 | +2.1% | +0.44% | -1.79% |
| 16 × 4096 × 8192 | 580.26 | 580.02 | -0.4% | -0.02% | -1.04% |
| 17 × 77 × 96 | 3.01 | 2.99 | +36.3% | -0.66% | +0.58% |
| 17 × 1046 × 8224 | 46.06 | 45.82 | +68.2% | -0.59% | +0.01% |
| 31 × 1025 × 8224 | 72.37 | 72.04 | +15.2% | -0.50% | -0.17% |
| 1030 × 1046 × 1024 | 127.68 | 130.27 | -6.8% | +1.96% | -18.75% |

At `(17, 1046, 8224)`, the fixed LDS kernel emits 33 static `s_cbranch_execz` sites and uses 184 VGPRs. The guarded kernel had 93 sites and 213 VGPRs. The fixed and raw kernels have the same counts of branch sites, packed-word loads, scale-byte loads and LUT permutes at this shape.

Run the comparison from the repository root. Add `--shape M N K` to limit it to one shape.

```bash
pixi run python experiments/mxfp4-w4a16-optimization/benchmark_fused_loads.py
```

## LUT-only schedule sweep

The follow-up sweep tested 388 candidates against the LUT defaults from the three-path sweep. On Radeon 8060S `gfx1151` with FlyDSL 0.4.1, 363 candidates passed geometry validation and were timed. The search varied output tiles, wave geometry, A staging, K depth, split-K, grouping, unroll, and cache policies. It tested up to eight K splits for long reductions and refined unroll and B cache policy together on the leading geometries. [Raw candidates, configurations, and replay samples](lut-sweep-gfx1151.json)

Each changed default beat its incumbent on all three held-out seeds using matched packed inputs and paired graph replays. The timings are medians of GPU-event round medians. The graphs check the CPU result, output sentinels, and changed-weight replay.

| M × N × K | Timed candidates | Incumbent µs | Selected µs | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| 16 × 1024 × 8192 | 56 | 30.674 | 29.754 | 3.0% |
| 32 × 1024 × 8192 | 56 | 42.333 | 42.333 | 0.0% |
| 16 × 4096 × 8192 | 62 | 84.392 | 84.392 | 0.0% |
| 17 × 77 × 46 | 34 | 2.516 | 2.516 | 0.0% |
| 17 × 1046 × 8214 | 58 | 47.692 | 46.913 | 1.6% |
| 31 × 1025 × 8193 | 48 | 55.046 | 54.835 | 0.4% |
| 1030 × 1046 × 1022 | 49 | 90.206 | 90.206 | 0.0% |

The three installed changes use a narrower output tile for `16 × 1024 × 8192` and different B cache or traversal settings for the two long odd workloads.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/tune.py \
  --lut-sweep > /tmp/mxfp4-lut-sweep.json
```

## Scalar, fused arithmetic, and fused LUT sweep

All three paths start with BF16 A, packed B, and E8M0 scales. Separate decode writes B to a full BF16 matrix on each call, then stage 15 reads it. Both fused paths publish BF16 B tiles in LDS. Times are GPU-event microseconds per matmul on Radeon 8060S `gfx1151` with the pinned FlyDSL 0.4.1 and ROCm environment. [Raw candidates, configs, and replay samples](lesson-sweep-gfx1151.json)

| M × N × K | Separate µs | Fused arithmetic µs | Fused LUT µs | LUT reduction at matched geometry |
| --- | ---: | ---: | ---: | ---: |
| 16 × 1024 × 8192 | 136.326 | 47.479 | 29.997 | 49.8% |
| 32 × 1024 × 8192 | 140.801 | 55.611 | 36.587 | 56.0% |
| 16 × 4096 × 8192 | 1021.483 | 140.654 | 83.522 | 40.8% |
| 17 × 77 × 46 | 4.934 | 2.913 | 2.546 | 13.6% |
| 17 × 1046 × 8214 | 148.495 | 78.067 | 47.681 | 67.8% |
| 31 × 1025 × 8193 | 151.939 | 78.751 | 55.944 | 38.8% |
| 1030 × 1046 × 1022 | 90.785 | 100.194 | 88.974 | 11.4% |

The three timing columns use the best verified settings for each path. The last column compares the LUT with arithmetic decode at the LUT's selected geometry, K schedule, and cache policy. At the large near-square shape, separate decode beat fused arithmetic and came within about 2% of fused LUT.

The sweep considered 398 configurations and timed the 396 that passed geometry validation and the CPU/replay checks. It varied the separate decoder's workgroup size over 32–512 threads and searched the stage 15 matmul schedule independently. For both fused modes it varied K depth, split-K, A staging, wave grouping, K unroll, traversal, and cache policy around the published geometries. Each candidate replayed with changed packed weights and a poisoned output. A new configuration replaced its incumbent only when it won each of three held-out rounds. Each round uses seven shuffled batches, ten graph replays per batch, and 24 matmuls per replay.

The verified scalar pipeline improved on all seven shapes by 0.9–9.6%. Its decoder selected 32 threads on all seven. Fused arithmetic improved on six shapes by 0.3–19.0%, and fused LUT improved on five by 3.7–12.1%. The fused launchers select their schedule by shape. The LUT-only sweep above records the subsequent fused LUT defaults. The separate-decode benchmark uses [flat-packed scalar decode](../benchmark_flat_decode.py), and its tuned stage 15 configurations are in `selected.separate.config` in the raw data. The current [two-launch lesson](../02-dequant-matmul/README.md) uses the register LUT and checkpoint-style rows.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/tune.py \
  --lesson-sweep > /tmp/mxfp4-lesson-sweep.json
```

## Register lookup decode

Two `perm_b32` lookups produce eight doubled E2M1 magnitudes. The fused stage applies the corresponding E8M0 power with `ldexp` and restores the sign from each nibble. The decoder matches the CPU BF16 result for all 4,096 code-and-scale pairs in every slot of an eight-value chunk. [Comparison and raw samples](lookup-decode.json)

The installed decoder ran against the previous arithmetic decoder and Torch emulation at matched geometry on Radeon 8060S. The table reports the median GPU-event time across three rounds with 32 GEMMs per replay. Torch starts with the same packed weights and includes decoding them. The lookup improved every workload in all three paired rounds.

| M × N × K | Previous fused ms | Lookup ms / TFLOP/s | Torch emulation ms / TFLOP/s | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| 16 × 1024 × 8192 | 0.047054 | 0.032230 / 8.329 | 0.090377 / 2.970 | 31.5% |
| 32 × 1024 × 8192 | 0.053746 | 0.038415 / 13.976 | 0.123967 / 4.331 | 28.5% |
| 16 × 4096 × 8192 | 0.126987 | 0.087509 / 12.270 | 0.769876 / 1.395 | 31.1% |
| 17 × 77 × 46 | 0.002832 | 0.002577 / 0.047 | 0.005704 / 0.021 | 9.0% |
| 17 × 1046 × 8214 | 0.073610 | 0.054124 / 5.397 | 0.116158 / 2.515 | 26.5% |
| 31 × 1025 × 8193 | 0.078208 | 0.057764 / 9.014 | 0.130227 / 3.998 | 26.1% |
| 1030 × 1046 × 1022 | 0.100319 | 0.088557 / 24.867 | 0.101237 / 21.753 | 11.7% |

The illustrated `16×64×32` group tile emits narrow packed and scale loads, wide BF16 A loads, `v_perm_b32` and `v_ldexp_f32` for the lookup decoder, and BF16 WMMA. It uses 4,096 bytes of LDS and zero private scratch. [Trace ISA summary](trace-isa.json)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/tune.py \
  --verify-only > /tmp/mxfp4-lookup.json
```

## Mixed-width fused kernel on gfx1151

This comparison records the arithmetic decoder before the register lookup.

The search considered 325 geometry and schedule candidates across seven workloads on Radeon 8060S `gfx1151` with FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. Eleven candidates failed copy-geometry validation. The other 314 passed the CPU comparison and changed-input replay. After adding the grouped wide path for odd N, 24 finalists were retimed with the current kernel. [Original tuning search](mixed-width-tuning.json)

The comparison below retimes the installed configs. FlyDSL and Torch both start from the same BF16 activations, packed MXFP4 weights, and E8M0 scales. TorchInductor compiles a GPU decoder that writes BF16 weights for `torch.matmul` on each replay. The Torch timing includes both stages. Lesson 15 gives a separate predecoded BF16 reference, and the prior fused baseline uses the original lesson-12-based source on the same GPU and inputs. [Matched emulation results and raw samples](torch-emulation.json)

GPU-event timing uses three seeds, seven shuffled batches, ten replays per batch, and 32 GEMMs per replay. The table reports the median of the three round medians. Effective throughput uses `2 * M * N * K`. Offline encoding, compilation, and graph capture are outside timing.

| M × N × K | Fused MXFP4 ms / TFLOP/s | Torch MXFP4 emulation ms / TFLOP/s | Lesson 15 BF16 ms / TFLOP/s | Prior fused ms | Speedup over Torch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 × 1024 × 8192 | 0.047021 / 5.709 | 0.090103 / 2.979 | 0.022066 / 12.165 | 0.059287 | 1.92× |
| 32 × 1024 × 8192 | 0.053777 / 9.983 | 0.123762 / 4.338 | 0.035546 / 15.104 | 0.073671 | 2.30× |
| 16 × 4096 × 8192 | 0.127066 / 8.450 | 0.773024 / 1.389 | 0.363835 / 2.951 | 0.366079 | 6.08× |
| 17 × 77 × 46 | 0.002842 / 0.042 | 0.005724 / 0.021 | 0.003646 / 0.033 | — | 2.01× |
| 17 × 1046 × 8214 | 0.073645 / 3.967 | 0.115879 / 2.521 | 0.031195 / 9.364 | — | 1.57× |
| 31 × 1025 × 8193 | 0.077411 / 6.726 | 0.130799 / 3.981 | 0.033624 / 15.485 | — | 1.69× |
| 1030 × 1046 × 1022 | 0.100685 / 21.872 | 0.101879 / 21.615 | 0.074721 / 29.472 | — | 1.01× |

Fused MXFP4 leads Torch emulation on all seven shapes in all three paired rounds. The near-square case is within about 1–2%. The grouped wide path reduced the long odd workload from about 0.110 to 0.081 ms at matched geometry before the last round of configuration tuning. [Matched odd-load experiment](mixed-width-tuning.json)

```bash
git show b3274c6:lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/solution.py > /tmp/mxfp4-prior.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/tune.py \
  --verify-only --legacy-source /tmp/mxfp4-prior.py > /tmp/mxfp4-emulation.json
```

## Historical fused kernel on gfx1152

The fused lesson implementation was measured on AMD Radeon 860M Graphics (`gfx1152`), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. The fused kernel decodes MXFP4 B tiles into BF16 LDS and uses gfx1152 BF16 WMMA; it does not issue native MXFP4 matrix instructions.

### Tuned comparison

The tuner checked five, six, and five valid configurations for the three shapes. Each candidate passed the CPU-reference check before timing. The selected configurations use split-K values 4, 4, and 1, with K unrolls 2, 2, and 4. The final comparison uses seven batches of twenty replays of a captured graph containing eight GEMMs. GPU events measure milliseconds per GEMM.

| Shape M×N×K | Candidates | Fused decode + WMMA | Register unpack + WMMA | Scalar unpack + WMMA | Torch dense BF16 | Fused / Torch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16×1024×8192 | 5 | 0.184 ms | 0.432 ms | 0.702 ms | 0.257 ms | 0.716× |
| 32×1024×8192 | 6 | 0.270 ms | 0.439 ms | 0.620 ms | 0.282 ms | 0.956× |
| 16×4096×8192 | 5 | 0.722 ms | 1.553 ms | 2.296 ms | 1.051 ms | 0.686× |

The fused path reduces latency by **57.5%, 38.4%, and 53.5%** versus the separate register-unpack pipeline at these selected configs. It is 2.35×, 1.62×, and 2.15× faster, respectively. Against the scalar reference pipeline, the reductions are 73.8%, 56.4%, and 68.6%. The fused path is about 28% faster than Torch for `(16,1024,8192)`, about 4% faster for `(32,1024,8192)`, and about 31% faster for the wide-N case.

Torch receives BF16 weights decoded once from the same packed input; its timing excludes decode. Fused FlyDSL timing includes loading packed B, decoding and staging it into LDS, and running WMMA. Register and scalar FlyDSL reference timings include the standalone decoder plus the lesson-12 BF16 matrix path. This comparison reports these tested shapes on gfx1152 and does not claim native MXFP4 performance.

The complete candidate samples, selected configs, and final graph replay data are in [the integrated tuning report](gfx1152-20261117-fused/tuning.json). The original [scalar-unpack sweep](gfx1152-20261117/tuning.json) and [register-unpack sweep](gfx1152-20261117-register-unpack/tuning.json) remain as historical results from before fusion.

### What changed

The previous pipeline wrote and reread a full dense BF16 B matrix. The fused solution writes only each tile's decoded BF16 values to LDS before WMMA consumes it. For `(16,1024,8192)`, profiler-guided scratch runs showed about 168k combined external 128-byte read requests for separate unpack and GEMM versus about 40k for fused execution. Those are instrumented counter results, not elapsed time. The direct E2M1-to-BF16 mapping alone did not improve performance; eliminating the full dense intermediate did.

The source weights retain their compact representation: each 32-value block per output column uses 16 packed data bytes plus one scale byte, about 3.76× smaller than BF16. Split-K partials are still allocated for the first two selected configurations. Additional profiler traces and experiments are in [the separate optimization directory](../../../../../../../experiments/mxfp4-w4a16-optimization/README.md).

The solution checks its standalone register decoder exactly against the CPU BF16 decode, then checks fused outputs against an independent CPU FP32 product and verifies output sentinels. The fused edge checker also covers all 16 E2M1 codes across 243 finite E8M0 scales. Full profiler and tuning methods are documented with the [experiment artifacts](../../../../../../../experiments/mxfp4-w4a16-optimization/README.md).
