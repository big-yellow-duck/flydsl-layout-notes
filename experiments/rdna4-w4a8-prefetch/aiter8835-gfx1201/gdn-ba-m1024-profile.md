# Hand-tuning GDN B/A at M=1024 against FlyDSL PR 1374

The deployed lesson lost this (M, N, K) = (1024, 96, 5120) checkpoint projection in both cache conditions. A lesson 12 experiment that loads four adjacent packed B words per lane and alternates between two B tiles in LDS beat the public PR dispatcher in all six GPU/seed pairs. It keeps the lesson's register-resident A, global prefetch order, dequantization and WMMA feeding loop. The deployed baseline in this experiment used scalar B loads. Lesson 12 has since adopted the vector-load change. Double buffering remains experimental. [Original 88-shape comparison](flydsl-pr1374.md) · [Timings, configs, counters and HIP graphs](gdn-ba-m1024-profile.json.gz)

## Prepared forward latency

Each entry is the median of the six per-GPU, per-seed medians, in µs. Two Radeon AI PRO R9700 boards each ran three activation seeds, with 41, 41 and 51 randomly interleaved rounds. Each comparison uses identical activations and checkpoint bytes, unit activation scales, preallocated BF16 output and each implementation's own prepared weight representation. Compilation and repacking happen before timing. Hot measures two forwards after a warm replay. Evicted measures one forward after reading 256 MiB and warming the activations. Balanced is the geometric mean of the two displayed regimes.

| Implementation | Hot | Evicted | Balanced |
| --- | ---: | ---: | ---: |
| Deployed lesson 12 | 16.75 | 23.36 | 19.78 |
| FlyDSL PR selected hybrid | 13.55 | 16.92 | 15.14 |
| Lesson with vector B loads and double buffering | 13.18 | 15.68 | 14.38 |

Against the PR, the experimental lesson reduced hot latency by 2.3–5.1% and evicted latency by 6.7–8.4% across the six pairs. Every finalist passed changed-input graph replay. Across three seeds the combined kernel and PR had the same full-output relative RMS error to independently decoded FP32, 0.165–0.166%. This comparison covers the folded E5M2 path of one projection.

## Where the time went

The deployed lesson uses a 128×32×128 tile, 4×2 waves and four K splits. The PR chooses a 64×32×256 tile, 4×1 waves and a single K pass. Both use A in registers and decoded B in LDS. The PR uses two B buffers and prefetches WMMA operands two K16 steps ahead. The new lesson schedule uses the PR's tile and wave geometry, fragment LDS layout, K unroll 2 and traversal group 4. It fetches the next global stage before computing the current stage, then publishes to the alternate B buffer. The post-publication barrier still synchronizes producer and consumer waves. Alternating buffers removes the barrier before overwriting the old B tile. Four adjacent words along the repacked N16 channel axis form one 16-byte packed-weight load and the corresponding four scale bytes form one 4-byte load. [PR hybrid source](https://github.com/ROCm/FlyDSL/blob/0556505ab5877ba66b794f73bf1a8cbd4f36a1a3/kernels/gemm/rdna4_mxfp4/hybrid.py)

The table below holds the new tile, wave arrangement, unroll and fragment LDS layout fixed for the four lesson rows. Values summarize the first two fresh seeds on both boards.

| Fixed-geometry ablation | Hot µs | Evicted µs |
| --- | ---: | ---: |
| Original scalar loads, one B buffer | 17.27 | 23.96 |
| Four-wide loads only | 13.55 | 17.22 |
| Two B buffers only | 13.83 | 15.94 |
| Both changes | 13.05 | 15.70 |
| PR selected hybrid | 13.55 | 16.96 |

The PR's own ablation on GPU 1 supports the staging explanation. Its single-stage pipeline took 18.44 µs balanced versus 15.34 µs with the selected two-stage pipeline. The single-stage PR loop also gives up next-tile global prefetch during compute. Turning off the two-K16 operand lookahead alone gave 15.36 µs. Removing the scheduling hints alone gave 15.13 µs. On this shape the observed gain comes primarily from how the kernel loads and stages B. The lesson beats the selected PR kernel while keeping its own WMMA loop.

### Hardware counters

Medians of seven evicted, tagged GEMM dispatches on GPU 0 under standard profiling clocks. Latency measurements above used unprofiled graph replay. The buffer-load column is the hardware's `TA_BUFFER_LOAD_WAVEFRONTS_sum` event. `FetchSize` is reported here in MiB.

| Implementation | Workgroups / waves | Buffer-load wavefronts | TCP requests | FetchSize | LDS per group | VGPRs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deployed lesson | 96 / 768 | 153,793 | 2,133,124 | 5.27 | 4,608 B | 112 |
| New geometry, original loads and buffering | 48 / 192 | 123,264 | 1,051,008 | 5.25 | 8,704 B | 128 |
| New geometry, vector loads only | 48 / 192 | 77,184 | 1,027,968 | 5.25 | 8,704 B | 152 |
| New geometry, double buffer only | 48 / 192 | 123,264 | 1,051,008 | 5.25 | 17,408 B | 216 |
| Both changes | 48 / 192 | 77,184 | 1,027,968 | 5.25 | 17,408 B | 216 |
| PR selected hybrid | 48 / 192 | 77,952 | 1,028,736 | 5.25 | 17,408 B | 200 |

All six recorded zero LDS bank conflicts and zero scratch bytes. Vector loads cut buffer-load wavefronts by 37% at fixed geometry. Double buffering improved latency at the same traffic count. The combined lesson and the PR had nearly identical L2 misses (22,272 and 22,287), so a cache-hit advantage is a poor explanation for the timing difference.

The HIP graph dump also shows three workspace fill kernels before the deployed split-K GEMM, once per replay for both the one-call and two-call captures. They initialize split counters and two guard regions. The PR and the experimental single-pass lesson each capture just the GEMM between the events in the one-call graph. These fills are included in deployed graph timings. The counters above cover the GEMM dispatch. Simply turning off split-K on the original geometry left only 24 workgroups and took 21.84 µs balanced across the first four pairs.

### How far configuration alone got

The screen covered 135 distinct configs of the original kernel, including K stages through 1024, alternative tiles and wave arrangements, LDS layouts and operand placements. Of the three config-only finalists, the closest across both boards used 64×32×512, 4×2 waves, split-K 1, traversal group 1, K unroll 2 and fragment layout. On the third seed it took 14.44 µs hot and 16.98 µs evicted against 13.61 and 16.84 µs for the PR, about 3.4% behind on balanced latency. This is the best confirmed result in this search.

## Reproduce the combined kernel

Run from the repository root with `WEIGHTS` pointing at the tuning checkpoint files and `PR_SRC` pointing at FlyDSL commit `0556505ab5877ba66b794f73bf1a8cbd4f36a1a3`. Reconstruct the measured scalar baseline by reversing the vector-load patch in a scratch copy. Apply the double-buffer patch to a separate copy of the current vectorized lesson. The current vector-load patch reproduces the fragment-layout schedule used in the ablation. For other layouts, the subsequent 88-shape sweep refined the width rule. The double-buffer patch targets the direct-A, LDS-B path. [Benchmark harness](../hand_tune_gdn.py) · [Vector-load patch](../gdn-vector-loads.patch) · [Double-buffer patch](../gdn-double-buffer.patch)

```bash
exp=experiments/rdna4-w4a8-prefetch
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/12-panel-waves
trial=$(mktemp -d)
mkdir "$trial/scalar"
cp "$lesson/solution.py" "$trial/scalar/solution.py"
patch -R -d "$trial/scalar" -p1 < "$exp/gdn-vector-loads.patch"
cp "$lesson/solution.py" "$trial/solution.py"
patch -d "$trial" -p1 < "$exp/gdn-double-buffer.patch"
cfg=m64n32w4x1k256_fragment
HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 pixi run python "$exp/hand_tune_gdn.py" \
  --lesson "$trial/scalar/solution.py" --weights "$WEIGHTS" --flydsl-src "$PR_SRC" --labels pr deployed "$cfg" both \
  --kernel both "$cfg" "$trial/solution.py" --seed 66283 --rounds 51 \
  --output "$trial/timings.json"
```

To repeat the counter collection on GPU 0, keep the shell variables from the timing example. This host maps GPU 0 to `renderD128`. The ROCTX ranges select only the prepared GEMM dispatch in each cache condition.

```bash
HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python "$exp/with_profiling_clocks.py" \
  /dev/dri/renderD128 pixi run rocprofv3 --selected-regions --kernel-rename \
  --marker-trace -f csv -d "$trial/counters" -o profile \
  --pmc 'SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE SQ_INSTS_LDS LDSBankConflict TCP_REQ TCP_REQ_MISS L0CacheHit GL2C_HIT_sum GL2C_MISS_sum' \
  --pmc 'FetchSize SQ_WAVES_sum TA_BUFFER_LOAD_WAVEFRONTS_sum' \
  -- python "$exp/hand_tune_gdn.py" --weights "$WEIGHTS" --flydsl-src "$PR_SRC" \
  --lesson "$trial/scalar/solution.py" --labels pr deployed "$cfg" both --kernel both "$cfg" "$trial/solution.py" \
  --rounds 7 --profile
```
