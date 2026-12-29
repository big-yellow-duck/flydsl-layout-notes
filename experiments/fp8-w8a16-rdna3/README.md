# FP8 W8A16 experiments on the Radeon 8060S

These are the alternatives behind [three FP8 lessons](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/README.md). They use real E4M3FN weights from NVIDIA Qwen3.8-27B-NVFP4-QAD and synthetic BF16 activations. The [lesson report](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/README.md) is the source for promotion decisions. The early screens used shorter runs and sometimes shared the machine with compilation or verification. The final [checkpoint experiment](#all-94-fp8-matrices) tests how well the sampled layers represent the full set of FP8 projections.

The [gfx1151 selector and vLLM integration](gfx1151/README.md) cover 24 distinct dense FP8 weight shapes from six checkpoints, with [Stage 3 tuning results](gfx1151/results/README.md).

The [adaptive packing experiment](adaptive/README.md) chooses one persistent layout for a mix of M values and handles incomplete N and K tiles in the fused kernel. The [Adaptive repack exercise](adaptive/adaptive-repack/README.md) selects once from N and K with no workload profile.

The [fused-only profiler study](format/forward.md) isolates the effect of 128 × 64 panels, lookup removal and bit pairing across 27 shapes.

The [weight repacking study](format/README.md) compares checkpoint rows, 4 × 64 panels and precomputed BF16 byte fields across 27 shapes, then times 64 calls with one panel preparation.

## What the screens changed

**Packing and unrolling work together.** The first ablation timed these alternatives at matched shapes on gfx1151. Values are median µs per projection. The number after a decoder is its K16 unroll factor.

| Projection | M | Scalar 1 | Packed 1 | Scalar 4 | Packed 4 | Packed 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV | 1 | 1,127 | 1,216 | 1,037 | 637 | 724 |
| QKV | 512 | 24,051 | 19,739 | 24,332 | 12,650 | 14,062 |
| Output | 16 | 447 | 357 | 453 | 368 | 331 |
| Output | 512 | 10,328 | 8,301 | 10,079 | 3,426 | 5,308 |

Packing alone lost on QKV at M = 1. Unrolling scalar arithmetic lost at M = 512 on QKV. Eight steps helped the output projection at M = 16 but regressed at M = 512. The second lesson combines packed conversion with four K16 steps. The intermediate variants stay here.

**Choose the amount of sharing by M.** For small M the BF16 pair reduction avoids computing a mostly empty WMMA tile. Past eight rows its activation loads and lane reductions become expensive. Splitting K four ways inside the block helped the 5,120-channel output at M = 32 and 64. The wider QKV and QKVZ projections had enough independent column tiles to use the simpler schedules. The large tile amortizes each expansion across up to 256 rows.

**Watch the generated assembly.** The first integrated dispatcher passed both lesson comparisons but took 1,182 µs for QKV at M = 64, versus 769 µs at M = 128. The original square kernel contained 27 scratch loads and 27 stores. In the direct M = 64 comparison, placing an instruction scheduling barrier after prefetch took QKV from 1,207 to 446 µs. Exposing decode work between K16 steps took 432 µs. The latter two schedules were too close for separate lessons. Limiting live fragments during the last panel removed the remaining scratch instructions on the sampled paths. Look at [the final ISA counts](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/gfx1151-isa.json).

Staggering the starting K panel helped some narrow output cases. Extra fences, alternate load orders, different wave counts and a second LDS slot had mixed results. They remain tuning evidence. The lesson exposes one selector, with no shape search during inference.

## Explicit copy ownership

The [final lesson](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md) gives each shape a fixed tile. The copy atoms carry the transfer width. The thread and value layouts assign each input vector to a thread. The WMMA layout assigns its operands, output and channel scale. A fixed tile also determines the grid mapping and block size.

The tables here use `prep/final.py` from the [ownership archive](results/ownership.tar.xz). The lesson now lists each setting explicitly and uses one `lds_mode` for both panels. The 34 dispatcher assembly hashes in each of the [gfx1151](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/gfx1151-isa.json) and [gfx1100](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/gfx1100-isa.json) reports match the corresponding `adjacent` hashes in `naming/assembly.json`. The [original projection samples](results/ownership-timings.tar.xz) supply the estimates below. The [lesson measurements](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/README.md) use the current source.

**What changed in the timings?** The [ownership archive](results/ownership.tar.xz) contains the previous dispatcher, the final source and two paired runs. The first 33 cases are in `perf/compare.json` and the remaining 21 in `perf/intermediate.json`. They match the 54 workload shapes in the lessons. Each cell reports the median of the previous time divided by the final time within each replay round. Bold ratios pass the [win rule](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/README.md#timing-and-promotion-rule). The pooled 54-comparison rule and both individual runs use the seventh smallest ratio. These runs include the tile changes as well as the code rewrite.

| M | Output | QKV | QKVZ |
| ---: | ---: | ---: | ---: |
| 1 | 1.007× | 1.010× | 1.011× |
| 4 | 1.021× | 1.016× | 1.019× |
| 8 | 0.987× | 1.009× | 1.016× |
| 12 | **1.215×** | 1.048× | 1.045× |
| 16 | **1.215×** | 1.047× | 1.047× |
| 24 | **1.148×** | **1.089×** | **1.066×** |
| 32 | **1.138×** | **1.086×** | 1.039× |
| 48 | 1.022× | **1.065×** | 1.008× |
| 64 | 1.039× | 1.040× | 1.010× |
| 96 | **1.565×** | **1.220×** | **1.120×** |
| 128 | **1.725×** | **1.224×** | **1.139×** |
| 192 | 0.995× | 0.998× | 0.999× |
| 256 | 1.004× | 1.003× | 1.003× |
| 384 | 0.988× | 1.007× | 1.034× |
| 512 | 0.990× | 0.999× | 0.999× |
| 768 | 0.997× | 0.997× | 0.998× |
| 1024 | 0.994× | 0.998× | 1.003× |
| 2048 | 0.998× | 1.003× | 0.999× |

The final dispatcher passed the win rule in **14 of 54 cases**. The other 40 comparisons were inconclusive, including every size above M = 128. The previous dispatcher never cleared the reverse test. At M = 128, the output projection took 430.8 µs before and 249.0 µs after. QKV took 823.9 µs before and 678.6 µs after. At M = 1,024 the output projection took 2,061.7 µs before and 2,087.2 µs after. These measurements compare two implementations of lesson 03. Lesson 02 remains the reference for promotion.

**Which experiments affected the design?**

- The first tiled version lost time on the square M = 64 tile. The `geo` and `rect` runs led to a 64 × 128 tile for wider projections and a K start offset of 128 elements per neighboring column tile. The `med` and `wide` runs support one 128 × 128 × 128 tile for both M = 128 and M = 384.
- The small-row screens tested wave counts, operand ordering, LDS slots and split counts. The final `split16`, `split32` and `split64` tiles use one wave per part. At M = 24 and 32, a two-wave 32 × 16 block for the wider projections improved both QKV and QKVZ in the `choice` run.
- An early split-K exchange used `part_copy.retile(c_accum)`. That rearranged registers across the repeated M tiles. The one-hot check at M = 64 found 12,288 wrong entries out of 16,384 in the first panel. Giving the register iterator the exchange destination's layout preserved register order. All five one-hot windows then matched. The sources and results are in `isolate.py` and `tests/isolate.log`.
- Swizzling the tall 256 × 128 tile lowered LDS use from 55,296 to 49,152 bytes. It also used 256 VGPRs, 12 private bytes and two scratch loads and stores apiece in the sampled gfx1151 builds. The retained padded tile used 231 VGPRs with tensor scales and zero scratch. See `tests/geom-asm.log` and the [retained ISA audit](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/gfx1151-isa.json).

The archive preserves 17 complete reports with 1,262 implementation and workload pairs, including repeated controls. The reports match 283 named source files by SHA-256. The first broad tall-tile run ended before the QKVZ results were written. Its partial summaries are in `tests/tall-incomplete.log` and are excluded from the count. The five-way follow-up in `perf/tall.json` covers all three projections. The archived experiments specialize for their measured shapes.

The archive also retains the first complete run with shorter variable names in `naming/initial`. The `grouped` version gave separate names to the plans, per-thread copies and partitions. Moving each source partition next to its copy in `adjacent` preserved the matmul lesson's names and restored the original instruction order. The [ISA audit](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/inspect_isa.py) covers 34 dispatcher builds per target. Across gfx1151 and gfx1100, 14 of the 68 assembly files changed in the grouped version. All 68 were identical between the initial and adjacent versions. The exact hashes are in `naming/assembly.json`.

To check the [M = 32 walkthrough](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md#same-output-tile-different-owners), run the archived `thread32.py` probe. It applies the two copy plans and the WMMA partition to coordinate tensors on the GPU. The printed entries give the K part, local thread, first A and B coordinates and all accumulator coordinates of thread 32. The assertions cover the whole block in both cases, including the 2,048 partial and 512 complete sums. The expected traces are in `tests/thread32.log`.

Run from the repository root. Only the two timing commands need the checkpoint.

```bash
archive=$(mktemp -d)
tar -xJf experiments/fp8-w8a16-rdna3/results/ownership.tar.xz -C "$archive"
pixi run --locked python "$archive/thread32.py"
pixi run --locked python "$archive/benchmark.py" --snapshot --without-resident \
  --kernel original="$archive/prep/original.py" --kernel final="$archive/prep/final.py" \
  --m 1 8 16 32 64 128 256 384 512 1024 2048 --projections out qkv qkvz --rounds 11
pixi run --locked python "$archive/benchmark.py" --snapshot --without-resident \
  --kernel original="$archive/prep/original.py" --kernel final="$archive/prep/final.py" \
  --m 4 12 24 48 96 192 768 --projections out qkv qkvz --rounds 11
```

### Separate lane mapping from rounding

The first one-hot probe used scales from 1/64 to 23/64. For a code of `0xE5` (−52) and a scale of 21/64, the exact product −17.0625 lies halfway between two BF16 values. In a gfx1151 probe, changing the adjacent zero product's sign changed the observed unscaled FP32 bits from `0xC2500000` to `0xC2500001`. The two scaled results rounded to −17 and −17.125. Both satisfy the original FP32 tolerance. This occurred in both dispatcher versions. The archive includes `round.py` and `tests/round.log` with the accumulator probe.

[verify.py](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/verify.py) tests this rounding case separately. For exact copy checks it uses scale numerators 1 through 17. The product of a four-bit E4M3FN significand and 17 fits into eight BF16 significand bits. One-hot tests can therefore check every K position and every channel with zero tolerance, including split-K reductions, swizzled panels and partial M blocks.

## Reproduce a screen

Run from the repository root. These programs use FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385 in the locked environment. Pass `--snapshot /path/to/snapshot` to override the local Hugging Face cache or omit the flag for generated inputs.

```bash
exp=experiments/fp8-w8a16-rdna3
pixi run --locked python "$exp/sweep.py" boundaries --snapshot --m 1 4 8 9 12 16 17 24 32 > /tmp/fp8-boundaries.jsonl
```

[sweep.py](sweep.py) checks the full output of each candidate against FP32. It then shuffles the graph order on each round and writes one JSON record per projection and M. The default uses QKV then output, three layers per graph, five rounds and two graph replays per timing. Each line records configurations and microseconds per forward. The [initial archive](results/screens.tar.xz) contains the first 13 grids and source snapshots. The [prefill archive](results/prefill.tar.xz) contains the final two grids and their sources. The current sweep shares the lesson's [fixture loader](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/fixtures.py) and combines the two dot implementations.

| Grid | Additional arguments after `--snapshot` | Configurations × workloads tested |
| --- | --- | ---: |
| direct | `--m 1 32 128 512 --replays 1` | 64 |
| dot | `--m 1 4 8 16` | 216 |
| short | `--m 16 32` | 144 |
| medium | `--m 64 128 256` | 360 |
| large | `--m 512 1024 --replays 1` | 500 |
| pipeline | `--m 32 64 128 512 --replays 1` | 536 |
| boundaries | `--m 1 4 8 9 12 16 17 24 32` | 452 |
| split | `--m 32 64 128 --projections out qkv` | 270 |
| overlap | `--m 512 --replays 1` | 208 |
| finalists | `--m 64 128 256 512 1024 2048 --projections out qkv qkvz --replays 1` | 312 |
| rotate | `--m 256 512 1024 --projections out qkv qkvz --rounds 7 --replays 1` | 180 |
| fences | `--m 512 --projections qkv out qkvz --rounds 7 --replays 1` | 132 |
| occupancy | `--m 512 --projections qkv out qkvz --replays 1` | 198 |
| irregular | `--m 384 --projections qkv out qkvz --rounds 7 --replays 1` | 144 |
| clusters | `--m 512 --projections qkv out qkvz --rounds 7 --replays 1` | 102 |
| **Total** | Includes repeated shapes and schedules across grids | **3,818** |

Files use the grid name except `pipe.jsonl` for pipeline. The earlier `initial.jsonl` recorded the median of five samples per shape using a single warmed layer and three forwards per graph. Its unscaled BF16 timing is only context. Wall timing synchronized on the replay stream replaced an early GPU-event timer that sometimes returned zero or negative intervals. Invalid durations have no role in the lesson comparisons.

- [direct.py](direct.py) varies block M, block N, unroll, packed conversion and wave count. Its half conversion assumes finite inputs, with a compensating power of two in the epilogue.
- [dot.py](dot.py) varies rows, lanes per reduction, unroll, columns and waves. The `dotlut` records use the [packed byte lookup](lut.py).
- [staged.py](staged.py), [pipeline.py](pipeline.py) and [overlap.py](overlap.py) start with block M/N/K, waves M/N, LDS slot count and M grouping. The first appends direct-A mode. Pipeline adds XOR layout, unroll, early decode and optional split count. Overlap adds XOR layout, fence mode, lookahead and optional starting-panel stride.

## Inspect individual candidates

The [variant archive](results/variants.tar.xz) stores exact source bytes matched to the hashes in each `measurements.json`. Its archived benchmark driver supports the original kernel names. Use the working directory below to avoid overwriting any source files.

```bash
exp=experiments/fp8-w8a16-rdna3
archive=$(mktemp -d)
tar -xJf "$exp/results/variants.tar.xz" -C "$archive"
pixi run --locked python "$archive/benchmark.py" --snapshot --m 64 --projections qkv qkvz --rounds 6 \
  --kernel square="$archive/compare64/square.py" \
  --kernel fence="$archive/compare64/fence.py" \
  --kernel overlap="$archive/compare64/overlap.py"
```

This short command compares three of the ten M = 64 candidates. The full archive also includes the following records.

| Directory | What it preserves |
| --- | --- |
| `ablation` | Scalar and packed unroll screen, five rounds per seed and one replay at M = 1, 16, 64 and 512 |
| `trial1` | First complete lesson comparison with the original square schedule |
| `compare64` | M = 64 scheduling and geometry comparisons for QKV and QKVZ |
| `micro` | Last-panel barriers, ordering, lookup and decode experiments at M = 64, 512 and 1024 |
| `fp32-output` | A separate BF16 decode with FP32-output library matmul and a final scale pass. This was considerably slower on this installation than the two-stage BF16 comparison. |
| `rejected` | A high-byte selector that aliases magnitude 111 with 127. QKV failed correctness at M = 64 before any timing. |

## Follow-up on prefill

The [prefill archive](results/prefill.tar.xz) holds the 48-candidate M = 384 grid, the 34-candidate M = 512 instruction scheduling grid and the original benchmark reports before changing the wide tile. The M = 384 sweep resumed at the QKVZ projection after its first process ended. The two previously completed projections are preserved.

The four-way comparison in `trial/measurements.json` starts with the original wide schedule. `three` groups triples of row tiles where possible and staggers K. `stagger` changes only the K start and `group` changes only the grouping. The M = 384 paired medians for the original time divided by `stagger` were 1.43× on output, 1.12× on QKV and 1.08× on QKVZ. Adding three-way grouping to this schedule cleared the win rule on none of 12 projection and M combinations. Several of the wider shapes at M = 640 and 1,152 had inconclusive gains even from staggering. The dispatcher uses the simpler stagger for both 128-column prefill tiles. This is a tuning choice within lesson 03.

In the M = 512 screen, mode 28 interleaved groups of vector and matrix instructions. It shifted the QKV median from 2,531 to 2,481 µs but took the output projection from 960 to 1,054 µs. The output regression kept this schedule out of the dispatcher. Modes 14–29 in [overlap.py](overlap.py) vary both group width and instruction class.

## Additional correctness check at M = 2048

The [first extra run](results/extra-m.txt) stopped at the BF16 library control. On the third output projection, seed 619, row 1137 and channel 3994, the BF16 result was −0.00227356. The FP32 reference gave −0.00238895. One of 10,485,760 values missed the absolute-plus-relative tolerance. The independently predecoded and the per-forward decoded BF16 inputs produced identical library results. The fused kernels passed their own FP32 comparisons. The same row and channel also triggered the control check for the 1,152-row prefill experiment. Its four-way trial was repeated using only the fused candidates.

[check_control.py](check_control.py) reproduces this point, checks the full BF16 outputs for equality and records [FP64 dot products](results/control-2048.json) for both rounding conventions. The fused calculation scales the final sum. The library control first rounds the scaled weights. Keep the two references separate.

```bash
pixi run --locked python experiments/fp8-w8a16-rdna3/check_control.py
```

## All 94 FP8 matrices

[all_projections.py](all_projections.py) reads every FP8 matrix exactly once into a set of 52 independent projections. The 16 full-attention blocks each contribute QKV and output. Ten linear-attention blocks each contribute QKVZ and output. Within each stacked matrix the component scales match. The program checks coverage by layer, tensor name, shape and total bytes, then visits the projections in layer order.

Each timing covers a whole graph replay including synchronization. Each projection uses its own standard-normal BF16 activation matrix, seeded by 619, 2501 or 5393 plus the zero-based projection index. The graph omits attention and all other model work. Its outputs do not feed the next layer. Separate decode includes a BF16 matmul in the same graph. Resident BF16 starts with all 52 expanded matrices on the GPU.

The [paired run](results/all-projections.json) uses 11 interleaved rounds per seed. Bold ratios pass the [same win rule](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/README.md#timing-and-promotion-rule) with a budget for 18 comparisons. A separate [audit](results/all-audit.json) times only the fused path. All columns with times are medians in milliseconds. The estimate uses the three independently measured lesson 03 medians, `(26 × out + 16 × qkv + 10 × qkvz) / 1000`, converting µs to ms. The last column gives `(measured fused / estimate − 1) × 100%`.

| M | Fused ms | Separate ms | Resident ms | Separate / fused | Resident / fused | Estimate ms | Difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12.34 | 64.45 | 25.18 | **5.22×** | **2.04×** | 12.44 | -0.8% |
| 8 | 13.42 | 65.11 | 25.39 | **4.85×** | **1.89×** | 13.75 | -2.3% |
| 32 | 14.18 | 65.11 | 25.94 | **4.61×** | **1.84×** | 13.99 | +1.4% |
| 64 | 19.58 | 66.80 | 27.98 | **3.41×** | **1.42×** | 17.56 | +11.5% |
| 128 | 29.65 | — | — | — | — | 24.36 | +21.7% |
| 256 | 50.29 | — | — | — | — | 47.25 | +6.4% |
| 384 | 83.29 | 124.51 | 78.64 | **1.49×** | 0.94× | 78.75 | +5.8% |
| 512 | 105.25 | 141.57 | 100.02 | **1.36×** | 0.95× | 96.91 | +8.6% |
| 1024 | 199.27 | — | — | — | — | 190.57 | +4.6% |
| 2048 | 366.49 | — | — | — | — | 404.98 | -9.5% |

The largest absolute difference between the measured fused time and the estimate across ten row counts was 21.7%. At M = 1 the graph processes 2,831,155,200 weight bytes in 12.34 ms, about 229 GB/s of FP8 payload. At M = 512 the resident and fused paths took 100.02 and 105.25 ms respectively.

The dashes mark omitted controls. At M = 128, 256 and 1,024 the first run stopped comparing that shape when the resident output missed the tolerance. The follow-up audit repeated those sizes and added M = 2,048. The number of misses was 1, 1, 4 and 4 respectively, all at channel 3994 of an output matrix. Of these ten entries, nine also exceeded the same tolerance relative to a direct FP64 dot product of A and the scaled BF16 weights. Some entries recur across row counts. Both BF16 controls agreed exactly. The fused results passed their own FP32 check at every size. The primary lesson comparisons use a different set of layers and activations.

Channel 3994 has the [largest L2 norm](results/row-norms.json) among all 5,120 scaled BF16 weight rows in **each of the 26 output matrices**. Depending on the layer, its norm is 2.6 to 20.7 times the median row norm. The misses occurred where terms in this channel nearly cancel. The repeated channel and exact agreement between the two controls make this a useful stress case for future changes.

The first command below repeats the paired run. A failed numerical check records the affected shape in the JSON, skips its timing report and sets a nonzero exit code after all sizes. The second command compares the two controls for exact equality, records an FP64 dot product for every element outside the FP32 tolerance and times only the fused graph. Both modes verify the fused output and guard rows.

```bash
exp=experiments/fp8-w8a16-rdna3
pixi run --locked python "$exp/all_projections.py" > /tmp/fp8-all.json
pixi run --locked python "$exp/all_projections.py" --m 128 256 1024 2048 --audit-controls > /tmp/fp8-audit.json
pixi run --locked python "$exp/check_control.py" --channel-norms
```

### How much did the new dispatcher change the full graph?

The [paired replay](results/all-matched.json) measures the previous and final dispatchers on the same set of 52 independent projections. Each graph reads the same activations, FP8 weights and FP32 scales. Both use the unscaled FP8 values in the FP32 reference. The check covers every output and both guard rows before timing. No BF16 weight copy is allocated. The comparison covers all 18 M values in the lesson runs.

| M | Previous ms | Final ms | Previous / final | Lower statistic |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12.48 | 12.35 | 1.010× | 1.007× |
| 4 | 12.92 | 12.67 | 1.019× | 1.017× |
| 8 | 13.65 | 13.51 | 1.013× | 1.010× |
| 12 | 14.24 | 13.01 | **1.096×** | 1.093× |
| 16 | 14.22 | 13.02 | **1.093×** | 1.091× |
| 24 | 15.54 | 14.36 | **1.081×** | 1.072× |
| 32 | 15.77 | 14.55 | **1.083×** | 1.077× |
| 48 | 18.60 | 18.02 | 1.032× | 1.029× |
| 64 | 19.55 | 18.84 | 1.035× | 1.031× |
| 96 | 29.42 | 24.13 | **1.224×** | 1.216× |
| 128 | 33.94 | 26.00 | **1.304×** | 1.293× |
| 192 | 47.47 | 47.49 | 0.999× | 0.996× |
| 256 | 51.39 | 51.52 | 0.997× | 0.995× |
| 384 | 84.44 | 83.84 | 1.008× | 1.004× |
| 512 | 101.83 | 101.67 | 1.001× | 0.998× |
| 768 | 151.57 | 151.65 | 0.998× | 0.995× |
| 1024 | 199.49 | 199.56 | 0.999× | 0.996× |
| 2048 | 389.31 | 389.54 | 1.000× | 0.998× |

Bold ratios pass the win rule with 18 comparisons. The final dispatcher won at M = 12, 16, 24, 32, 96 and 128. The other 12 comparisons were inconclusive in both directions.

At M = 128 the independent full graph took 29.65 ms, 21.7% longer than the [three-shape estimate](#all-94-fp8-matrices) of 24.36 ms. In the paired run the previous graph took 33.94 ms and the final graph took 26.00 ms, a paired ratio of 1.304×. Use the paired run to compare dispatchers because absolute times vary between runs.

```bash
archive=$(mktemp -d)
tar -xJf experiments/fp8-w8a16-rdna3/results/ownership.tar.xz -C "$archive"
pixi run --locked python experiments/fp8-w8a16-rdna3/all_projections.py \
  --previous "$archive/prep/original.py" \
  --m 1 4 8 12 16 24 32 48 64 96 128 192 256 384 512 768 1024 2048
```

## Longer prefill

The wider projections can be checked independently of the output matrix. These [QKV](results/long-qkv.json) and [QKVZ](results/long-qkvz.json) runs use the same three layers per shape, activations, graph boundaries and tolerance as the lesson comparisons. Each run compares just the final dispatcher and both BF16 controls. Times are median milliseconds per projection. Bold ratios meet the win rule with six comparisons per run. Ratios are paired within each round before taking the median.

| Weight | M | Fused ms | Separate ms | Resident ms | Separate / fused | Resident / fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV | 2048 | 9.21 | 9.73 | 8.90 | 1.05× | 0.96× |
| QKV | 4096 | 21.45 | 20.95 | 19.74 | 0.97× | 0.93× |
| QKV | 8192 | 44.32 | 43.65 | 43.52 | 1.01× | 0.98× |
| QKVZ | 2048 | 12.35 | 12.11 | 11.14 | 0.99× | 0.90× |
| QKVZ | 4096 | 25.82 | 25.17 | 23.74 | 0.98× | 0.92× |
| QKVZ | 8192 | 51.35 | 51.35 | 50.82 | 1.01× | 0.99× |

All six workloads passed numerical validation. The fused path cleared the speed threshold in 0 of 6 comparisons against per-call decode and 0 of 6 against resident BF16. Keeping the weights in FP8 saves one byte per weight relative to resident BF16. At M = 2,048, QKV's paired median against per-call decode was 1.055×, but its three seed medians ranged from 0.986× to 1.063×. This case fell short of the repeatability requirement.

```bash
track=lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16
for name in qkv qkvz; do
  pixi run --locked python "$track/benchmark.py" --snapshot --separate \
    --kernel "03=$track/03-dispatch/solution.py" --projections "$name" \
    --m 2048 4096 8192 > "/tmp/fp8-long-$name.json"
done
```

### Did the ownership changes affect long prefill?

A second [QKV and QKVZ run](results/prefill-paired.json) interleaves the previous dispatcher, the final dispatcher and both BF16 controls. Each ratio divides the named time by the **final** time within the same round. The win rule counts 18 comparisons in this run. The first output row comes from `perf/compare.json` in the [54-case comparison](#explicit-copy-ownership). The [other two output rows](results/prefill-out.json) come from a two-comparison run. The output runs omit BF16 controls because the [control check](#additional-correctness-check-at-m--2048) failed at M = 2,048.

| Weight | M | Previous ms | Final ms | Previous / final | Separate / final | Resident / final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Output | 2048 | 4.44 | 4.46 | 0.998× | — | — |
| Output | 4096 | 7.84 | 7.85 | 0.999× | — | — |
| Output | 8192 | 16.78 | 16.75 | 1.000× | — | — |
| QKV | 2048 | 9.98 | 10.00 | 0.996× | **1.078×** | 1.001× |
| QKV | 4096 | 18.54 | 18.77 | 0.998× | 1.042× | 0.998× |
| QKV | 8192 | 41.02 | 40.95 | 1.004× | 1.005× | 0.985× |
| QKVZ | 2048 | 12.68 | 12.60 | 1.000× | 0.983× | 0.893× |
| QKVZ | 4096 | 25.38 | 25.03 | 1.012× | 0.966× | 0.929× |
| QKVZ | 8192 | 51.80 | 51.73 | 1.000× | 1.003× | 0.994× |

None of the nine paired comparisons established a speed advantage for either dispatcher. Both select the 256 × 128 tile with groups of four.

The final kernel beat separate decode on QKV at M = 2,048 in this run only. The result varied across runs, so it gives no reliable crossover point. The final kernel never cleared the threshold against resident BF16 in these six cases. Resident BF16 cleared the reverse test on QKVZ at M = 2,048. The remaining reverse comparisons were inconclusive.

```bash
archive=$(mktemp -d)
tar -xJf experiments/fp8-w8a16-rdna3/results/ownership.tar.xz -C "$archive"
pixi run --locked python "$archive/benchmark.py" --snapshot --separate \
  --kernel original="$archive/prep/original.py" --kernel final="$archive/prep/final.py" \
  --projections qkv qkvz --m 2048 4096 8192
pixi run --locked python "$archive/benchmark.py" --snapshot --without-resident \
  --kernel original="$archive/prep/original.py" --kernel final="$archive/prep/final.py" \
  --projections out --m 4096 8192
```

[Experiments](../README.md) · [FP8 W8A16](../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/README.md)
