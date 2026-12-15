# Can a single weight layout widen direct loads and still feed LDS?

**Keep the [lesson 07 panels](../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/07-single-pass-repack/README.md).** Grouping four words per lane reduced the number of loads, but small-M throughput barely changed after tuning. The new ordering also slowed the gate projection with LDS. The experiments here leave the lesson and its presets intact.

## Trace one channel

Each letter represents one 32-bit word of eight weights. A and B here are the first and second K8 halves of one K16 group. The number identifies the scale byte. For a channel owned by lanes 0 and 16, lane 0 needs the four A words and lane 16 needs the four B words.

| Panel | Physical word order within K64 | Direct loads per lane for K64 |
| --- | --- | --- |
| Lesson 07 | A0 B0 A1 B1 A2 B2 A3 B3 | 4 × 32-bit weights and 4 × 8-bit scales |
| [Four groups per lane](vec.patch) | A0 A1 A2 A3 B0 B1 B2 B3 | 1 × 128-bit weights and 1 × 32-bit scales |
| [Two groups per lane](pair.patch) | A0 A1 B0 B1 A2 A3 B2 B3 | 2 × 64-bit weights and 2 × 16-bit scales |

All three layouts use 2,048 weight bytes plus 256 scale bytes per N64 × K64 panel. Each variant keeps a single copy of its weights. The last two weight axes are [64,32], [128,16] and [256,8] respectively, so passing the wrong panel to the kernel fails the shape check. Scale panels, the nibble LUT, K16 scaling and the tensor multiplier stay unchanged.

For the four-group layout, checkpoint thread (row, group) writes its two four-byte words at row offsets `4 * group` and `16 + 4 * group`. For paired LDS staging at K64, one copy lane now receives four A words, its neighbor four B words. They publish the decoded K8 words at offsets 0, 16, 32, 48 and 8, 24, 40, 56 respectively. Scale bytes follow their original group indices. The [reader variant](reader.patch) keeps the physical order in LDS and changes the WMMA read strides instead.

## Small M on Radeon AI PRO R9700

The [preset ISA counts](presets.csv) for down M=1 show sixteen 32-bit loads and sixteen byte loads replaced by four 128-bit loads and four 32-bit loads. VGPRs fell from 93 to 89. The number of weight and scale bytes read stayed the same.

The [initial sweep](small.csv) covers 98 shape, layout and schedule combinations. It varies K depth, unrolling, wave groups, split-K and cache policy. The [confirmation](rotate.csv) rotates through three independent weights, scale panels and activations per graph replay. Each cell is the lowest median time in µs across the confirmed schedules for that layout and timing mode. The prepared and raw columns can select different schedules.

| Projection | M | Prepared 07 | Prepared four groups | Raw 07 | Raw four groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 84.547 | 84.561 | 208.522 | 208.068 |
| Gate | 1 | 84.668 | 84.654 | 207.095 | 207.562 |
| Down | 16 | 86.187 | 86.187 | 209.842 | 209.962 |
| Gate | 16 | 87.401 | 87.401 | 209.229 | 209.282 |

Down M=1 illustrates why retuning matters. With lesson 07's cache modifiers the four-group layout took about 90.5 µs prepared. Resetting both modifiers to zero brought it back to 84.561 µs. Both tuned layouts move roughly 593 GB/s of useful panel bytes at M=1. That estimate divides 50,135,040 bytes by the prepared time and excludes activations, output and cache effects.

## LDS and the gate projection

The [paired staging comparison](staging.csv) at gate M=4096 measured 4,668.762 µs prepared for lesson 07, 4,892.804 µs when permuting on the LDS write, and 5,096.925 µs when permuting on the read. The [traversal sweep](gate.csv) tried row groups of 1, 2 or 4 across the large and medium shapes, swizzled padding and disabling paired loads. At M=4096 the best prepared results were 4,677.121 and 4,890.283 µs. Changing traversal alone did not recover the loss.

The [three-seed depth comparison](depth.csv) tried the lesson preset, K64 with unroll two and K32 with two LDS buffers. Each layout kept its original preset in all three cases. Times are median µs across seeds.

| Gate M | Prepared 07 | Prepared four groups | Raw 07 | Raw four groups | Raw time increase |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 171.002 | 177.201 | 321.403 | 326.083 | 1.46% |
| 4096 | 4708.284 | 4940.125 | 4876.965 | 5110.327 | 4.78% |
| 8192 | 9487.328 | 9955.412 | 9658.329 | 10108.934 | 4.67% |

The [two-group version](pair.csv) preserves the paired LDS thread's two K16 groups and changes only word order within each K32 chunk. At gate M=128 it still increased prepared time by 3.56% and raw time by 2.69%. At down M=512 it saved 0.95% prepared and 0.64% raw. At gate M=8192 it cost 4.72% prepared and 5.06% raw. At M=8196 the split schedule cost 0.32% more from raw on down and 4.87% more on gate. Neither format justified replacing the shared panel layout.

## Reproduce

Run from the repository root on gfx1201. [run.py](run.py) applies the patches to temporary copies of lesson 07, keeping each generated kernel independent. The two-group and reader patches each build on the four-group patch. The generated scripts accept the same raw checkpoint inputs as lesson 07. Prepared panels are specific to each layout. Each timing command replaces its matching CSV.

```bash
trial=experiments/nvfp4-rdna4/lanes/run.py
for mode in check audit presets small rotate staging gate depth pair; do
    pixi run --locked python "$trial" "$mode" || break
done
```

Down uses (N,K) = (5120,17408) and gate uses (17408,5120). Both cards used here are R9700s. The two-group comparison ran on the second card with its own lesson 07 control. Compare variants within the same CSV. The control is named `solution`. The initial sweeps use seed 911. The rotate, depth and pair runs use seeds 1013, 1103 and 1201. For rotate, each seed starts three consecutive seeds and timings are divided by three.

Every variant gets the same synthetic checkpoint and FP8 activation values within each case. Prepared timings reuse that variant's panels. Raw timings capture the repack and the entire matmul in the same HIP graph. M=8196 includes both the main and tail WMMA launches. The [timing helper](../screen.py) shuffles replay order each round, discards three rounds, then reports the median of 15 GPU event timings.

The checker covers K16 through K128 stages, padding, split-K and double buffering. The [four-group](vec_audit.csv) and [two-group](pair_audit.csv) repackers match their CPU implementations byte for byte. The benchmark also inverts each permutation against lesson 07, checks full BF16 outputs against the control and checks sampled elements against an independent reference. All 450 timing rows had zero VGPR spills, SGPR spills, private segment bytes and scratch operations. The ISA audit rejects any schedule with these costs. Rows for the two-launch schedule report the maximum of the two kernels for each ISA field.

[Return to the WMMA experiments](../README.md)
