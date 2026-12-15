# Retuning 64-bit and 128-bit LDS loads independently

**The 128-bit schedules won on all eight projection shapes after retuning.** On R9700, starting from the checkpoint, they took 1.47–4.38% less time than the best 64-bit schedules in the search. The improvement over the original lesson 07 schedules was 5.77–13.50%. That larger number includes changing the tile and workgroup.

The earlier [fixed-tile comparison](../README.md#where-the-automatic-choice-matters) found a slowdown on the 256 × 128 × 64 tile with eight waves. At M=1024 and 2048, both widths favored 128 × 128 × 64 with four waves. Each stage offers 256 paired copies. The new workgroup has 128 threads, giving each thread two 128-bit copies. All selected schedules use the original lesson 07 panels.

## End-to-end HIP graph medians

Times in µs include the repack and the BF16 output. The 64-bit and 128-bit columns each use their best confirmed schedule. The last column compares the two widths on identical geometry, using the 128-bit winner's tile, wave count, traversal and unroll. The [summary](summary.csv) also gives prepared-panel results, exact schedules and seed counts.

| Projection | M | Lesson 07 | Best 64-bit | Best 128-bit | Saving vs best 64-bit | Saving at fixed geometry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 256 | 524.993 | 491.499 | 482.352 | 1.86% | 12.95% |
| Down | 384 | 737.687 | 676.926 | 664.460 | 1.84% | 1.84% |
| Down | 1024 | 1506.042 | 1424.161 | 1403.160 | 1.47% | 2.40% |
| Down | 2048 | 2789.683 | 2696.109 | 2628.628 | 2.50% | 2.50% |
| Gate | 256 | 547.020 | 485.167 | 473.193 | 2.47% | 3.74% |
| Gate | 384 | 688.035 | 644.874 | 619.674 | 3.91% | 3.91% |
| Gate | 1024 | 1499.739 | 1443.751 | 1383.377 | 4.18% | 4.79% |
| Gate | 2048 | 2814.250 | 2736.463 | 2616.569 | 4.38% | 4.38% |

Down M=256 was the closest call in the first sweep. Prepared inputs favored 64-bit loads by about 0.6% and raw inputs favored 128-bit loads by about 0.7%. The follow-up added K128 to the 128 × 64 tile. On that tile the wide loads saved 12.95% from raw weights. Allowing the 64-bit kernel to pick K64 reduced the difference to 1.86%. At gate M=256, the best prepared schedule used K128 and the best raw schedule used K64. The exported presets optimize raw time.

The eight final raw winners beat the corresponding 64-bit winners on every confirmation seed. Prepared time also favored 128-bit loads after independent tuning, by 2.27–5.07%. This result applies to the measured R9700 shapes. Forcing wide loads on every legal LDS tile still caused regressions and spills. Direct register loads remain 32 bits.

## Search and verification

The [driver](../retune.py) uses the lesson 07 kernel and the same input values for both widths. Down uses (N,K) = (5120,17408) and gate uses (17408,5120). Each projection ran on its own Radeon AI PRO R9700. Compare variants within the same run.

- The first sweep tried 36 geometries per width, varying output tile, wave arrangement, K depth, unroll, traversal, LDS slots and padding. Two wide configurations spilled on both projections. The 256 × 128 × 32 tile used eight waves and the 128 × 64 × 32 tile used four. Each provided half a paired copy per thread. Both were excluded before timing.
- The focused M=256 search ran 20 geometries per width, including both original controls. It varied activation placement, traversal, unroll, wave layout and K depth around the 128 × 64 tile. All 40 builds per projection passed the ISA audit.
- At each M, each width nominated its top two schedules for prepared inputs and its top two for raw inputs. Both widths ran on the union of those schedules and the baseline wherever they were spill-free. The initial screens used one seed. Confirmation used three fresh seeds in the first sweep and five in the focused run. Each confirmation replay rotated three input sets. M=256 in the table uses the focused run.
- The harness shuffled graph order and ran an untimed replay of the same graph before each timed replay. After three warmup rounds it took the median of 15 GPU event measurements per seed, divided by the number of input sets. The fastest median across seeds determines each winner. The seed counts describe those comparisons, with no separate statistical holdout.
- Each timed graph had to match the complete lesson 07 BF16 output and sampled reference elements exactly. The profiler rejected nonzero VGPR spills, SGPR spills, private segment bytes or scratch instructions. The exported width policy reproduced the selected instruction hashes and register metadata for all eight shapes. A fresh seed checked the exported panels and sampled outputs.

| Run | ISA and geometry | Screening times | Confirmation times |
| --- | --- | --- | --- |
| Down | [ISA](down_isa.csv) | [Screen](down_screen.csv) | [Confirmation](down_confirm.csv) |
| Gate | [ISA](gate_isa.csv) | [Screen](gate_screen.csv) | [Confirmation](gate_confirm.csv) |
| Down M=256 | [ISA](down_256_isa.csv) | [Screen](down_256_screen.csv) | [Confirmation](down_256_confirm.csv) |
| Gate M=256 | [ISA](gate_256_isa.csv) | [Screen](gate_256_screen.csv) | [Confirmation](gate_256_confirm.csv) |

The [course sweep](../course/README.md) now applies this policy throughout the WMMA lessons. The prototype commands below use the original lesson 07 source reconstructed from the recorded patches.

## Run the prototype

[export.py](export.py) builds on the earlier guarded prototype and applies the [measured presets](presets.patch) in a temporary directory. The exported Python file is standalone. These commands run from the repository root.

```bash
trial=experiments/nvfp4-rdna4/auto-width
pixi run --locked python "$trial/retune/export.py" > /tmp/nvfp4_retuned.py
pixi run --locked python "$trial/retune/export.py" --check down
pixi run --locked python "$trial/retune/export.py" --check gate
```

To repeat the search and replace the recorded CSVs, run the following. The worker processes compile in parallel and finish before timing starts. The [summary checker](summarize.py) verifies that every safe screening configuration and eligible finalist has results. The preset patch records this run's winners. The export checks flag any mismatch with newly selected schedules.

```bash
for projection in down gate; do
    pixi run --locked python "$trial/retune.py" "$projection" --workers 8
    pixi run --locked python "$trial/retune.py" "$projection" --workers 8 --focus
done
pixi run --locked python "$trial/retune/summarize.py"
```
