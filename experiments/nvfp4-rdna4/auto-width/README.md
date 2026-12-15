# Choose NVFP4 load width from the tile and wave count

**Keep 32-bit register loads and use 128-bit LDS loads where geometry and timing support them.** This experiment informed the [WMMA lessons](../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/README.md). The [course sweep](course/README.md) retunes each kernel independently.

The trials below use the [original lesson 07 kernel](../reproduce.py) as a fixed control. All variants keep the [64,32] weight and [64,4] scale panels. The [lane layout trial](../lanes/README.md) changed the panel order.

**All 14 tuned presets already make the same choice.** At M=1 and 16 each register lane reads its own four weight bytes and one scale byte. For M=128, 512, 4096 and 8192, each LDS copy lane reads sixteen weight bytes and two scale bytes. At M=8196 the bulk launch uses the wide copies and the last four rows use the register path. The instruction hashes match across policies for both projections in all these cases.

[Independent tuning of both LDS load widths](retune/README.md) found that 128-bit loads won at M=256, 384, 1024 and 2048 on both projections. The fastest schedules reduced raw time by 1.47–4.38% versus the best 64-bit schedules.

## Where the automatic choice matters

The [first patch](auto.patch) enables 128-bit LDS copies whenever lesson 07's existing shape checks permit them. N must cover complete blocks, the K stage must be divisible by 32 and K must be divisible by the product of the stage width, unroll factor and split counts. Other LDS tiles retain 64-bit weight loads. Direct register staging always uses 32 bits.

These are medians in µs on gfx1201 from [down](down.csv) with (N,K) = (5120,17408) and [gate](gate.csv) with (N,K) = (17408,5120). Only the load policy changes within each pair. Raw timings start from the NVFP4 checkpoint and include repacking.

| Projection | M | Prepared 07 | Prepared automatic | Raw 07 | Raw automatic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 64 | 297.775 | 226.708 | 448.403 | 369.736 |
| Gate | 64 | 132.121 | 118.721 | 273.856 | 262.856 |
| Down | 1024 | 1298.343 | 1327.983 | 1452.930 | 1472.117 |
| Gate | 1024 | 1286.972 | 1317.106 | 1442.387 | 1471.947 |

At M=96 both projections spilled 236 VGPRs with the unconditional wide choice. At M=384 down spilled 207. The ISA checks excluded these kernels from timing. M=1024 and 2048 use a 256 × 128 tile. Those shapes stayed spill-free but the wider loads made both projections slower.

## Count the copies before selecting the threads

Each K16 group holds eight packed bytes. A 128-bit copy takes two groups, so an N × K stage offers `tile_n * stage_k / 32` paired copies. Compare that with `32 * waves_m * waves_n` threads per wave group. In the schedules below each block has one wave group. M changes accumulator ownership and the number of blocks, while the B tile determines how many loads there are.

| Output tile | Stage K | Waves M × N | Threads | Paired copies | FP32 accumulators per thread |
| --- | ---: | --- | ---: | ---: | ---: |
| 64 × 64 | 32 | 2 × 1 | 64 | 64 | 64 |
| 128 × 64 | 32 | 2 × 2 | 128 | 64 | 64 |
| 128 × 64 | 32 | 2 × 1 | 64 | 64 | 128 |
| 96 × 64 | 32 | 2 × 1 | 64 | 64 | 96 |
| 96 × 64 | 64 | 2 × 2 | 128 | 128 | 48 |

The second row describes the problematic M=96 and down M=384 schedules. Only half the threads have a pair to load. Halving the thread count gives every thread a pair and doubles the per-thread accumulator count. Increasing K depth instead keeps the wave count and supplies more pairs.

The [guarded patch](guarded.patch) first requires a whole number of pairs per thread. It then restricts wide loads to tiles with at most 64 rows or 128 rows with K64. This second test is an empirical R9700 choice. The [down](guarded_down.csv) and [gate](guarded_gate.csv) reruns used fresh inputs. At M=64, the raw time fell 17.46% on down and 4.03% on gate. At M=48 it fell 17.57% and 4.41%. The guard restores the original 64-bit instructions where the unconditional version spilled.

## Match the wave count to the load width

The [down](threads_down.csv) and [gate](threads_gate.csv) sweeps recompile the original layout without a width flag. At M=64, even the 128-thread K32 experiment had zero spills. Giving every thread a pair at K64 reduced register usage from 202 VGPRs to 117 while retaining four waves.

For M=96, holding the 128 × 64 output tile and K32 fixed while reducing the workgroup from 128 threads to 64 eliminated the spills. That took 201 VGPRs per thread. The exact-fit 96 × 64 tile with K64 kept 128 threads busy and needed 128 VGPRs. The table shows prepared times in µs.

| M=96 schedule | Threads | VGPRs | Down | Gate |
| --- | ---: | ---: | ---: | ---: |
| Lesson 07, 128 × 64 K32, single groups | 128 | 128 | 244.789 | 244.736 |
| 128 × 64 K32, paired | 128 | 256 | Spilled | Spilled |
| 128 × 64 K32, paired | 64 | 201 | 306.163 | 208.616 |
| 96 × 64 K32, paired | 64 | 169 | 258.523 | 168.362 |
| 128 × 64 K64, paired | 128 | 152 | 194.828 | 176.589 |
| 96 × 64 K64, paired | 128 | 128 | 153.948 | 145.695 |

The [tuned patch](tuned.patch) uses four waves (2 × 2), N64 and K64 in all six new schedules. It picks 64 rows for M=64 and 96 rows for M=96. At M=384 it uses 96 rows for down and 128 for gate. It also extends the guarded K64 rule to the new 96-row tile. All six schedules have 128 paired copies for 128 threads.

## Confirmation on fresh inputs

The [down](tuned_down.csv) and [gate](tuned_gate.csv) runs compare lesson 07, the chosen tile with 64-bit loads, and the same tile with automatic 128-bit loads. These times include checkpoint preparation and output, in µs. The last column isolates the effect of load width on the chosen tile.

| Projection | M | Lesson 07 | New tile, 64-bit | New tile, 128-bit | Total saving | Width alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 64 | 447.604 | 275.722 | 255.655 | 42.88% | 7.28% |
| Down | 96 | 379.003 | 364.590 | 300.296 | 20.77% | 17.63% |
| Down | 384 | 735.553 | 675.286 | 657.299 | 10.64% | 2.66% |
| Gate | 64 | 277.897 | 252.376 | 246.456 | 11.31% | 2.35% |
| Gate | 96 | 392.325 | 305.270 | 293.870 | 25.10% | 3.73% |
| Gate | 384 | 683.728 | 656.861 | 645.741 | 5.56% | 1.69% |

Each selected kernel had zero VGPR or SGPR spills, zero private segment bytes and zero scratch instructions. These results cover the measured schedules on R9700. Other shapes can have different resource limits.

## Reproduce the comparisons

Run from the repository root. The [driver](compare.py) applies each patch to a temporary copy of lesson 07. Export a standalone Python file with the final rule and presets using the first two lines. The remaining commands run the checker and regenerate the corresponding CSVs.

```bash
driver=experiments/nvfp4-rdna4/auto-width/compare.py
pixi run --locked python "$driver" source --tuned > /tmp/nvfp4_auto.py
pixi run --locked python "$driver" check --guarded
for projection in down gate; do
    pixi run --locked python "$driver" "$projection"
    pixi run --locked python "$driver" "$projection" --guarded
    pixi run --locked python "$driver" "$projection" --threads
    pixi run --locked python "$driver" "$projection" --tuned
done
```

Down ran on the first Radeon AI PRO R9700 and gate on the second. All controls for a projection ran on the same card. Compare schedules within a CSV. Each graph rotates through three independent activation and checkpoint sets, seeded consecutively from the row's seed. Both kernels see identical inputs. Prepared graphs share their panels. Raw graphs run the same single-pass repacker before each matmul. The M=8196 graphs include both WMMA launches.

For each seed, shuffle graph order, run the same graph once before each timed replay, discard three rounds and take the median of 15 HIP event measurements. Divide by three for µs per projection. The tables report medians across three seeds. The untimed replay controls for whether a raw repack or prepared GEMM ran immediately before the measurement.

A timed row must pass a full BF16 output comparison with lesson 07 and a sampled reference check. The driver rejects spills, scratch instructions and nonzero private segment bytes before timing. Empty times identify rejected builds. The `isa` column is a shortened SHA-256 digest of the assembly body before `s_endpgm`. For the two-launch row, widths and hashes are listed in launch order and resource counts are maxima.

[Return to the WMMA experiments](../README.md)
