# MXFP4 matmul on gfx1151 · four LDS layouts

## Expanded staging sweep · which layouts to keep

**Use padding only as the default on gfx1151 when it fits. Keep the layout selectable for general-purpose kernels.** With a choice of tiles, padding only delivered the lowest held-out latency on **all eight** tested down and gate/up projection workloads. With tile and wave geometry fixed, it won **38 of 85** settings and took up to **2.18×** the time of the best layout. The choice depends on whether the dispatcher can also change the tile.

- **For a general tuner**, try baseline, padding only, and swizzle + padding when all fit. Selecting among those three landed within 2% of the fastest measured layout on **85/85** held-out comparisons. Swizzle only had two narrow wins and zero wins by more than 2% across all three seeds in this part of the sweep.
- **At the LDS limit**, keep both unpadded options available. In a separate `128×128×128` capacity test, swizzle only took **63.59 µs** versus **75.79 µs** for baseline. Both produced the same output and recorded 917,504 bank-conflict cycles. Scratch allocation was 0 versus 116 bytes per thread. The unpadded tile occupied the full 65,536 bytes, and eight-element padding would require 69,632 bytes. The launcher rejected both padded variants before launch.

### Cost of fixing one layout

These 85 comparisons hold the matrix, tile, wave mapping, staging path, and split count fixed. Each setting contributes equally. A penalty is the layout's median latency divided by the fastest median for that setting, minus one. “Within 2%” is a practical tolerance for comparing close times. The capacity test is reported separately.

| Fixed layout | Fastest / 85 | Within 2% / 85 | Geometric mean penalty | 90th percentile | Worst penalty | Worst case ID |
|---|---|---|---|---|---|---|
| Baseline | 10 | 19 | +54.3% | +199.5% | +256.1% | tile:30 |
| Swizzle only | 2 | 9 | +62.4% | +218.3% | +322.4% | mlp_down:71 |
| Padding only | 38 | 51 | +5.0% | +13.9% | +118.2% | registers:46 |
| Swizzle + padding | 35 | 52 | +8.9% | +37.1% | +97.2% | mlp_down:71 |

Two K128 settings on the same `256×512×1024` input illustrate why stage width alone is insufficient. On a `128×64×128` tile with A and B in LDS, padding only took **16.54 µs** and swizzle + padding took **28.42 µs**. On a `32×128×128` tile with A in registers, the same layouts took **76.80 µs** and **35.19 µs**, respectively. [All 342 measured variants, with exact configs, timing-seed medians, LDS counters, and allocations](four-lds-layouts-expanded-gfx1151.csv)

### How many layouts does the tuner need?

For each setting, the first two timing seeds select the lowest-median permitted layout. The third seed evaluates that selection against the fastest of all four on that seed. The fixed rules use no timing data to select a layout.

| Permitted layouts or fixed rule | Within 2% / 85 | Geometric mean penalty | Worst penalty |
|---|---|---|---|
| Fixed padding only | 51 | +4.9% | +117.6% |
| Combined at K16/K32, padding only otherwise | 65 | +3.3% | +117.6% |
| Tune padding only or combined | 77 | +1.2% | +24.3% |
| Tune baseline, padding only or combined | 85 | +0.1% | +1.8% |
| Tune all four | 84 | +0.2% | +4.5% |

Allowing a fourth candidate can change which near-tie wins in the selection batches. The four-option tuner’s larger held-out maximum reflects that selection variability. These held-out batches use the same GPU and inputs.

### Projection results after choosing the tile

Each column independently selects its best tested schedule using the first two timing seeds. The table gives fused latency on the third seed. The **selected** columns show the joint tile and layout choice made before measuring that seed. Down uses `(N,K) = (5120,17408)`. Gate/up uses `(34816,5120)`. Both use synthetic packed weights at the projection dimensions.

| Projection | M | Tested schedules | Baseline (ms) | Swizzle only (ms) | Padding only (ms) | Swizzle + padding (ms) | Selected layout on first two seeds | Selected tile M×N×K |
|---|---|---|---|---|---|---|---|---|
| down | 16 | 3 | 0.428 | 0.430 | 0.415 | 0.426 | Padding only | 16×64×64 |
| down | 128 | 2 | 1.166 | 1.253 | 0.761 | 0.936 | Padding only | 128×128×64 |
| down | 512 | 4 | 4.124 | 4.123 | 2.322 | 2.510 | Padding only | 256×128×64 |
| down | 513 | 2 | 7.701 | 7.848 | 3.365 | 3.449 | Padding only | 256×128×64 |
| gate_up | 16 | 3 | 0.914 | 0.901 | 0.762 | 0.809 | Padding only | 16×128×64 |
| gate_up | 128 | 2 | 2.422 | 2.347 | 1.409 | 1.552 | Padding only | 128×128×64 |
| gate_up | 512 | 4 | 8.442 | 8.664 | 4.959 | 5.114 | Padding only | 256×128×64 |
| gate_up | 513 | 2 | 12.790 | 12.991 | 7.101 | 7.337 | Padding only | 256×128×64 |

### Did the winners spill registers?

All eight projection winners in the table above reported zero vector-register (VGPR) and scalar-register (SGPR) spills. For the 85 fixed schedules, taking the fastest median among baseline, padding only, and swizzle + padding gave **74 spill-free winners and 11 with VGPR spills**. All 85 reported zero SGPR spills. These counts come from the cached kernels’ compiler metadata.

For example, at `registers:46` (A in registers, tile `32×128×128`), swizzle + padding won at 35.19 µs despite 142 reported VGPR spills and 444 scratch bytes per thread. The other two allowed layouts took 59.05 µs for baseline and 76.80 µs for padding only. Use latency to select the winner and spill counts to investigate its performance.

### Coverage and verification

The expanded sweep added 33 A-and-B-in-LDS settings and 21 A-in-registers settings on `(M,N,K) = (256,512,1024)`, nine partial-tile split-K settings on `(129,259,1056)`, and 22 projection settings. Per-group tiles ranged from 16 to 256 rows and from 32 to 256 columns, with stage widths 16, 32, 48, 64, 80, 96, and 128. The edge cases exercised 1×2, 2×1, and 2×2 independent wave groups. The tables below the expanded sweep preserve the original nine settings, including K256. The fixed-layout averages describe this sample of shapes and carry no production traffic weighting.

All **340 four-way variants** and both legal capacity variants passed the independent CPU FP32 reference, output guard, and sign-flipped/restored graph-replay checks. Outputs matched bit-for-bit across layouts for each setting. Three shuffle seeds (991, 992, 993) each ran five randomized batches and two graph replays per layout per batch. Replays contained four fused calls for the geometry and edge sweeps and two for the projections. The reported latency is the median of the 15 per-call batch means. Counters are medians of three separately profiled dispatches. One empty counter sample prompted a repeat of its four-layout case. Every dispatch in the reported capture had positive indexed LDS activity.

The experiment used the lesson kernel with padding set to either zero or eight for every staged operand, and row bits 0 and 2 exchanged at every stage width in the swizzled variants. The copy width and lane ownership were fixed within each case. The CSV includes the two-seed selection median and the third-seed latency so the policy comparison can be checked independently. Projection candidates came from the earlier schedule sweep. [Source schedules](lesson04-lds-gfx1151.json) · [Lesson kernel](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/05-lds-bank-conflicts/solution.py)

## Original nine-schedule comparison

**Swizzle + padding lowered median latency against the baseline on eight of nine schedules. Padding alone was fastest on the large K64 tile.** On the down-projection shape `(M,N,K) = (512,5120,17408)`, the baseline took 7.122 ms, swizzle only took 9.624 ms, padding only took 2.415 ms, and swizzle + padding took 4.361 ms. Both padded variants had zero bank-conflict cycles. Adding the swizzle raised latency by 80.6% and scratch allocation from 0 to 248 bytes per thread.

### What changed between the four runs

| Layout | Extra BF16 elements per LDS row | Physical row order within each group of eight |
|---|---:|---|
| Baseline | 0 | 0, 1, 2, 3, 4, 5, 6, 7 |
| Swizzle only | 0 | 0, 4, 2, 6, 1, 5, 3, 7 |
| Padding only | 8 | 0, 1, 2, 3, 4, 5, 6, 7 |
| Swizzle + padding | 8 | 0, 4, 2, 6, 1, 5, 3, 7 |

Both staging stores and WMMA fragment reads use the same physical address, `physical_row × (stage_k + padding) + k_in_row`, in BF16 elements. The experiment applied the selected layout at **every** stage width to **every** operand staged in LDS. The K48 and K96 schedules keep A in registers, so only B uses the selected layout there. Lane ownership and fragment copy width were fixed within each comparison. [Lesson kernel](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/05-lds-bank-conflicts/solution.py)

### Fused matmul latency

Median microseconds per matmul, including weight decode. Bold marks the lowest measured median in each row. At K32 the padded layouts are effectively tied at 12.40 and 12.39 µs.

| Schedule | Baseline | Swizzle only | Padding only | Swizzle + padding |
|---|---:|---:|---:|---:|
| K16 | 14.94 | 15.39 | 15.01 | **14.57** |
| K32 | 14.17 | 14.45 | 12.40 | **12.39** |
| K48, B in LDS | **13.74** | 14.17 | 13.88 | 13.99 |
| K64 | 19.23 | 19.26 | **11.88** | 11.95 |
| K96, B in LDS | 30.04 | 29.15 | **28.28** | 29.09 |
| K128 | 18.99 | 21.11 | **11.66** | 12.13 |
| K256 | 20.82 | 21.34 | 15.66 | **14.73** |
| K64, edge | 6.74 | 6.78 | 5.96 | **5.82** |
| K64, large tile | 7,121.66 | 9,624.16 | **2,414.90** | 4,361.39 |

### LDS bank-conflict cycles per dispatch

Each cell is the ROCprofiler `SQC_LDS_BANK_CONFLICT_sum` count. All three samples for each cell agreed and had positive indexed LDS activity.

| Schedule | Baseline | Swizzle only | Padding only | Swizzle + padding |
|---|---:|---:|---:|---:|
| K16 | 65,536 | 90,112 | 24,576 | 0 |
| K32 | 196,608 | 221,184 | 24,576 | 0 |
| K48, B in LDS | 33,792 | 50,688 | 16,896 | 16,896 |
| K64 | 458,752 | 458,752 | 0 | 0 |
| K96, B in LDS | 101,376 | 107,008 | 5,632 | 0 |
| K128 | 458,752 | 458,752 | 0 | 0 |
| K256 | 458,752 | 458,752 | 0 | 0 |
| K64, edge | 64,512 | 64,512 | 0 | 0 |
| K64, large tile | 389,939,200 | 389,939,200 | 0 | 0 |

At K16 and K32, swapping rows eliminated the remaining conflicts in the padded tile. At K48, six eight-value words fit in each B row, and both padded layouts still recorded 16,896 conflict cycles. At K96, swizzle + padding reached zero conflicts, while padding alone had the lower latency.

### Scratch allocation

ROCprofiler scratch bytes per thread. For the large K64 tile, both padded layouts used 55,296 LDS bytes per workgroup and executed 16,015,360 LDS instructions per dispatch. The scratch allocation distinguishes the two generated kernels.

| Schedule | Baseline | Swizzle only | Padding only | Swizzle + padding |
|---|---:|---:|---:|---:|
| K16 | 0 | 0 | 0 | 0 |
| K32 | 0 | 0 | 0 | 0 |
| K48, B in LDS | 0 | 0 | 0 | 0 |
| K64 | 0 | 0 | 0 | 0 |
| K96, B in LDS | 168 | 164 | 160 | 164 |
| K128 | 0 | 60 | 0 | 32 |
| K256 | 16 | 32 | 212 | 36 |
| K64, edge | 0 | 0 | 0 | 0 |
| K64, large tile | 0 | 596 | 0 | 248 |

### Workloads and measurement

| Schedules | Matrix M×N×K | Workgroup tile M×N | Waves M×N | K splits |
|---|---|---|---|---:|
| K16 through K256 | 128×256×1024 | 32×64 | 1×2 | 1 |
| K64, edge | 65×131×160 | 32×64 | 1×2 | 2 |
| K64, large tile | 512×5120×17408 | 256×128 | 2×4 | 1 |

- **Environment.** AMD Radeon 8060S (gfx1151), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385. All schedules used one wave group and K unroll 1.
- **Inputs.** Seed 41 produced synthetic BF16 activations, packed MXFP4 bytes, and E8M0 scale bytes. Each set of four layouts consumed the same input tensors and wrote a BF16 output.
- **Timing.** All four layouts ran in the same timing sweep. Three shuffle seeds (991, 992, 993) each gave seven batches. A batch measured each layout over three graph replays, with eight fused calls per replay. The tables use the median of the 21 batch means. ROCprofiler counters came from a separate run. [Graph timing code](../../../lessons/01-gpu-programming/14-quantized-matmul/benchmark.py)
- **Correctness.** All 36 layout/schedule combinations passed comparison against independently decoded weights and a CPU FP32 matmul rounded to BF16 (relative tolerance 0.016, absolute tolerance 0.03125). All four layouts produced bit-identical outputs within every schedule. Graph replay checks covered sign-flipped and restored weights and the output guard.
