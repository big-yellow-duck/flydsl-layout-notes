# Automatic weight loads in the RDNA 4 WMMA lessons

[Lesson 01](../../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/README.md#automatic-weight-loads) now derives the copy width from the schedule. Lessons 04–07 carry the same rule forward. Each lesson has its own R9700 presets because the scaling loop and staging code affect register allocation. The dot GEMV kernel and the register arithmetic probe do not stage these panels through LDS.

The [summary](summary.csv) covers 120 lesson, projection and M combinations. Every selected kernel had zero VGPR and SGPR spills, zero private segment bytes and zero scratch instructions. The selector chose 128-bit LDS loads in 118 cases. Lesson 01 retained the previous 64-bit loads for down M=4096 and 8192. The unchanged M=1 and 16 register presets and M=8196 split launches are outside this sweep.

## What changed

At M=512, the prepared-panel HIP graph medians in µs were as follows. Each row compares a kernel with its own previous default on identical inputs.

| Lesson | Down before | Down now | Gate before | Gate now |
| --- | ---: | ---: | ---: | ---: |
| 01 · Fused matmul | 686.980 | 608.005 | 656.834 | 595.127 |
| 04 · Column scaling | 722.876 | 599.368 | 658.731 | 571.583 |
| 05 · Double-buffered LDS | 640.568 | 595.675 | 655.997 | 568.116 |
| 06 · Stage tuning | 619.901 | 585.287 | 627.050 | 574.035 |
| 07 · Single-pass repack | 668.368 | 641.554 | 660.529 | 616.782 |

The lesson 01 down kernel spilled a VGPR on the 128 × 128 × 64 tile with four waves and unroll 1. All five traversal variants of that candidate failed the [ISA audit](01_down_isa.csv). It chose 128 × 64 × 128 with 230 VGPRs instead. After column scaling, [the same four-wave K64 tile](04_down_isa.csv) compiled without spilling. At fixed K32 the [two-slot example](../../results/columns.csv) still wins over a single slot. At M=512, expanding the search to both K depths and different unrolls favored a single K64 slot in lessons 05–07.

For [lesson 07](../../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/07-single-pass-repack/README.md), the table below includes the single-pass repack and BF16 output. Savings include tile and wave changes. The [earlier width comparison](../retune/README.md) separates those effects.

| M | Down before µs | Down now µs | Saving | Gate before µs | Gate now µs | Saving |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 226.816 | 225.576 | 0.55% | 222.750 | 215.203 | 3.39% |
| 48 | 446.325 | 253.230 | 43.26% | 276.884 | 240.577 | 13.11% |
| 64 | 448.965 | 256.043 | 42.97% | 281.484 | 246.670 | 12.37% |
| 96 | 392.858 | 309.177 | 21.30% | 395.152 | 288.657 | 26.95% |
| 128 | 336.790 | 337.564 | -0.23% | 333.391 | 321.698 | 3.51% |
| 256 | 528.792 | 484.165 | 8.44% | 539.021 | 467.726 | 13.23% |
| 384 | 736.222 | 659.314 | 10.45% | 685.823 | 616.009 | 10.18% |
| 512 | 819.969 | 791.395 | 3.48% | 817.478 | 769.784 | 5.83% |
| 1024 | 1482.763 | 1382.029 | 6.79% | 1480.847 | 1364.526 | 7.86% |
| 2048 | 2750.778 | 2594.083 | 5.70% | 2791.653 | 2580.343 | 7.57% |
| 4096 | 5067.032 | 5064.646 | 0.05% | 5097.781 | 5093.100 | 0.09% |
| 8192 | 10058.149 | 10060.604 | -0.02% | 10084.431 | 10085.579 | -0.01% |

Down M=128 and both projections at M=4096 and 8192 retained identical WMMA instructions in lesson 07. The small differences there show timing variation. The other 19 lesson 07 cases improved in both metrics. The earlier lessons optimize prepared time. Their raw medians rose by 0.28% at lesson 01 down M=32 and by 0.44–0.46% at gate M=64 in lessons 01 and 04–06. The gate case saved 7.29–8.53% with prepared weights.

## How the sweep works

- Each projection ran on its own Radeon AI PRO R9700 (gfx1201) with FlyDSL 0.4.1. Down uses (N,K) = (5120,17408) and gate uses (17408,5120). The [reconstruction helper](../../reproduce.py) applies the five incremental patches here to the pinned lesson 01 revision to recover each original control. Tags starting with `old` name the first M using that schedule. The `m` column always gives the actual timed M.
- [sweep.py](sweep.py) varies tile dimensions, stage depth, waves, traversal, unroll, activation placement and, where available, LDS slots. It audits generated instructions before timing. It checks complete outputs against the previous kernel and independently decodes sampled reference elements from checkpoint bytes.
- The screen uses one input set. Three confirmation seeds each rotate three input sets in one graph. The finalists include the three fastest eligible prepared candidates, the previous schedule, its automatic counterpart when eligible and the [earlier prototype winner](../retune/summary.csv) where applicable in lesson 07. The harness shuffles the graphs and replays each once immediately before its timed replay. It discards three rounds, takes the median of 15 HIP event measurements per seed and reports the median across seeds.
- [select_presets.py](select_presets.py) selects prepared time for lessons 01 and 04–06 and raw time for lesson 07. It retains an identical control binary within 1% of the best time. For lessons 05 and 06, a row reuses timings only when the screened candidates and control have matching instruction hashes. The `timed_lesson` column identifies the source. These timings are tuning results on this GPU, with no independent statistical holdout.

| Lesson | Down ISA | Down timings | Gate ISA | Gate timings |
| --- | --- | --- | --- | --- |
| 01 | [ISA](01_down_isa.csv) | [Times](01_down_times.csv) | [ISA](01_gate_isa.csv) | [Times](01_gate_times.csv) |
| 04 | [ISA](04_down_isa.csv) | [Times](04_down_times.csv) | [ISA](04_gate_isa.csv) | [Times](04_gate_times.csv) |
| 05 | [ISA](05_down_isa.csv) | [Times](05_down_times.csv) | [ISA](05_gate_isa.csv) | [Times](05_gate_times.csv) |
| 06 | [ISA](06_down_isa.csv) | [Times](06_down_times.csv) | [ISA](06_gate_isa.csv) | [Times](06_gate_times.csv) |
| 07 | [ISA](07_down_isa.csv) | [Times](07_down_times.csv) | [ISA](07_gate_isa.csv) | [Times](07_gate_times.csv) |

Run the first command from the repository root to verify both standalone programs against the saved winners. The loop repeats the search and replaces the CSVs. A fresh run can select different schedules.

```bash
trial=experiments/nvfp4-rdna4/auto-width/course
pixi run --locked python "$trial/select_presets.py" --check
for step in 1 4 5 6 7; do
    pixi run --locked python "$trial/sweep.py" "$step" down
    pixi run --locked python "$trial/sweep.py" "$step" gate
done
pixi run --locked python "$trial/select_presets.py"
```
