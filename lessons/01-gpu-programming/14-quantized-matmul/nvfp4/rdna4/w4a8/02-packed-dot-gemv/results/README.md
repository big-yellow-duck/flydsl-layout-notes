# R9700 · Does FP8 dot4 improve small-M inference?

[The packed dot kernel](../README.md) avoids inactive WMMA rows. At M=1 both kernels still stream 44,564,480 bytes of weights and 5,570,560 bytes of scales. Even an ideal kernel needs about 78.4 µs at [640 GB/s](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html) once we include A, the multiplier and the output. The best measured times cluster near 84 µs.

## Matched runs

We used synthetic FP8 activations and packed NVFP4 layers on Radeon AI PRO R9700 (gfx1201) with FlyDSL 0.4.1. The down projection uses (N,K) = (5120,17408) and gate uses (17408,5120). Each method uses the same four seeds, tensor shapes, repacking, FP32 group scaling and BF16 output. Each row gives the lowest spill-free median for each kernel with prepared weights. The final two columns repeat those selected schedules with checkpoint repacking captured inside every replay of the multi-kernel pipeline. All times are µs per projection.

| Projection | M | Dot µs | WMMA µs | Dot % roof | WMMA % roof | Repack + dot µs | Repack + WMMA µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 83.71 | 84.04 | 93.6 | 93.3 | 1811.77 | 1822.71 |
| Down | 2 | 83.59 | 83.72 | 93.8 | 93.7 | 1786.61 | 1813.78 |
| Down | 4 | 84.08 | 83.89 | 93.4 | 93.6 | 1805.82 | 1798.98 |
| Down | 8 | 85.92 | 84.22 | 91.6 | 93.4 | 1804.66 | 1803.28 |
| Down | 16 | 92.45 | 85.12 | 85.5 | 92.8 | 1845.53 | 1794.73 |
| Gate | 1 | 83.70 | 84.17 | 93.7 | 93.1 | 1816.00 | 1812.67 |
| Gate | 2 | 84.03 | 83.98 | 93.4 | 93.4 | 1817.84 | 1785.08 |
| Gate | 4 | 84.88 | 84.31 | 92.6 | 93.2 | 1812.70 | 1791.08 |
| Gate | 8 | 84.94 | 85.06 | 92.8 | 92.7 | 1825.17 | 1779.15 |
| Gate | 16 | 97.46 | 86.22 | 81.4 | 92.0 | 1863.28 | 1788.15 |

![The lines show useful throughput divided by each kernel’s roof with prepared weights.](../../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/02-packed-dot-gemv/comparison.svg)

**Keep WMMA as the default for these projections.** At M=1 dot4 saves 0.33 µs on down and 0.47 µs on gate. Both differences are under 0.6%. At M=2–4 the lead changes with the shape. At M=8 WMMA leads down by 1.70 µs and the gate results differ by only 0.12 µs. Repacking on every call dominates the pipeline and there is no consistent end-to-end win for dot4.

At M=16 WMMA uses every row of the tile and wins by 7.33 µs on down and 11.24 µs on gate. Increasing the dot row tile from eight to sixteen helped gate, reducing the best time from 115.06 to 97.46 µs. Down still favored eight rows per tile. The dot kernel saves arithmetic on short batches but still needs four dot instructions per row per K16, plus the group scale and lane reduction.

## Two compute ceilings and one bandwidth limit

Count one useful multiply-add as two FLOPs and count each required byte once. Neither shape needs panel padding.

```text
F = 2 M N K
B = M K + N K / 2 + N K / 16 + 4 + 2 M N
I = F / B
roof (TFLOP/s) = min(compute ceiling, 0.640 × I)
useful TFLOP/s = F / (median µs × 10⁶)
```

The [dot probe](../peak.py) sustained **82.468 TFLOP/s** at 16 independent FP32 accumulator chains. It launches 1,024 blocks of 256 threads. Each thread runs 128 iterations of eight dot4 instructions per chain, then stores a checksum. We check the native instructions and result and take the median of 25 launches after ten warmups. This is an empirical compute ceiling. [Probe results](peak.csv) include 4, 8 and 16 chains. WMMA uses AMD’s [383 TFLOP/s dense FP8 matrix peak](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html).

Dot4 crosses the bandwidth line at 128.9 FLOPs per byte. The measured shapes span just 3.55–56.4 FLOPs per byte, so both models give the same bandwidth roof. The percentages measure useful work against an optimistic lower bound on traffic. Hardware counters would be needed to measure DRAM utilization. Repeated reads, K reductions, decode and scale instructions all cost time.

## Tuning and checks

The [dot tuner](../tune.py) starts with the original RDNA 3 schedules. It varies the number of rows sharing decoded weights, columns, lanes per column, waves, stage depth, cache policies and K unrolling. The extra sweep includes one K16 group per lane and 16-row tiles. The [WMMA tuner](../../01-fused-matmul/tune.py) sweeps the same M values again, including split-K and operand placement. Across ten shapes we measured 466 prepared dot trials and 161 prepared WMMA trials. We time 15 graph replays after six warmups with HIP events. The kernels run in separate sweeps. Small timing differences can reflect run-to-run variation and selection of the fastest candidate.

Every eligible graph checks all rows at 64 sampled channels per input against CPU checkpoint decoding. [Full verification](../verify.py) uses a different seed and every channel for the ten dot presets. All 698,368 BF16 outputs matched exactly on the seeded inputs. The ten presets used 35–95 VGPRs with zero spills and zero scratch traffic. The [ISA audit](audit.csv) checks for native `v_dot4_f32_fp8_fp8`, VGPR and SGPR spills, private bytes and scratch accesses. Custom schedules and compiler versions need their own checks.

[Summary](comparison.csv) · [Down dot](dot-5120.csv) · [Gate dot](dot-17408.csv) · [Extra down](extra-5120.csv) · [Extra gate](extra-17408.csv) · [Down WMMA](wmma-5120.csv) · [Gate WMMA](wmma-17408.csv)

## Reproduce from the repository root

```bash
base=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8
dot=$base/02-packed-dot-gemv
pixi run --locked python "$dot/peak.py"
for n in 5120 17408; do
    k=$((22528 - n))
    pixi run --locked python "$dot/tune.py" --n "$n" --k "$k" --csv "$dot/results/dot-$n.csv"
    pixi run --locked python "$dot/tune.py" --extra --n "$n" --k "$k" --csv "$dot/results/extra-$n.csv"
    pixi run --locked python "$base/01-fused-matmul/tune.py" --m 1 2 4 8 16 --n "$n" --k "$k" --csv "$dot/results/wmma-$n.csv"
done
pixi run --locked python "$dot/compare.py" --presets
pixi run --locked python "$dot/verify.py"
python3 tools/draw_nvfp4_dot.py
```

Omit `--presets` to regenerate just the comparison CSV. The figure generator requires Matplotlib. [Return to the lesson](../README.md)
