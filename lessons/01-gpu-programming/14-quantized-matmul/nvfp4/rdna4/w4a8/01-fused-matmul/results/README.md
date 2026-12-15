# R9700 · Repacked NVFP4 W4A8 roofline

We measured the [WMMA port](../README.md) on an AMD Radeon AI PRO R9700 (gfx1201) with FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. The seeded inputs use the [RDNA 3 projection dimensions](../../../../rdna3/w4a16/results/README.md). Down has (N,K) = (5120,17408) and gate has (17408,5120). These are synthetic activations, weights and scales.

These tables record the original eight-shape sweep. For the current presets see the [automatic-width retune](../../../../../../../../experiments/nvfp4-rdna4/auto-width/course/README.md). It includes the original M=128 and 512 shapes alongside the additional batch sizes. The M=1 and 16 schedules keep direct register staging.

## Prepared-weight kernel

The table measures repeated inference with the two 4D panels already prepared. The baseline runs the port with the schedule from the original 20-unit selector. The selected column gives the lowest eligible median in each sweep. All times are microseconds per GEMM, including the BF16 epilogue and any split-K work. Each throughput uses the logical matrix dimensions.

| Projection | M | Baseline µs | Selected µs | TFLOP/s | Ideal roof TFLOP/s | % of roof | VGPRs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 90.16 | 84.08 | 2.12 | 2.27 | 93.2 | 92 |
| Down | 16 | 90.57 | 85.12 | 33.51 | 36.09 | 92.8 | 93 |
| Down | 128 | 285.00 | 183.02 | 124.67 | 272.07 | 45.8 | 117 |
| Down | 512 | 811.40 | 742.08 | 122.99 | 383.00 | 32.1 | 101 |
| Gate | 1 | 104.41 | 84.29 | 2.12 | 2.27 | 93.0 | 91 |
| Gate | 16 | 86.92 | 86.10 | 33.13 | 35.95 | 92.1 | 91 |
| Gate | 128 | 296.63 | 180.97 | 126.08 | 264.32 | 47.7 | 101 |
| Gate | 512 | 717.19 | 715.15 | 127.62 | 383.00 | 33.3 | 195 |

![Each triangle is the selected kernel for one M. Circles show the inherited schedule for the same inputs.](../../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/roofline.svg)

The [AMD specifications](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html) give 383 dense FP8 matrix TFLOP/s and 640 GB/s peak bandwidth. Their intersection is 598.4 FLOPs per byte. Use decimal units and count one multiply-add as two useful FLOPs.

```text
F = 2 M N K
B = M K + N K / 2 + N K / 16 + 4 + 2 M N
I = F / B
ideal TFLOP/s = min(383, 0.640 × I)
observed TFLOP/s = F / (median_microseconds × 10^6)
```

The byte model counts A, packed W, block scales, one FP32 multiplier and the BF16 output. These projection dimensions need no panel padding. This optimistic bound excludes repeated reads, counters, split partials and intermediate traffic. It also excludes work on inactive rows and the cost of unpacking, per-group FP32 operations and synchronization. The percentages use this model and do not measure memory-controller utilization.

- At M1 and M16 the selected kernels keep A and B in registers. Down uses two workgroup-local K splits. Both projections reach over 92% of the ideal bandwidth roof.
- At M128 both winners use a 64 × 64 tile with four cooperating waves. Down pairs K16 weight loads and stages B in LDS. Gate stages both operands in LDS. Several fields change together, so this sweep does not isolate the gain from any one change.
- At M512 the ideal roof is compute-limited. Gate uses a 256 × 128 tile and eight waves, reaching 127.62 TFLOP/s. The 2 µs difference between the gate schedules falls within their timing ranges. There is substantial headroom below the matrix peak. A counter profile would be needed to separate memory stalls, decode and FP32 accumulation costs.

## Repack and matmul on every replay

These multi-kernel graphs start with the original checkpoint bytes, scales, multiplier and FP8 activations. Each replay performs the PyTorch nibble split, weight and scale panel copies and the WMMA launch through BF16 output. These are the appropriate measurements for a caller that cannot reuse panels.

| Projection | M | Baseline µs | Selected µs |
| --- | ---: | ---: | ---: |
| Down | 1 | 1813.45 | 1799.35 |
| Down | 16 | 1808.84 | 1804.41 |
| Down | 128 | 2002.65 | 1959.84 |
| Down | 512 | 2441.08 | 2480.05 |
| Gate | 1 | 1799.44 | 1799.25 |
| Gate | 16 | 1792.07 | 1794.69 |
| Gate | 128 | 2007.52 | 1943.98 |
| Gate | 512 | 2342.37 | 2349.91 |

Preparation dominates this path at small M. At M512 both selected schedules took longer with preparation included. The presets target reuse of prepared layers.

## Method and spill checks

[Tuning code](../tune.py) tests the RDNA 3 selector with 20 and the device-reported multiprocessor count, then varies wave and tile geometry, register and LDS placement, stage depth, unrolling, split strategies, LDS layout and palette placement. It refines leading candidates with cache modifiers and traversal order. Each graph rotates through four seeded inputs. HIP events time 15 replays after six warmup replays. The sweep checks up to 32 rows × 64 columns per input against CPU checkpoint decoding. Each projection CSV includes every configuration field, minimum, median and maximum times.

The [full audit](../verify.py) uses a different seed, reconstructs weights from adjacent checkpoint nibbles and checks every BF16 output of each default schedule. It checks the generated assembly for native `v_wmma_f32_16x16x16_fp8_fp8`, zero VGPR and SGPR spills, zero private segment bytes and no scratch loads or stores. The current audit covers every shipped projection preset on this toolchain. Custom configurations and different compiler versions need their own check.

[Down trials](down.csv) · [Gate trials](gate.csv) · [Selected schedules and roofline](roofline.csv) · [Full checks and compiler metadata](audit.csv)

## Reproduce

Run from the repository root. The optional `--presets` flag on `roofline.py` updates both standalone programs with measured winners. Run the audit after updating the presets.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul
pixi run --locked python "$lesson/tune.py" --n 5120 --k 17408 --csv "$lesson/results/down.csv"
pixi run --locked python "$lesson/tune.py" --n 17408 --k 5120 --csv "$lesson/results/gate.csv"
pixi run --locked python "$lesson/roofline.py" --presets
pixi run --locked python "$lesson/verify.py"
python3 tools/draw_nvfp4_roofline.py
```

The figure generator uses Matplotlib. [Return to the kernel](../README.md)

[Continue to the large-M measurements](large/README.md) to compare fused FP8 WMMA with separate BF16 dequantization and torch.mm through M=8196.
