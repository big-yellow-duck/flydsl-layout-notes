# 06 · Tune K depth and LDS slots together

The [two-slot lesson](../05-double-buffered-lds/README.md) showed a gain at fixed K32. Does it survive a change in stage depth? Hold M=512, N=5120 and K=17408 on R9700. The repacked weight and scale panels are [80,272,64,32] and [80,272,64,4]. A 128 × 128 block uses 2 × 2 waves. The grid has four row tiles and 40 column tiles.

![Time for the previous preset and three candidate schedules](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/06-tune-stages/trace.svg)

The three candidates share a traversal group of four, K unroll of two and both operands in LDS. K32 needs 544 stages. K64 needs 272 and [automatically pairs the loads](../01-fused-matmul/README.md#automatic-weight-loads) on this tile. In the K64 case a lane copies 16 packed bytes and two scale bytes together for two neighboring K16 groups. They still receive distinct FP32 scales.

```python
config = NvFp4GemmConfig(
    128, 128, 64, 2, 2, 4, left_in_registers=False
)
```

## Read the held-out results

The [screening pass](../../../../../../../experiments/nvfp4-rdna4/results/retune.csv) tries six tile and staging combinations with each slot count. The [column-scaling rerun](../../../../../../../experiments/nvfp4-rdna4/results/columns.csv) uses three fresh seeds. Time the complete projection and also report the prepared kernel. The table gives medians of the per-seed medians in µs for down projection.

| K depth | Slots | Prepared | Repack and run |
| --- | ---: | ---: | ---: |
| 32 | 1 | 682.566 | 2457.303 |
| 32 | 2 | 629.886 | 2389.262 |
| 64 | 1 | 611.966 | 2384.342 |

For down, K64 saved about 18 µs on prepared inputs. The difference narrowed to 5 µs including tensor preparation. For gate at M=512, K64 with one slot took 596.205 µs prepared and 2368.341 µs with repacking. Two K32 slots were within 1 µs on prepared panels and took 2375.302 µs with repacking. The [automatic-width retune](../../../../../../../experiments/nvfp4-rdna4/auto-width/course/README.md) also selects one K64 slot for both M=512 shapes, with a lower unroll of one. You can still request `lds_buffers=2`. At M=4096 and 8192 the down preset keeps the lower K unroll of one from [lesson 04](../04-column-scaling/README.md). See the [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) for rerun commands.

## Practice

Complete TODO 1 in [practice.py](practice.py). Choose `selected`, the (K depth, slot count) key with the smallest value in `timings`. Check that the fixed-tile comparison selects (64,1). The checker runs its four-stage 128 × 128 × 256 example with a single block, then covers tails and reductions. Compare your result with [solution.py](solution.py). Run both from the repository root.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/06-tune-stages
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

Why does this comparison leave the cause of the K64 gain open?

<details><summary>Answer</summary>

Increasing K depth also enables paired loads and changes barrier frequency. Measuring those effects individually needs additional controls at the same depth.

</details>

[Previous](../05-double-buffered-lds/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../07-single-pass-repack/README.md)
