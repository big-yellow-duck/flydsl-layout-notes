# 13 · Double-buffer the LDS stage

Lesson 12 prefetches the next packed B tile and the next A tile into registers before running WMMA on the current tile. With one LDS slot, a fast wave has to wait for every cooperating wave to finish reading that slot before it can overwrite it. With `lds_buffers=2`, the next tile has a separate destination. The same kernel supports shared A, shared B, both shared, and both direct to registers.

## Follow two slots through K

Take four K tiles of 256 elements each, a 64×32 output tile and four waves. Keep A in registers and put decoded B in fragment LDS. An N16/K16 fragment has padding, so the B tile uses `32 * (256 + 16) = 8,704` bytes. The second slot starts 8,704 bytes after the first. For multiple independent wave groups the outer slot stride spans all groups. Each group keeps its original layout within the slot.

![Read and publish slots across four K tiles](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/13-double-buffered-lds/layout.svg)

Prime slot 0 and synchronize. Prefetch K tile 1 into registers, compute tile 0 from slot 0, and publish tile 1 into slot 1. A barrier after publication lets every cooperating wave see the new tile. It also establishes that all waves have finished reading slot 0 before it is reused for tile 2. The final tile only needs to be consumed. At 20 K tiles the two-slot kernel executes 21 barrier waits per wave, including the final barrier, versus 40 with one slot.

```python
slot_index = relative_tile % buffers
```

Count tiles from the beginning of each split. Both A and B use the same slot index when staged through LDS. Register-resident operands keep their register pipeline. The launch validator counts the padded bytes of every allocated slot and wave group against the 64 KiB limit. The default config field is `lds_buffers=1`. The tuner compares buffer counts and skips duplicate register-only schedules and splits with just one K stage. On the R9700, 27 of the 88 measured folded-weight shapes select two slots. [Per-shape schedules and comparison with FlyDSL PR #1374](../../../../../../../experiments/rdna4-w4a8-prefetch/lesson13-gfx1201/README.md)

On the R9700, with identical checkpoint weights prepared before timing, changing only the buffer count at GDN B/A M=1024 reduced hot forward latency from 13.42 to 13.14 µs and evicted latency from 17.34 to 15.74 µs. [Timings, occupancy and instruction trace](../../../../../../../experiments/rdna4-w4a8-prefetch/aiter8835-gfx1201/lds-buffer-profile.md)

## Practice

For TODO 1, fill `slot_index` in `_lds_slot`. The first five slots for two buffers are `0, 1, 0, 1, 0`. The checker also runs the four operand placements, grouped and folded scales, partial tiles and independent wave groups, including a split that begins on an odd K tile. [Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/13-double-buffered-lds
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

Why is a barrier still needed after publishing tile 1?

<details><summary>Answer</summary>

A wave may need B words written into slot 1 by another wave. Waiting after publication makes those words visible before WMMA reads them.

</details>

[Previous](../12-panel-waves/README.md) · [Next](../14-tune-double-buffered-lds/README.md) · [RDNA 4 W4A8](../README.md) · [FlyDSL hybrid pipeline](https://github.com/ROCm/FlyDSL/blob/0556505ab5877ba66b794f73bf1a8cbd4f36a1a3/kernels/gemm/rdna4_mxfp4/hybrid.py)
