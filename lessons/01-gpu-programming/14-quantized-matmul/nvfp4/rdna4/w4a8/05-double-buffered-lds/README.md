# 05 · Alternate LDS slots

Adapt the [RDNA 3 MXFP4 buffer rotation](../../../../mxfp4/rdna3/w4a16/07-double-buffered-lds/README.md) to FP8 A, decoded FP8 B and K16 scales. The [previous kernel](../04-column-scaling/README.md) already prefetched the next tile into registers. With a single LDS slot it needed a barrier before overwriting data that other waves might still be reading.

## Trace K = 160

Use the 128 × 128 × 160 fixture. The weight panels are [2,3,64,32] and scales are [2,3,64,4]. A single block of four waves processes five K32 stages. Set `lds_buffers=2` on `NvFp4GemmConfig`. Each slot reserves 128 × 40 bytes for A, the same for padded B, and 128 × 2 bytes of block scales. The two slots occupy 20,992 bytes.

![Follow the read slot from K0 through K159](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/05-double-buffered-lds/trace.svg)

```python
load_stage(initial_tile_k + relative_tile)
compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
if fx.const_expr(LDS_BUFFERS == 1):
    lds_barrier()
publish_stage(_lds_slot(slot_tile, LDS_BUFFERS))
```

First publish stage 0 to slot 0. While waves consume it, the next load waits in registers. Publishing stage 1 writes slot 1. The barrier at the end of publication ensures every wave finished stage 0 before slot 0 can be reused for stage 2. With two unrolled iterations the compiler can resolve both slot offsets statically. The drain reads slot 0 for stage 4. Direct-register operands skip their LDS allocations.

## Measure both choices

At M=512 on R9700 down projection with a fixed 128 × 128 K32 tile, two slots took 629.886 µs versus 682.566 µs with one. Including repacking, the medians were 2389.262 and 2457.303 µs. All three held-out seeds improved. Larger tiles can spill or lose occupancy. Use `lds_buffers=2` to reproduce the fixed K32 case. The [wider search](../../../../../../../experiments/nvfp4-rdna4/auto-width/course/README.md) found a faster M=512 down schedule with one K64 slot, so that schedule ships as the default. [Held-out runs](../../../../../../../experiments/nvfp4-rdna4/results/columns.csv) · [Rejected schedules](../../../../../../../experiments/nvfp4-rdna4/README.md)

## Practice

Complete TODO 1 in [practice.py](practice.py). Compute `buffer_index` from the relative K tile and buffer count. The checker exercises the five-stage trace, odd tails, split-K and both one- and two-slot schedules. Compare your result with [solution.py](solution.py). Run both from the repository root.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/05-double-buffered-lds
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

Why count stages relative to the start of a split?

<details><summary>Answer</summary>

Each split initializes its own first slot at zero, even when the global K tile is odd.

</details>

[Previous](../04-column-scaling/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../06-tune-stages/README.md)
