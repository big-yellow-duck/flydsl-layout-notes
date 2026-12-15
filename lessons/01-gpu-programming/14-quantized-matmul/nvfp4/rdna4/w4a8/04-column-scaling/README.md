# 04 · Scale one column fragment at a time

The [register probe](../03-compute-roofline/README.md) made the K16 scaling cost visible. In the [original kernel](../01-fused-matmul/README.md) the wave computes all column fragments for one K16 group before applying its channel scales. Here it computes one 16-column fragment, scales it and reuses its temporary storage.

## Follow lane 0

The 128 × 128 × 128 fixture launches one 128-thread block. Four waves divide the output 2 × 2. The A view is FP8 [128,128], the weight and scale panels are [2,2,64,32] and [2,2,64,4]. Two K64 stages each contain four K16 groups. For a 64 × 64 wave tile each lane owns four sets of 32 FP32 outputs. Each set covers four M atoms at eight slots per atom.

![Four sets of accumulator slots for a single lane](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/04-column-scaling/trace.svg)

For wave 0, lane 0, column fragment 2 takes its scale from channel 0 + 2 × 16 × 2 = 64. Its eight-byte fragment starts at B register element 16. Item 5 updates accumulator slot **69**. The temporary fragment has only 32 entries. The running result still has 128.

```python
piece.fill(0)
fx.gemm(mma_atom, piece, a_r_tile, b_piece, piece)
for item in fx.range_constexpr(slots_per_column):
    slot = _output_slot(col, item, slots_per_column)
    c_accum[slot] = fx.Float32(llvm.intr_fma(
        piece[item].ir_value(), block_scale.ir_value(), c_accum[slot].ir_value()
    ))
```

The kernel applies the group scale with one FP32 FMA per item and leaves tensor scaling at the BF16 store. Every WMMA configuration from this lesson onward uses this loop. The tile shape determines how many 16-column fragments the wave visits. A wave covering 16 columns visits one fragment, so there is no temporary storage to save by dividing it further. A wave covering 64 columns visits four. Both register and LDS paths supply the same operands to the loop.

## Why retune the tile?

On R9700 gate projection at M=4096, the change reduced VGPR use from 253 to 249. Across three seeds, throughput increased 4.4–5.5% with panels and 3.2–3.4% from the raw checkpoint. Gate also improved at M=8192. Applying the same change to the 256 × 128 down tile slowed the prepared kernel, even though VGPR usage fell. See [matched measurements](../../../../../../../experiments/nvfp4-rdna4/results/arithmetic.csv) and the [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md).

A [follow-up tuning sweep](../../../../../../../experiments/nvfp4-rdna4/README.md#can-retuning-make-column-scaling-win-on-down-projection) compared 24 configurations per strategy. The down schedules tested at M=4096 and 8192 used 128 × 128 K64, 2 × 2 waves, paired loads, plain LDS padding, K unroll 1 and M traversal group 4. This configuration used 248 VGPRs with no spills. The full-tile version spilled one VGPR at these settings. With each strategy tuned independently, column scaling cut latency by 3.2–3.4% with prepared panels and by 3.4% including the single-pass repack from lesson 07.

At M=128, [retuning gate](../../../../../../../experiments/nvfp4-rdna4/README.md#retuning-m128) matters too. Keeping the old geometry slowed the prepared kernel. The 128 × 128 K64 trial with traversal group 4 took 167.761 µs versus 182.962 µs for the original implementation, and 317.204 µs versus 327.203 µs including single-pass preparation. The [automatic-width retune](../../../../../../../experiments/nvfp4-rdna4/auto-width/course/README.md) selected a 128 × 64 K64 tile for both M=128 projections. The worked example keeps the original 128 × 128 tile to show four column fragments per wave.

## Practice

Complete TODO 1 in [practice.py](practice.py). Compute `slot_index` from the zero-based column fragment, item and slots per column. Check slot 69. The scaffold supplies the FP8 copies, WMMA and FMA. The checker also compares full BF16 outputs, split-K tails and guard rows. Compare your result with [solution.py](solution.py). Run both from the repository root.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/04-column-scaling
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

How many temporary FP32 slots are live per lane in one column fragment?

<details><summary>Answer</summary>

Four M atoms × eight values = 32. The compiler also needs storage for inputs, addresses and the running output.

</details>

[Previous](../03-compute-roofline/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../05-double-buffered-lds/README.md)
