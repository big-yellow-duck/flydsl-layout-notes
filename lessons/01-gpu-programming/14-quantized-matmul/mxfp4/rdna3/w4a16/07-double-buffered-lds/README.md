# 07 · Double-buffer the LDS stage

The repacked kernel prefetches the next A tile and split-nibble B words into registers before it runs BF16 WMMA for the current K tile. With one LDS slot, all cooperating waves must finish reading before any wave can overwrite the slot. With two slots, a wave can publish the next tile to the other slot as soon as it finishes computing. The barrier after publication makes the new tile visible to all its readers. [Repack MXFP4 weights once](../06-repacked-weights/README.md)

## Follow three K tiles

Use BF16 `A[33,96]` and word-major MXFP4 weights `words[12,67,4]` with `scales[3,67]`. Each group covers a 32×64 output tile with four wave32s. With one K split, four 128-thread workgroups cover the output. Follow the first group through its three K32 stages.

Both A and decoded B use padded BF16 rows of 40 elements. Slot 1 is 2,560 bytes past A's slot 0 and 5,120 bytes past B's slot 0. Each extra slot spans all wave groups. If A is held in registers, only B occupies the slots.

![The first workgroup consumes K tiles 0, 1, and 2 from LDS slots 0, 1, and 0. Each publication precedes a barrier.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/07-double-buffered-lds/layout.svg)

1. **Prime.** Prefetch K positions 0–31, decode B with the scaled BF16 lookup from lesson 06, publish to slot 0, and wait at the publication barrier.
2. **Advance.** Prefetch K positions 32–63 into registers, compute from slot 0, then publish to slot 1. The publication barrier also ensures all waves have finished reading slot 0 before it is reused for K positions 64–95.
3. **Drain.** Consume the last tile from slot 0. Output row 0 selects K positions 1, 33, and 65. In channel 1 their nibbles are 3, 4, and 5 with scale multipliers 0.5, 1, and 2. The three BF16 weights are 0.75, 2, and 6, so `C[0,1] = 8.75`.

The slot index starts at zero in each split. The workgroup still uses the global K tile index to address activations, packed words, and scales.

```python
slot_index = relative_tile % buffers
```

When a K unroll spans whole slot cycles, every unrolled group repeats the same slot sequence. The kernel uses the position inside that group to make the slot offsets compile-time constants.

For the three-tile example, the source loop calls six barriers with one slot and four with two slots, including the barrier after the last compute. The padded LDS allocation rises from 7.5 KiB to 15 KiB. The launcher validates the allocation for every shared operand and wave group against 64 KiB per workgroup.

## Measure the tradeoff

The original buffer-count timings below used the earlier word-major decoder. The slot schedule also supports lesson 06's scaled BF16 lookup.

With lesson 06's launch settings fixed on Radeon 8060S (`gfx1151`), two slots fit for 13 of 22 Quark down and gate/up shapes. Two slots were slower on every timing seed for 12 of the 13 eligible shapes. Gate/up at M=32 was nearly tied.

The retune found a case where the second slot helps. For down `(M,N,K) = (512,5120,17408)`, the same K32 schedule took **3.343 ms** with one slot and **2.519 ms** with two. Lesson 06's tuned K64 schedule took **2.229 ms**. All three forwards reused the same prepared weights. The launcher defaults to `lds_buffers=1` for all measured shapes. To compare slots on your own valid schedule, pass `replace(config, lds_buffers=2)` as the launch config. [Timing controls and raw samples](../../../../../../../experiments/mxfp4-w4a16-optimization/results/lds-buffers-gfx1151.md)

## Double buffering with B in registers

With `right_in_registers=True`, B goes directly from the split-nibble words to each lane's decoded WMMA fragment. If A uses LDS, `lds_buffers` controls A's staging slots alone. When both operands use registers, the buffer setting has no effect on their register pipeline or LDS allocation. [Matched placement benchmarks](../../../../../../../experiments/mxfp4-w4a16-optimization/results/right-in-registers-gfx1151.md)

## Practice

For TODO 1, fill in `slot_index` in `_lds_slot`. The expected slot sequence for two buffers is **`[0, 1, 0]`**, and the computed checkpoint is **`C[0,1] = 8.75`**. The checker compares both buffer counts with an independent CPU reference. It also checks output and workspace guards, both A placements, all three LDS row layouts, independent wave groups, one-stage K, and a split that starts on an odd global K tile and includes a tail and a zero stage. [Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/07-double-buffered-lds
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

## Revision question

Why can a wave skip the barrier before publishing tile 1 when there are two slots?

<details><summary>Answer</summary>

Tile 1 goes to slot 1 while any lagging waves still read slot 0. All waves reach the barrier after publication, so slot 1 is ready to read and slot 0 can be reused for tile 2.

</details>

## Choose a shape

Keep the repacked weights and vary the number of activation rows. Continue with
[small M](../small/README.md), [medium M](../medium/README.md) or
[large M](../large/README.md). Each branch starts here.

[Previous · Repack weights once](../06-repacked-weights/README.md) · [MXFP4 W4A16](../README.md) · [RDNA 4 LDS buffering](../../../rdna4/w4a8/13-double-buffered-lds/README.md) · [Next · MXFP8 format](../../../../mxfp8/format/README.md)
