# 05 · Choose the B layout in LDS

Both scripts build on the [lesson 03 fused kernel](../03-fused-dequant-matmul/README.md) and add one config field, `b_lds_mode`. The LDS route loads checkpoint bytes, decodes one E4M3FN scale per 16 weights, and writes BF16 values to LDS for WMMA. At stage K=64, adjacent output channels start 128 bytes apart. On gfx1151 they start on the same bank within a 32-bank slice. Changing the B layout can reduce the cost of the subsequent reads. With `right_in_registers=True`, B decodes directly into the WMMA operand fragment and bypasses the LDS mapping.

## Trace one row through the three layouts

Use BF16 activations of shape `[2,32]`, two checkpoint weight rows of 16 bytes each, and scale bytes of shape `[2,2]`. Channel 0 contains `0x22` and channel 1 contains `0x44`. Their block scale bytes are `[0x38,0x3c]` and `[0x38,0x38]` respectively. The checkpoint's FP32 divisor is 2.

The worked example uses one 32-thread workgroup, a `16×64×32` tile, and one K split. Thread 2 owns channel 1, scale group 0. It loads eight packed bytes for K=0–15 and the scale at `scales[1,0]`. Each nibble `4` decodes to 2.0. The E4M3FN scale is 1.0, so each BF16 value written to LDS is `2 × 1 / 2 = 1`.

![Three physical LDS offsets for the same logical B coordinate at stage K32.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/05-lds-bank-conflicts/b-lds-rows.svg)

| `Config.b_lds_mode` | B row pitch in BF16 values | Physical row for logical channel 1 | Byte offset at K=0 |
|---|---:|---:|---:|
| `baseline` | 32 | 1 | 64 |
| `padding` | 40 | 1 | 80 |
| `padding_swizzle` | 40 | 4 | 320 |

The mode set follows the MXFP4 lesson. At K64, permuting whole unpadded rows preserves their starting bank because each row spans a full 128-byte bank period. The NVFP4 sweep covers the three layouts in the table. [MXFP4 layout comparison](../../../../mxfp4/rdna3/w4a16/05-lds-bank-conflicts/README.md#why-these-three-modes)

Both padded modes add eight BF16 values per staged B row, or 1 KiB for this 64-channel tile. The swizzle exchanges row bits 0 and 2 within each group of eight channels. The kernel derives the row shape, strides, and pitch at compile time from the tile dimensions and `b_lds_mode`. The publisher uses the mapping to locate each eight-value write. The WMMA fragment copy reads from the same logical `(N,K)` view. A stays in registers in this example. Schedules that stage A in LDS retain lesson 04's eight-element A padding independently of the B mode.

The first activation row selects K=16. The second selects K=15 and K=16, crossing a scale boundary on channel 0. The complete output is `[[0.75, 1.0], [1.25, 2.0]]` in every layout.

## Tune the tile and B layout together

Lesson 04’s fused schedule was the starting point. The first experiment kept its tile and varied only B staging. At M=64 on both projections, simple padding lowered the indexed LDS conflict ratio from 72.2% to 16.7%, with little change in forward time. A tile that benefits more from padding can become the fastest choice. [Original fixed-geometry measurements](../../../../../../../experiments/nvfp4-staging/fused-lessons.md)

The gfx1151 retune tested **670 distinct shape/configuration combinations** and confirmed the installed defaults on two fresh activation seeds. At gate M=32 the old tile was `32×64×32` with `2×1` waves and four K splits. The new tile is `32×64×64` with `1×4` waves and the same four splits, using padded swizzled B rows. Its checkpoint-to-output graph took **0.430 ms**, compared with **0.838 ms** for the old lesson 05 and **0.835 ms** for the shipped lesson 04 fused kernel. With that new geometry held fixed, the selected layout cut about **20%** from lesson 05’s unpadded time. These are separate measurements with different controls.

The full search selected padding for six buckets and padded swizzling for seven. Compared with the shipped lesson 04 fused kernel, lesson 05 reduced latency on both held-out seeds at all 19 tested powers of two across the two Qwen projections. The report includes per-seed comparisons, a geometry-matched lesson 04 control, a layout-only comparison, and LDS and scratch counters. [Retuning results](../../../../../../../experiments/nvfp4-staging/lesson05-retune.md)

The launcher uses the measured gfx1151 table to select the tile, wave layout, K schedule, A path, cache settings and B mode. It uses the built-in table when the retuning tool's JSON file is absent. M=1 has its own entry. M=2–16 uses the M=16 entry and larger M rounds up to the next measured power of two. Shapes outside these buckets use a generic fused configuration. Pass an explicit configuration to repeat the trace.

```python
cfg = Config(stage_k=32, waves_per_group_n=1, k_unroll=1, split_k=1,
             b_lds_mode="padding_swizzle")
out = matmul_nvfp4_padded_lds(a, packed, scales, divisor,
                              scale_is_divisor=True, config=cfg)
```

## Practice

1. Set `row_pitch` in BF16 elements. At K32 the unpadded pitch is 32 and the padded pitch is 40.
2. Set `row_strides` for the three low row bits followed by the eight-row group. Logical row 1 maps to physical row 4, and logical row 8 starts the next group.

The checker verifies the physical offset of each row in a 64-row tile, the full two-channel result, and a `33×67×80` case with staged A, output guards and two K splits. It checks swizzling with K16 and K64 stages and direct B with both A staging routes. [Practice](practice.py) · [Worked solution](solution.py) · [gfx1151 settings](tuned-gfx1151.json)

```bash
nv=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16
pixi run --locked python "$nv/05-lds-bank-conflicts/practice.py"
pixi run --locked python "$nv/05-lds-bank-conflicts/solution.py"
```

**Revision question.** How many extra LDS bytes does the swizzle need once the eight-value padding is in place?

<details><summary>Answer</summary>

Zero. Swizzling permutes the existing padded rows. Padding itself costs `8 × 2 × channels` bytes per wave-group tile.

</details>

[AMD RDNA 3.5 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna35_instruction_set_architecture.pdf) · [Previous · Tune matmul](../04-tune-matmul/README.md) · [NVFP4 W4A16](../README.md) · [Next · Repacked weights](../06-repacked-weights/README.md)
