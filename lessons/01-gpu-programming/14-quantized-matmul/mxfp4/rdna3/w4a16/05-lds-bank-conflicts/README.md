# 05 · Remove LDS bank conflicts from MXFP4 matmul

This lesson builds on the [fused dequant matmul](../03-fused-dequant-matmul/README.md). Both scripts contain the full kernel, from checkpoint loads and register decode through WMMA and the output store. The kernel writes decoded B words to LDS and reads them back as BF16 WMMA fragments. With unpadded K64 rows, the same K position in consecutive rows lies 128 bytes apart, so those reads start on the same bank. Changing the physical row stride or row order changes which banks the lanes access. [Original bank-conflict profile](../../../../../../../experiments/mxfp4-w4a16-optimization/results/lesson04-lds-gfx1151.md)

## Choose a staging mode

Set `Config.b_lds_mode` to one of the three values below. The mode applies to B and to A whenever A also passes through LDS. With A in registers, only B uses the selected layout. Strides are in BF16 elements.

| `b_lds_mode` | Physical row stride | Physical order of eight logical rows |
| --- | --- | --- |
| `"baseline"` | `stage_k` | 0, 1, 2, 3, 4, 5, 6, 7 |
| `"padding"` (default) | `stage_k + 8` | 0, 1, 2, 3, 4, 5, 6, 7 |
| `"padding_swizzle"` | `stage_k + 8` | 0, 4, 2, 6, 1, 5, 3, 7 |

For example, use the following in the lesson script to run the swizzled K32 trace. To tune the mode, keep this tile and the inputs fixed and time the full matmul with each of the three values.

```python
cfg = Config(group_tile_m=32, group_tile_n=64, stage_k=32, waves_per_group_n=4,
             split_k=1, k_unroll=1, left_in_registers=False, b_lds_mode="padding_swizzle")
c = matmul_mxfp4_padded_lds(a, b_packed, b_scales, config=cfg)
```

### Why these three modes?

On the Radeon 8060S (`gfx1151`), padding alone gave the lowest held-out latency on all eight down and gate/up shapes in the synthetic-weight sweep once the tuner could choose the tile. With the tile fixed, the baseline and the padded swizzle each won some settings. Selecting among the three lesson modes on two timing seeds came within 2% of the fastest of all four experimental layouts on the third seed for **85 of 85 settings**. [Four-layout benchmark and tuning results](../../../../../../../experiments/mxfp4-w4a16-optimization/results/four-lds-layouts-gfx1151.md)

**Why omit swizzle only?** With no padding, swapping whole K64 rows preserves the starting bank at every K position. At K32 it can even move two stores onto the same banks. Across the 85 settings where all layouts fit, swizzle only won twice. Both used a `16×64×32` tile at M=16. Its median leads over padding + swizzle were **0.23%** on down and **0.26%** on gate/up. [Per-setting measurements](../../../../../../../experiments/mxfp4-w4a16-optimization/results/four-lds-layouts-expanded-gfx1151.csv)

There is a capacity trade-off. A `128×128×128` tile with both operands in LDS uses exactly 64 KiB, and either padded mode needs 68 KiB. In that separate experiment, swizzle only took **63.59 µs** versus **75.79 µs** for baseline. Both recorded the same bank-conflict count, and only the baseline spilled vector registers. For that fixed tile, select `"baseline"` in this lesson. To try either padded mode, choose a smaller tile. [Capacity test](../../../../../../../experiments/mxfp4-w4a16-optimization/results/four-lds-layouts-gfx1151.md#expanded-staging-sweep--which-layouts-to-keep)

On real Quark checkpoint weights, the tuner selected padding for 16 of 22 shapes, padding + swizzle for five and baseline for one. The lesson beat AITER PR #8835 on all 22 when the timed graph included weight preparation on every call. With AITER’s prepared weights reused, the lesson led on 12 of 22. The report includes each winning configuration. [Checkpoint-to-output timings and tuned schedules](../../../../../../../experiments/mxfp4-w4a16-optimization/results/lesson05-vs-aiter-full-graph-gfx1151.md)

## Follow lane 4 in the first K stage

Use `b_lds_mode="padding_swizzle"` and `(M,N,K) = (33,67,96)` with BF16 `A[33,96]`, packed `b_packed[67,48]`, and E8M0 `b_scales[67,3]`. The `32×64×32` tile uses one K split and four wave32s along N. The launch has four workgroups of 128 threads. Workgroup 0 stages channels 0–63 and K positions 0–31 first. Each lane owns two eight-weight words.

![The starting bank for each lane's 16-byte word. The row swizzle spreads the fragment reads and gives the stores disjoint banks.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/05-lds-bank-conflicts/lds-bank-groups.svg)

1. **Pad the physical rows.** B's logical `(64,32)` tile occupies rows of 40 BF16 values. A also uses padded physical rows. Each 16-byte word spans four 4-byte banks. The first bank is `byte_offset // 4 % 32` within one 32-bank slice. [AMD RDNA 3.5 ISA §12.1](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content#page=129)
2. **Map logical rows to physical rows.** Lane 4 owns word 0 of logical channel 1. A straight padded layout puts channel 1 at physical row 1, where lane 7 starts at byte 128 and shares four banks with lane 0. Swizzling puts channel 1 in physical row 4. Now lanes 0–3 cover banks 0–15 and lanes 4–7 cover banks 16–31.
3. **Load, decode, and publish.** Lane 4 reads bytes 0–3 of `b_packed[1]` and `b_scales[1,0]`. The packed bytes are `0x22` and the scale is 128, giving eight BF16 values of 2.0. A 128-bit copy to logical `(channel=1,K=0–7)` writes at byte offset `4 × 40 × 2 = 320` in LDS. The publication barrier orders the stores before the WMMA loads.
4. **Read fragments and accumulate.** The fragment copy uses the same LDS view and reads the same logical channel. The fixture selects K=0 in every A row. Rows 16–32 also select K=32, and row 32 adds K=64. Channel 1 contributes 2.0, 0.5, and 4.0 at those positions, so `C[0,1] = 2.0` and `C[32,1] = 6.5`.

## Put the swizzle in the layout

Split the logical row coordinate into three bits and a group index. Keep K contiguous. In the K32 view, the first row bit advances by four physical rows, the second by two, and the third by one.

```python
# K32 operand view, in BF16 elements.
row_stride = 32 + 8
row_shape = (2, 2, 2, rows // 8)
row_strides = (4 * row_stride, 2 * row_stride, row_stride, 8 * row_stride)
layout = fx.make_layout((row_shape, 32), (row_strides, 1))
```

The physical row order is `0, 4, 2, 6, 1, 5, 3, 7` within each group of eight. The staging and WMMA copies use logical coordinates. A's tiled store partitions this layout directly. B's publisher slices an eight-value word from the same view that supplies the WMMA fragments. The row exchange applies at every stage width when `"padding_swizzle"` is selected. Both padded modes add eight BF16 values per staged row. For this tile that costs `(32 + 64) × 8 × 2 = 1,536` extra bytes per workgroup. [Full kernel and launcher](solution.py)

## Validate the layout

Run the worked solution on a Radeon 8060S (`gfx1151`) under ROCprofiler. The four fused dispatches below consume the same packed weights and scales for the `(33,67,96)` fixture. The first three change only the staging mode.

| Stage | `b_lds_mode` | K splits | LDS bytes/workgroup | Bank-conflict cycles | Indexed LDS cycles |
| --- | --- | ---: | ---: | ---: | ---: |
| K32 | `baseline` | 1 | 6,144 | 6,912 | 9,792 |
| K32 | `padding` | 1 | 7,680 | 576 | 3,456 |
| K32 | `padding_swizzle` | 1 | 7,680 | 0 | 2,880 |
| K64 | `padding` | 2 | 13,824 | 0 | 3,840 |

```bash
mxfp4=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16
pixi run --locked rocprofv3 --output-format csv --output-directory /tmp/mxfp4-lesson05 \
  --kernel-include-regex matmul_mxfp4_padded_lds \
  --pmc 'SQC_LDS_BANK_CONFLICT_sum SQC_LDS_IDX_ACTIVE_sum' \
  -- python "$mxfp4/05-lds-bank-conflicts/solution.py"
```

## B placement

Set `right_in_registers=True` to load each lane's B words directly into its WMMA fragment. The B tile then takes no LDS space. Padding and row swizzling apply to whichever operand still uses LDS. [Matched placement benchmarks](../../../../../../../experiments/mxfp4-w4a16-optimization/results/right-in-registers-gfx1151.md)

## Practice

Fill in two assignments in `_operand_rows`. The launcher uses this helper to construct both operand layouts. [Practice](practice.py) · [Worked solution](solution.py)

1. Compute `row_stride` from the stage width and padding in BF16 elements. The trace gives 40 at K32 and 72 at K64.
2. Set `row_strides` for the three row bits and the eight-row group index.

The coordinate check compares all 1,024 element offsets for a 32-row K32 tile. The fused checker verifies the complete BF16 output for all three K32 modes and for K64 with two K splits and a partial final stage. It also checks the output guard.

```bash
mxfp4=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16
pixi run --locked python "$mxfp4/05-lds-bank-conflicts/practice.py"
pixi run --locked python "$mxfp4/05-lds-bank-conflicts/solution.py"
```

## Revision question

Why exchange the row strides in the LDS view for K32?

<details>
<summary>Answer</summary>

An eight-lane K32 store covers four words from each of two rows. Mapping logical rows 0 and 1 to physical rows 0 and 4 makes the physical starts 320 bytes apart, which shifts the second row's words by 16 banks. Each half of the store accesses a different half of the banks. The same row map is used when WMMA reads those channels.

</details>

[Previous · Tune MXFP4 matmul](../04-tune-matmul/README.md) · [MXFP4 W4A16](../README.md) · [Next · Repack weights once](../06-repacked-weights/README.md)
