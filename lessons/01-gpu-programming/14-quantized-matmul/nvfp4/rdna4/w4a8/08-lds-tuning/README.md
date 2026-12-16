# 08 · Tune LDS padding and swizzling for FP8 WMMA

[Lesson 07](../07-single-pass-repack/README.md) prepares the weight and scale panels once. Each time the kernel stages a tile, the lanes that fill local data share (LDS) and the lanes that read it for WMMA can access different patterns. How can we spread their addresses out without paying for extra space in every row?

Adapt [RDNA 3's stage-local layouts](../../../rdna3/w4a16/08-lds-tuning/README.md) to **eight FP8 values per 64-bit copy**. One schedule field, `lds_mode`, replaces `b_lds_mode`. The repacker, automatic global load width, FP8 lookup, K16 group scaling and final tensor multiplier all stay the same.

[Practice](practice.py) · [Solution](solution.py) · [Timing and ISA results](../../../../../../../experiments/nvfp4-rdna4/lds-tuning/README.md)

## Follow one K8 copy

The seeded example uses M=32, N=64 and K=272. A is contiguous FP8 [32,272]. The checkpoint contains uint8 weights [64,136] and scale bytes [64,17]. Repacking gives [1,5,64,32] and [1,5,64,4]. One workgroup of four wave32s in a 2 × 2 grid computes the entire [32,64] BF16 output. Both operands use two LDS slots.

At K64, each slot holds an A view [32,64], a decoded B view [64,64] in channel-major order and a separate scale view [64,4]. The fifth stage has only 16 valid K values. Follow **A[6,16]** in the first stage. Eight producer threads cover each row, so thread `6 × 8 + 2 = 50` copies K16–23. The eight FP8 values are `[-0.5, 0.5, -1.5, 0.5, 2, 1.5, -1, -0.5]`.

![K8 starting positions for sixteen rows at column 16, with plain, padded and XOR layouts](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/08-lds-tuning/trace.svg)

For this read, a 64-byte pitch gives just two starts modulo 128. The 72-byte pitch in lesson 07 already spreads the starts over all 16 positions. XOR preserves that spread and saves eight bytes per row. This address model covers one access pattern. It cannot measure stalls over the full kernel.

In `_stage_layout`, compose the XOR with the logical tile **before** partitioning the copies. Both sides then use the same address calculation. For K64 the three chunk bits select one of eight K8 chunks. Offset bits 7–9 select which chunks to exchange.

```python
bits = _chunk_bits(width)
xor = fx.static(fx.SwizzleType.get(bits, 3, 4))
layout = fx.make_composed_layout(xor, 0, tile.layout)
return fx.make_view(fx.get_iter(tile), layout)
```

1. The unpadded offset is `6 × 64 + 16 = 400` bytes. The mask is `(400 >> 7) & 7 = 3`. Chunk 2 moves to `2 ^ 3 = 1`. The eight contiguous bytes now start at **392**.
2. In slot 1, the same local coordinate holds A[6,80]. `_slot_view` advances the A base by `32 × 64 = 2048` bytes. The local offset stays 392, giving **2440** relative to the start of A storage. B has its own stride of 4096 bytes.
3. After the publication barrier, WMMA reads the same logical fragments. Each K16 partial receives its channel scale in FP32. The epilogue applies the tensor multiplier 0.5 once. The seeded result at BF16 C[6,0] is **38.25**.

The two padded slots cost `2 × (96 × 72 + 64 × 4) = 14,336` bytes. Compact XOR needs **12,800 bytes**. The scale bytes are included in both totals.

## Choose the layout

| `lds_mode` | What changes in LDS |
| --- | --- |
| `baseline` | Contiguous rows on both operands. |
| `padding` | Add eight bytes per row on A and B. This is the lesson 07 control for staged projections. |
| `pad16` | Add sixteen bytes per row on both operands. |
| `padding_swizzle` | Keep eight-byte padding and exchange B row bits 0 and 2. |
| `swizzle` | At K32 use padded rows with operand-specific permutations. At K64 or K128 use compact XOR with three or four chunk bits. |
| `swizzle_a`, `swizzle_b` | Apply the swizzle to one operand and eight-byte padding to the other. |
| `lanes` | Keep eight-byte padding. For paired K64 loads exchange bits 3 and 4 of the B producer lane at both load and publication. |

Register-resident operands bypass LDS. At K32 four A producers cover one row in K8 units. With unpaired weights, two B producers cover one row in K16 units. This is why the two row permutations differ.

At K64 with paired loads, B producer `i` starts at byte `72 × (i // 2) + 32 × (i % 2)`. The first 16 lanes have 12 distinct first-word starts modulo 128. In `lanes` mode they use producer indices 0–7 and 16–23, giving 16 distinct starts. Lane 8 now fetches and publishes the first pair of row 8. The WMMA readers and scale indexing still see the original logical rows. Unpaired loads keep their original assignment.

## Measure the trade-off

The matched R9700 HIP graphs start with identical raw checkpoints, repack on every replay and end with BF16 output. Down uses (N,K) = (5120,17408), gate uses (17408,5120). Times are medians in µs.

| Projection | M | Lesson 07 | Lesson 08 | Time saved | Change |
| --- | ---: | ---: | ---: | ---: | --- |
| Down | 256 | 478.55 | 453.68 | 5.20% | Same 128 × 64 K128 tile, compact XOR |
| Down | 512 | 792.37 | 747.39 | 5.68% | Retuned to 128 × 64 K128 with XOR |
| Gate | 96 | 284.32 | 278.54 | 2.04% | Same 96 × 64 K64 tile, compact XOR |
| Gate | 256 | 472.94 | 456.02 | 3.58% | Retuned to 128 × 64 K128 with XOR |

At down M=512, simply swizzling the old 128 × 128 K64 tile **increased** end-to-end time by 0.69% in the focused sweep. Keep padding on large gate projections. M=8196 still uses the 8192-row bulk schedule and a separate four-row tail. The [full sweep](../../../../../../../experiments/nvfp4-rdna4/lds-tuning/README.md) includes prepared-panel timings, unchanged schedules and the profiler limitation. Both LDS activity and conflict counters read zero even on the control, so the hardware conflict ratio is unknown.

## Practice

Open [practice.py](practice.py). The helper supplies `pitch = 40` for K32. Interpret each row as `(bit0, bit1, bit2, row // 8)` and give each component a stride in bytes.

1. **`b_strides`** — exchange row bits 1 and 2. Rows 0–7 must map to `0,1,4,5,2,3,6,7`.
2. **`a_strides`** — exchange row bits 0 and 2. Expect `0,4,2,6,1,5,3,7`.
3. **`chunk_bits`** — count the bits needed to select a K8 chunk in a K64 or K128 row. Check that `8 << chunk_bits` equals the width.

Run both files from the repository root. Compare your work with [solution.py](solution.py).

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/08-lds-tuning
pixi run --locked python "$lesson/solution.py"
pixi run --locked python "$lesson/practice.py"
```

The checker verifies K32 row order, K64 and K128 starts, the two slot offsets and the full BF16 output against independent CPU decoding. It exercises the K16 tail, register bypasses, split-K, multiple wave groups, output guards and a separate aligned K256 case for paired loads. The finished exercise reports `K64 A[6,16] lands at byte 392 in slot 0 and byte 2440 in slot 1.`

Why can the padded and XOR layouts have the same number of distinct read positions yet different timings?

<details><summary>Answer</summary>

The read diagram only follows one K8 fragment. The stores use different lane groupings, the XOR changes address instructions, and the compact pitch can free enough LDS to change how many groups fit. At down M=256 the compact tile used 1,536 fewer bytes of LDS and six more VGPRs per thread. Measure the complete schedule.

</details>

[Upstream RDNA 3 WMMA layouts](https://github.com/vllm-project/vllm/blob/ee4e49efb4bba4bc58af3eb46130e62040e3e842/vllm/model_executor/kernels/linear/nvfp4/rdna3/wmma.py) · [RDNA 3.5 schedule selection](https://github.com/vllm-project/vllm/blob/ee4e49efb4bba4bc58af3eb46130e62040e3e842/vllm/model_executor/kernels/linear/nvfp4/rdna3/selectors/rdna35.py)

[Previous · Single-pass repack](../07-single-pass-repack/README.md) · [RDNA 4 W4A8](../README.md)
