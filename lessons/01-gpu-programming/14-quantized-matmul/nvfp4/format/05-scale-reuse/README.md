# 05 · Reuse one scale across two words

Give one lane all 16 weights in a scale group. It loads eight packed bytes, converts one scale byte, and reuses that FP32 scale across two register lookups of eight weights each.

## Compare ownership for scale slot 0

![Two eight-weight lanes share scale slot 0. A 16-weight lane owns both packed words and reads the scale once.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/format/05-scale-reuse/group-ownership.svg)

Follow channel 0, lane 0. Its first word begins at packed byte 0 and its second at byte 4. Both words use scale `[0,0] = 0x38`. Each word writes a separate eight-value output span. The same 32-lane block now covers 512 weights and 32 scale groups. It can load 64 packed bits per lane and write two 128-bit BF16 spans when aligned.

The flat block ID selects the same `(block_row, block_col)` in the packed, scale, and output views. Inside those block views, `scale_slot` comes from the lane's first weight. Both words use the same `scale_register` and its decoded FP32 scale.

The two ownership layouts touch the same number of distinct scale addresses for the same number of weights. The 16-weight layout requests fewer scale reads across lanes. It also launches fewer blocks and keeps more work live per lane. The sweep compares those trade-offs across shapes. [Timings](../../rdna3/format/results/timings.md) · [Archived ISA](../../rdna3/format/results/README.md#compare-adjacent-changes)

## Tune lane ownership and aligned copies

![One complete scale group reads eight packed bytes and one scale byte and writes 32 BF16 bytes.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/format/05-scale-reuse/decoder-traffic.svg)

Each row contains exactly `K/2` packed bytes and `K/16` scale bytes. The launcher requires complete K16 groups and one FP32 tensor scale. The last workgroup can have idle lanes even though each active lane owns a complete eight- or 16-weight span.

The launcher chooses the widest copy allowed by the pointer alignment, up to eight packed bytes and eight BF16 values per copy. A complete K16 row keeps the same alignment at every row start. On aligned inputs, a 16-weight lane uses one 64-bit packed load and two 128-bit stores.

Use `Config(weights_per_lane=16, block_threads=64)` to select the geometry explicitly. With the defaults on gfx1151, the two medium synthetic shapes use 16 weights per lane. Both Qwen projections use eight weights per lane and 256 threads per block. [Measured presets and reproduction](../../rdna3/format/results/timings.md)

## Practice

1. Fill **`scale_slot`** using the lane's first weight within the block.
2. Fill **`words_per_lane`** using the lane width and eight weights per packed word.

The [solution](solution.py) checks both lane widths, aligned and offset copies, all 4,096 code–scale combinations, and a tensor divisor. The K=528 fixture exercises a partially occupied workgroup with complete stored groups.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format
pixi run python "$format/05-scale-reuse/practice.py"
pixi run python "$format/05-scale-reuse/solution.py"
```

## Revision question

Which scale would a word covering weights 16–23 use?

<details>
<summary>Answer</summary>

It starts a new group and uses scale slot 1. Reuse works because both words stay within the same 16-weight group.

</details>

[Previous · E4M3FN scale bits](../04-e4m3-scale/README.md) · [Format](../README.md) · [RDNA 3 · Repack weights into panels](../../rdna3/format/06-repacked-weights/README.md) · [RDNA 4 · Decode FP8](../../rdna4/format/06-fp8-register-lut/README.md)
