# 05 · Reuse one scale across two words

Give one lane all 16 weights in a scale group. It loads eight packed bytes, converts one scale byte, and reuses that FP32 scale across two register lookups of eight weights each.

## Compare ownership for scale slot 0

![Two eight-weight lanes share scale slot 0. A 16-weight lane owns both packed words and reads the scale once.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format/05-scale-reuse/group-ownership.svg)

Follow channel 0, lane 0. Its first word begins at packed byte 0 and its second at byte 4. Both words use scale `[0,0] = 0x38`. Each word writes a separate eight-value output span. The same 32-lane block now covers 512 weights and 32 scale groups. It can load 64 packed bits per lane and write two 128-bit BF16 spans when aligned.

The flat block ID selects the same `(block_row, block_col)` in the packed, scale, and output views. Inside those block views, `scale_slot` comes from the lane's first weight. Both words use the same `scale_register` and its decoded FP32 scale.

The two ownership layouts touch the same number of distinct scale addresses for the same number of weights. The 16-weight layout requests fewer scale reads across lanes. It also launches fewer blocks and keeps more work live per lane. The sweep compares those trade-offs across shapes. [Timings](../06-tune-dequant/timings.md) · [Archived ISA](../results/README.md#compare-adjacent-changes)

## Practice

Fill `scale_slot` and then `first_byte` in [practice.py](practice.py). Use the lane's first weight within the block to locate its scale group and the word’s slot to locate its four packed bytes. The [solution](solution.py) checks both lane widths at K of 32, 512, and 528, plus every code–scale combination.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format
pixi run python "$format/05-scale-reuse/practice.py"
pixi run python "$format/05-scale-reuse/solution.py"
```

## Revision question

Which scale would a word covering weights 16–23 use?

<details>
<summary>Answer</summary>

It starts a new group and uses scale slot 1. Reuse works because both words stay within the same 16-weight group.

</details>

[Previous · E4M3FN scale bits](../04-e4m3-scale/README.md) · [Format](../README.md) · [Next · Tune the decoder](../06-tune-dequant/README.md)
