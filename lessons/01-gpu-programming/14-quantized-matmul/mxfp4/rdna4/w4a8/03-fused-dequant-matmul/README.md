# 03 · Fuse the LUT into FP8 WMMA

The input views are `A[M,K]`, `packed[N,K/2]` and `scales[N,K/32]`. A four-byte buffer copy brings one channel's eight nibbles into registers. For the word `91 b2 d4 f6` (hex), the LUT emits the exact unscaled values `[0.5, -0.5, 1, -1.5, 2, -3, 4, -6]`. Every E2M1 code fits in E4M3FN. Two K16 WMMAs form a K32 dot product in FP32. Each output slot applies its channel’s exponent with `ldexp(partial, scale_byte - 127)` and adds the scaled partial to the running sum. Scale byte 126 halves the contribution of this group. A K16 stage applies the same scale to each half separately.

![FP8 B fragment ownership for the first two half-waves](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/fp8-fragments.svg)

The LDS route publishes each word with a 64-bit copy. The direct-register route lets lane 0 decode K=0–7 and lane 16 decode K=8–15 for the same channel. Set `Config(left_in_registers=True, right_in_registers=True)` to prefetch both operands into registers. The two flags are independent. In each case the wave consumes a 16×16×16 FP8 WMMA. Predicated tails preserve row boundaries when a tile spans the end of N or K.

In TODO 1, set `b_lds_destination` with `b_stage_word_view(word)` to select this lane’s eight contiguous LDS elements. For the default `(17,77,96)` case, the first four BF16 outputs are `[13.3125, -16.25, 4.21875, 4.53125]`. The checker uses FP8 activations and the original MXFP4 values for its FP32 reference. With code 1 and scale byte 117 a unit activation contributes exactly `2⁻¹¹`. Rounding the scaled weight to FP8 before WMMA would lose this contribution. Add `--edge-checks` to exercise direct registers, LDS, partial stages, empty splits, and NaN inputs.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/03-fused-dequant-matmul/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/03-fused-dequant-matmul/solution.py
```

Which lane supplies channel 0 at K=8?

<details><summary>Answer</summary>

Lane 16 in the first wave tile.

</details>

[Previous](../02-dequant-matmul/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../04-tune-matmul/README.md)
