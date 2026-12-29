# 04 · Expand NVFP4 expert rows to FP8

Take the [dense register lookup](../../../../../14-quantized-matmul/nvfp4/rdna4/format/06-fp8-register-lut/README.md) and give every expert its own rows. Run `expand_experts(packed, scales, factors)` on one projection. Use contiguous GPU tensors with K divisible by 16 and four-byte aligned packed data.

| Tensor | Shape | Contents |
| --- | --- | --- |
| packed | [E, N, K/2] | uint8, low nibble first |
| scales | [E, N, K/16] | uint8 carrying E4M3FN block scales |
| factors | [E] | FP32 multiplier per expert |
| values | [E, N, K] | Unscaled E4M3FN weights |

The function returns `values, scales, factors`. The two scale tensors pass through unchanged. The kernel flattens expert e and channel n to row `e * N + n`. Each lane loads four bytes of that row and writes eight FP8 bytes in increasing K order.

## Trace byte 8

For expert 1, channel 2, byte 8 is `0xB2`. The low code 2 gives +1 at K=16. The high code B gives −1.5 at K=17. Both use block 1. Its scale byte `0x3C` means 1.5, and this expert’s factor is 0.5. The reconstructed pair is **[0.75, −1.125]**.

![The low and high halves of 0xB2 share block scale 1.5 and expert factor 0.5.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/format/04-fp8-experts/expand.svg)

Every E2M1 magnitude fits in E4M3FN. Multiplying by a scale before storing the FP8 byte would introduce a second rounding point. Leave both scales available to the projection.

## Practice

In [practice.py](practice.py), choose the lookup word for each output slot. The first word contains the four low nibbles after conversion. The second contains the four high nibbles. Which word provides slot 5? The shift already selects byte 2 within that word.

From the repository root, run the starter, fill the TODO and rerun it. Compare with [solution.py](solution.py).

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/format/04-fp8-experts
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

The byte check covers all 16 codes, including negative zero. K=528 leaves just two active lanes in the last wave of each row.

[Expert format](../README.md) · [Next · Routed matmul](../../w8a8/01-routed-matmul/README.md)
