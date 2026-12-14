# 06 · Look up scaled BF16 weights from split nibbles

Lesson 05 gives each lane one scale and four packed words. Here the lane builds a BF16 byte lookup table once from that scale. Each lookup then gives the bits of a scaled weight directly. A preparation step rearranges the checkpoint nibbles once when the weights are loaded. The decoder reads the prepared words on every call. [Reuse one scale across four words](../05-scale-reuse/README.md)

## Repack once at model load

Call the preprocessing function on the checkpoint tensors before decoding. Each four-byte word still occupies four bytes, and the scale tensor keeps one byte per K32 group. Keep the prepared weights for as many inference calls as use that checkpoint.

```python
prepared = repack_mxfp4_weights(packed_weights, scales)
weights_bf16 = dequantize_scaled_bf16_lut(prepared)
# Reuse prepared whenever the kernel needs these weights again.
```

## Follow block 0, lane 1

Use three channels and K = 1,024. The inputs are packed `uint8[3,512]` weights and `uint8[3,32]` scales. The output is `BF16[3,1024]`. K must be a positive multiple of 32. For this example the launch uses three blocks of 32 lanes. Each block covers one row, so lane 1 in block 0 reads `scales[0,1] = 126` for K32–63.

![Preprocessing rearranges the four checkpoint bytes for K32–39. Lane 1 uses the prepared word and scale byte 126 to produce eight BF16 values.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/format/06-scaled-bf16-lut/word-decode.svg)

### Pair the weights for the lookup

The checkpoint packs adjacent weights. In each byte, bits 0–3 hold the first weight and bits 4–7 hold the second. The first word at `packed[0,16:20]` contains codes 0–7 as `10 32 54 76` in hex. The repack pairs positions four apart within that word, producing `40 51 62 73`.

| Byte in the word | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Checkpoint (low, high) | K32, K33 | K34, K35 | K36, K37 | K38, K39 |
| Repacked (low, high) | K32, K36 | K33, K37 | K34, K38 | K35, K39 |

### Look up four consecutive weights at a time

`v_perm_b32` uses one selector byte per output byte. In checkpoint order, masking the low nibbles gives selectors for K32, K34, K36, and K38. The high nibbles give K33, K35, K37, and K39. After repacking, masking gives K32–35 in order, and shifting right by four and masking gives K36–39 in order. Each set of selectors goes through the low- and high-byte BF16 tables, so the decoder can assemble each run of four weights in K order. [How the register lookup selects bytes](../03-register-lut/README.md#trace-one-word)

For code 3 at K35, scale byte 126 multiplies 1.5 by 0.5 to give 0.75. The two lookups return `0x40` and `0x3F`, the low and high bytes of BF16 `0x3F40`. The decoder copies the FP4 sign into bit 7 of the high byte and interleaves the two byte streams into BF16 pairs. The first word gives `W[0,32:40] = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]`. The lane uses the same tables for its remaining three words.

For scale bytes 2–252, every nonzero FP4 magnitude gives a normal BF16 value. Its BF16 exponent field is the scale byte plus the FP4 magnitude's exponent. The low BF16 byte contains the low exponent bit and the fraction, so the scale parity selects its table. The upper exponent bits go into the high-byte table. The kernel uses the arithmetic decoder from lesson 05 for scales 0, 1, 253, 254, and 255 to handle subnormals, overflow, and NaN. [E2M1 and E8M0 encodings](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

## Practice

1. Fill **`split_word`**. The preprocessing function supplies `low_codes` and `high_codes`, each with one code per byte. Combine them so the first worked word is `0x73625140`.
2. Fill **`signed_high_bytes`**. Take bit 3 from each code byte and put it in bit 7 of the corresponding BF16 high byte.

The checker verifies every output against a CPU reference for K = 1,024, 1,056, and 2,048, checks offset input and output buffers, and covers all 4,096 code/scale pairs. [Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/06-scaled-bf16-lut
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

The related fused GEMM experiment uses the same split-nibble order. Its forward timings start after weight preparation and include fused matmul. [Fused experiment](../../../../../../experiments/mxfp4-w4a16-optimization/results/split-nibble-lut-gfx1151.md)

## Revision question

If K35 carries code `0xB` instead of `0x3`, how do the BF16 bytes change at scale 126?

<details><summary>Answer</summary>

Both codes select magnitude 1.5, which scales to 0.75. Code `0xB` sets the sign bit. The low byte stays `0x40` and the high byte changes from `0x3F` to `0xBF`, giving −0.75.

</details>

[Previous · Reuse one scale](../05-scale-reuse/README.md) · [MXFP4 format](../README.md) · [Next · Decode MXFP4, then run BF16 matmul](../../rdna3/w4a16/02-dequant-matmul/README.md)
