# 08 · Decode one word into two WMMA registers

Lesson 07 gives each lane a word containing eight codes. Its even and odd codes occupy alternating K positions after the magnitude lookups. Here preparation changes the four bytes within that same word. For codes 0 through 7, the bytes become `40 51 62 73` in hex. The low nibbles now cover K0–3 and the high nibbles cover K4–7.

In `expand_nibbles`, each `perm_b32` selects four FP8 magnitude bytes. Bit 3 of each nibble supplies the sign bit. The resulting two words already form the eight-byte B operand. The register route consumes it locally. The hybrid route publishes it to the same row LDS layout as lesson 07. A continues to use E4M3FN and the FP32 accumulator still applies the scale by K32 group.

![Checkpoint and prepared nibbles in one lane](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/08-split-nibble-decode/lane-word.svg)

With the original scalar staging loads at fixed lesson 06 geometry on the R9700, hot gate/up M=256 measured 741.9 → 733.7 µs from lesson 07 to 08. Down M=64 measured 128.8 → 121.6 µs. [Matched forward timings](../results/feed-steps.md)

For a lane holding the example word, the two selectors follow directly from bitwise operations.

```python
word = 0x73625140
low_codes = word & 0x0f0f0f0f         # 0x03020100
high_codes = (word >> 4) & 0x0f0f0f0f  # 0x07060504
```

## Practice

For TODO 1, fill `split_bytes` to combine the supplied `low` and `high` nibble tensors. The first word must become `0x73625140`. Identity activations expose any swapped K positions in the output.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/08-split-nibble-decode
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

Which K position does the high nibble of prepared byte 1 supply?

<details><summary>Answer</summary>

K5. It becomes byte 1 of the second operand register.

</details>

[Previous](../07-wmma-lane-weights/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../09-fragment-lds/README.md)
