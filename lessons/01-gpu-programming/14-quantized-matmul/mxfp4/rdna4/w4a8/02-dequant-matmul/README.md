# 02 · Decode weights for dense FP8 matmul

For two channels and K=33, each checkpoint row has 17 packed bytes and two scale bytes. The final byte contributes only its low nibble. A wave loads up to 32 four-byte words. Each lane decodes eight nibbles and writes up to eight FP8 bytes to its channel's contiguous output row. At K=32, channel 0 decodes code 2 with scale byte 128 to 2.0. Channel 1 decodes code 4 with scale byte 125 to 0.5.

The dense intermediate occupies 66 bytes. `dense_fp8_linear` pads K and N to multiples of 16 when the library needs alignment, takes the transposed weight view, and calls `torch._scaled_mm` with unit scales and BF16 output. The two activation rows select K=32 and K=31–32 respectively.

In TODO 1, compute `c` from `a_gpu` and `w_fp8` using the supplied dense launcher. Expect `[[2.0, 0.5], [2.75, 3.5]]`. The solution also checks all 16 codes against all 256 scale bytes, partial words, unaligned outputs, and storage sentinels.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/02-dequant-matmul/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/02-dequant-matmul/solution.py
```

Which scale covers K=32?

<details><summary>Answer</summary>

The second byte in the channel’s scale row.

</details>

[Shared format](../../../format/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../03-fused-dequant-matmul/README.md)
