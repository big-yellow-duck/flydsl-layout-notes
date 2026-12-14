# Standalone NVFP4 split-nibble BF16 lookup

This experiment moved both scales and BF16 rounding into a 4 KiB palette built when the weights are repacked. Each K16 group then uses a 16-byte palette lookup to decode two split-nibble words. On Radeon 8060S, prepared decode helped medium matrices, but took about 3% longer on both full Qwen3.8-27B projections. The benchmark measures the combined repack and lookup strategy. The checkpoint-native scale-reuse decoder remains the course path. [Checkpoint-native decoder](../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format/05-scale-reuse/README.md) · [MXFP4 split-nibble lookup](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/06-scaled-bf16-lut/README.md) · [Timings](timings.md)

```python
prepared = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
weights_bf16 = dequantize_scaled_bf16_lut(prepared)
```

Preparation requires a positive K divisible by 16, one E4M3FN scale byte per group, and one FP32 tensor scale. The prepared object owns a new packed copy and the 4 KiB palette. It shares the original block-scale tensor. Repack if the packed weights or tensor multiplier change. The output is a dense BF16 matrix.

## Follow block 0, lane 1

The worked example has three channels and K = 48. The initial views use the tensor shapes and element strides.

| View | Shape | Strides |
| --- | --- | --- |
| Checkpoint and repacked weights | `uint8[3,24]` | `(24, 1)` |
| E4M3FN block scales | `uint8[3,3]` | `(3, 1)` |
| FP32 tensor scale | `float32[1]` | `(1,)` |
| BF16 output | `BF16[3,48]` | `(48, 1)` |
| Scale palette | `int32[256,4]` | `(4, 1)` |

As in lesson 05, `fx.idx2crd` maps a flat block ID to `(block_row, block_col)`. Each operand is divided into K tiles in its own units. Slicing selects the tile for one channel. The kernel then divides that tile into lane spans of eight packed bytes, one scale byte, and 16 BF16 values.

With 128 threads, each row fits in one block. Block 0, lane 1 owns scale slot 1 of channel 0. It reads `packed[0,8:16]` and uses `scales[0,1] = 0x3c` to write `W[0,16:32]`. Lanes 0–2 handle the three complete K16 groups. Block 1 starts channel 1.

`fx.make_fragment_like` creates register fragments from the lane views. The copy atoms load the packed bytes and scale, then store the BF16 lane fragment after both words have been decoded. The preparation kernel uses the same row and lane mapping for the packed words. Two additional blocks fill the palette.

![Lane 1 repacks its first four bytes from 10 32 54 76 to 40 51 62 73. The low nibbles now select K16–19, and the high nibbles select K20–23.](word-decode.svg)

### Put four consecutive selectors in each nibble plane

Read the word as `0x76543210`, with the least significant nibble holding K16. Swap the middle bytes, then swap nibble positions 1 with 2 and 5 with 6. The resulting word is `0x73625140`. A mask now gives the four selectors for K16–19 in order, and a shift plus the same mask gives K20–23.

### Load one palette row and produce both words

Palette row `0x3c` evaluates `(magnitude × 1.5) × 0.5` in FP32, then rounds once to BF16. The preparation kernel stores the eight BF16 low bytes followed by the eight high bytes. K19 carries code `0x3`, so the decoder selects magnitude 1.5 and gets BF16 `0x3f90`, which is 1.125. Keeping the FP32 multiplication order preserves the midpoint-sensitive result from checkpoint-native decode. [NVFP4 scale hierarchy](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)

A permute gathers each byte plane for a run of four weights. XOR the FP4 sign into bit 7 of each high byte, since the table entry can already be negative. Two more permutes build adjacent BF16 pairs. The lane reuses the row for its second word and writes two spans of eight BF16 values. This gives `W[0,16:24] = [0, 0.375, 0.75, 1.125, 1.5, 2.25, 3, 4.5]`.

## Measure preparation and decode

On Radeon 8060S, reusing prepared weights cut paired decode latency by 26–27% at `256×3072` and by 36% at `1025×8208` compared with lesson 05. The `1025×8208` case still saved 7–8% with preparation included. Prepared decode took about 3% longer on both full Qwen projections. [Timing method, results and reproduction](timings.md)

## Practice

1. Fill **`split_word`**. XOR `different` into both nibble positions in each pair it describes. The first word should become `0x73625140`.
2. Fill **`signed_high_bytes`**. Move bit 3 of each code byte to bit 7 and toggle that bit in `high_bytes`.

The checker compares every output bit with an independent CPU calculation for numeric results and checks NaN positions. It includes all 4,096 code/scale combinations, signed scales and zero, an FP32 rounding boundary, offset buffers, and rows whose final workgroup has just one active lane. [Practice](practice.py) · [Solution](solution.py)

```bash
experiment=experiments/nvfp4-staging/standalone-scaled-bf16-lut
pixi run --locked python "$experiment/practice.py"
pixi run --locked python "$experiment/solution.py"
```

## Revision question

If the table entry has a negative sign and the FP4 code has sign bit one, what sign should the decoded value have?

<details>
<summary>Answer</summary>

The result is positive. XOR toggles the sign bit already present in the palette entry.

</details>

[NVFP4 experiments](../README.md)
