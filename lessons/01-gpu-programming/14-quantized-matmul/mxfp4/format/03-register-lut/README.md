# Decode checkpoint-style MXFP4 with a register LUT

Give each lane four packed bytes from one output channel. A register lookup expands their eight FP4 nibbles into magnitudes, and the lane applies the E8M0 scale that covers the whole word. The result is a dense BF16 `W[N, K]` matrix. [Arithmetic and checkpoint layouts](../README.md#give-each-lane-one-packed-byte)

## Trace one word

Four bytes in memory order, `[0x91, 0xb2, 0xd4, 0xf6]`, form the little-endian register word `0xf6d4b291`. The three low bits of each E2M1 code select its magnitude. The lookup table stores **twice** each magnitude, so even the half-integer magnitudes fit in bytes.

| Selector | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Table byte | 0 | 1 | 2 | 3 | 4 | 6 | 8 | 12 |

Pack entries 0–3 into `0x03020100` and entries 4–7 into `0x0C080604`. In `fx.rocdl.perm_b32(high, low, selectors)`, each selector byte chooses one byte from the two table registers. Selectors 0–3 read from `low`, and selectors 4–7 read from `high`. One lookup uses the low nibble of each packed byte, and the other uses the high nibble.

![Each packed byte yields one even and one odd selector. Two permute operations return the table bytes for those selectors.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/register-lookup.svg)

Read the column for `0xd4`. Its selectors are 4 and 5, so the table returns 4 and 6. Restore the sign from bit 3 of each original nibble. Then `ldexp(value, scale_byte - 128)` applies E8M0 scaling and cancels the factor of two in the table. With scale byte 126, the two decoded values from `0xd4` are `1.0` and `-1.5`. A scale byte of 255 produces NaN.

## Map the word to a channel and K tile

In the kernel, `n` and `k` describe the decoded BF16 weight matrix `W[N, K]`. `n` is the number of output channels, and `k` is the number of decoded weights per channel. All three global views have `n` rows. Each row holds `k // 2` packed bytes in `b_packed`, `k // 32` scale bytes in `b_scales`, or `k` BF16 values in `out`.

The 2D kernel uses `fx.idx2crd` to map a flat block ID to `(channel, K tile)`. A full block has 32 lanes and covers one 256-weight interval in a single channel. Lane `t` owns eight consecutive weights beginning at `8*t` within that interval. Since an E8M0 scale covers 32 weights, four lanes share each scale slot.

![A full block assigns eight scale slots to groups of four lanes. Each group covers 32 contiguous weights within one channel.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/format/03-register-lut/word-ownership.svg)

| Block view | Full tile shape | Lane `t` uses |
| --- | --- | --- |
| Packed weights | `(1, 128)` bytes | Four bytes starting at `4*t` in one 32-bit copy |
| Scales | `(1, 8)` | Slot `t // 4` |
| BF16 output | `(1, 256)` | Eight slots starting at `8*t` |

K must be a positive multiple of 32. At K = 288, the second GPU tile contains one scale group, so only its first four lanes decode. At `(N, K) = (2, 512)`, each row has 256 packed bytes and 16 scale bytes. The second block of a row reads packed bytes 128–255 and scale slots 8–15, then writes BF16 weights 256–511. Every lane loads one complete 32-bit word and stores eight BF16 values.

The kernel sets up the input and output copy plans before loading the packed weights and scales. Each lane owns eight consecutive BF16 values, or 16 bytes. A 16-byte-aligned output uses a 128-bit copy atom for the lane's full group. Other output addresses use a 16-bit copy atom with BF16 alignment.

## Practice

Fill the two expressions in [practice.py](practice.py).

1. `scale_slot` selects the scale shared by the lane’s eight weights.
2. `even_codes` extracts the four magnitude selectors from the low nibbles of the packed word.

The checker compares the LUT decoder with a CPU reference at K = 32, 256, 288, and 512 and checks guard values around the output. It also checks all 4,096 code and scale pairs, including negative zero and NaN scales. Both scripts run independently. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/03-register-lut/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/03-register-lut/solution.py
```

## Benchmark the LUT decoder

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/03-register-lut/benchmark.py
```

## Revision question

Why does lane 4 use a different scale from lane 3 even though their words are adjacent?

<details><summary>Answer</summary>

Lane 3 writes weights 24–31 in the block. Lane 4 writes weights 32–39, so it starts the next group of 32 and uses scale slot 1.

</details>

[Previous · Decode with one packed byte per lane](../README.md#give-each-lane-one-packed-byte) · [MXFP4 W4A16](../../rdna3/w4a16/README.md) · [Next · Decode MXFP4, then run BF16 matmul](../../rdna3/w4a16/02-dequant-matmul/README.md) · [Optional · Scale reuse](../05-scale-reuse/README.md)
