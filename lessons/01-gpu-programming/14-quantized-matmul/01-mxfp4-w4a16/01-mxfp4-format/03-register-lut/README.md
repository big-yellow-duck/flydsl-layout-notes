# Decode checkpoint-style MXFP4 with a register LUT

Give each lane four packed bytes from one output channel. A register lookup expands their eight FP4 nibbles into magnitudes, and the lane applies the E8M0 scale that covers the whole word. The result is a dense BF16 `W[N, K]` matrix. [Arithmetic and checkpoint layouts](../README.md#give-each-lane-one-packed-byte)

## Trace one word

Four bytes in memory order, `[0x91, 0xb2, 0xd4, 0xf6]`, form the little-endian register word `0xf6d4b291`. The three low bits of each E2M1 code select its magnitude. The lookup table stores **twice** each magnitude, so even the half-integer magnitudes fit in bytes.

| Selector | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Table byte | 0 | 1 | 2 | 3 | 4 | 6 | 8 | 12 |

Pack entries 0–3 into `0x03020100` and entries 4–7 into `0x0C080604`. In `fx.rocdl.perm_b32(high, low, selectors)`, each selector byte chooses one byte from the two table registers. Selectors 0–3 read from `low`, and selectors 4–7 read from `high`. One lookup uses the low nibble of each packed byte, and the other uses the high nibble.

![Each packed byte yields one even and one odd selector. Two permute operations return the table bytes for those selectors.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/04-lut-decode/register-lookup.svg)

Read the column for `0xd4`. Its selectors are 4 and 5, so the table returns 4 and 6. Restore the sign from bit 3 of each original nibble. Then `ldexp(value, scale_byte - 128)` applies E8M0 scaling and cancels the factor of two in the table. With scale byte 126, the two decoded values from `0xd4` are `1.0` and `-1.5`. A scale byte of 255 produces NaN.

## Map the word to a channel and K tile

The 2D kernel uses `fx.idx2crd` to map a flat block ID to `(channel, K tile)`. A full block has 32 lanes and covers one 256-weight interval in a single channel. Lane `t` owns eight consecutive weights beginning at `8*t` within that interval. Since an E8M0 scale covers 32 weights, four lanes share each scale slot.

![A full block assigns eight scale slots to groups of four lanes. Each group covers 32 contiguous weights within one channel.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/03-register-lut/word-ownership.svg)

| Block view | Full tile shape | Lane `t` uses |
| --- | --- | --- |
| Packed weights | `(1, 128)` | Four bytes starting at `4*t` |
| Scales | `(1, 8)` | Slot `t // 4` |
| BF16 output | `(1, 256)` | Eight slots starting at `8*t` |

The packed copy plan uses four 8-bit slots per lane. The lane zeroes the four registers and predicates each load. The lane then assembles the register word from those four slots and loads its scale through the separate scale plan. The output copy uses eight 16-bit slots with one predicate per logical weight.

At `K = 257`, lane 0 of the second K tile owns logical weight 256. It reads packed byte 128 and scale group 8. The first packed byte slot and first BF16 store are valid. The three remaining byte slots stay zero and the other seven stores are masked. No padding is needed in the tensor allocation.

## Practice

Fill the three expressions in [practice.py](practice.py).

1. `scale_slot` selects the scale shared by the lane’s eight weights.
2. `load_byte_is_valid` checks the logical index of the first weight in the byte you are about to load.
3. `even_codes` extracts the four magnitude selectors from the low nibbles of the packed word.

The checker compares both decoders with a CPU reference at `K = 5, 33, 257, 2880` and checks guard values around the output. It also checks all 4,096 code and scale pairs, including negative zero and NaN scales. Both scripts run independently. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/03-register-lut/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/03-register-lut/solution.py
```

## Measure arithmetic versus lookup

Both variants use the same four-byte ownership, tiled copies, predicates, scale application, and BF16 stores. Only magnitude decode changes. The benchmark uses GPU events around warmed graph replays and preallocates the output. It checks both variants against the reference and verifies that replay reads changed packed bytes. The compiled `K = 2880` LUT kernel contains two `v_perm_b32` instructions. The matched arithmetic kernel contains none.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/03-register-lut/benchmark.py
```

Median time per decode launch on AMD Radeon 8060S Graphics (`gfx1151`), with FlyDSL 0.4.1 and HIP 7.16.26385.

| Weight shape `(N, K)` | Arithmetic | LUT | Arithmetic / LUT |
| --- | ---: | ---: | ---: |
| `(2, 257)` | 2.36 µs | 2.34 µs | 1.01× |
| `(256, 2880)` | 11.93 µs | 11.22 µs | 1.06× |
| `(5760, 2880)` | 222.99 µs | 220.00 µs | 1.01× |

The odd-tail case is near parity. The LUT reduced median time by about 6% for 256 channels and about 1% at the full expert shape. These timings hold lane ownership fixed and measure standalone decode on this GPU. [Raw samples and replay settings](../../results/standalone-lut-gfx1151.json)

## Revision question

Why does lane 4 use a different scale from lane 3 even though their words are adjacent?

<details><summary>Answer</summary>

Lane 3 writes weights 24–31 in the block. Lane 4 writes weights 32–39, so it starts the next group of 32 and uses scale slot 1.

</details>

[Previous · Decode with one packed byte per lane](../README.md#give-each-lane-one-packed-byte) · [MXFP4 W4A16](../../README.md) · [Reference · Fused register lookup](../../04-lut-decode/README.md)
