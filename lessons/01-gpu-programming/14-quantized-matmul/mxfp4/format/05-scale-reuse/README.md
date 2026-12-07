# 05 · Reuse one MXFP4 scale across four words

MXFP4 uses one E8M0 scale for every 32 consecutive weights in an output channel. The [register LUT lesson](../03-register-lut/README.md) gives each lane eight of those weights, so four lanes each load the same scale byte. Give the entire 32-weight group to one lane and it can load the scale once, then use it for all four eight-weight lookups. [OCP MX format specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf#page=10)

## Tile in complete scale groups

The decoded matrix is `W[N, K]`. Each block still uses 32 lanes and covers one output channel. Each lane now owns 32 decoded weights, so one block covers 1,024 weights. Apply `fx.flat_divide` to each global view using its own storage units, then use the same `(channel, K tile)` coordinates to slice all three views.

| Tensor | Global shape | Block tile | Lane `t` owns within the tile |
| --- | --- | --- | --- |
| Packed weights | `(N, K // 2)` | `(1, 512)` | 16 bytes starting at `16 * t` |
| Scale bytes | `(N, K // 32)` | `(1, 32)` | Scale slot `t` |
| BF16 output | `(N, K)` | `(1, 1024)` | 32 values starting at `32 * t` |

K must be a positive multiple of 32. A final GPU tile may have fewer than 32 active lanes, and each active lane owns one full group. The launcher infers `N` and `K` from the packed tensor, whose second dimension counts bytes.

![The previous decoder assigns the four words in scale group 1 to lanes 4 through 7. The scale-reuse decoder assigns all four words to lane 1, which loads the scale once.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/format/05-scale-reuse/scale-group-ownership.svg)

Follow lane 1 in the diagram. Its four words begin at packed offsets 16, 20, 24, and 28 within the tile. They write K slots 32–63. In row 1 of a `(2, 2048)` matrix, the second K tile starts at weight 1,024. Lane 1 in that tile reads packed bytes 528–543 and scale slot 33 of row 1, then writes weights 1,056–1,087 of that row.

## Load the scale before the word loop

The packed copy gives the lane a 16-byte register fragment. The scale copy gives it one byte at `scale_slot = lane`. The scale load and exponent calculation sit outside the word loop.

```python
fx.copy(scale_copy_atom, scale_source, scale_register)
scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
power = scale_byte - 128
```

The exponent passed to `ldexp` applies the E8M0 scale and cancels the factor of two in the LUT. A scale byte of 126 gives a multiplier of 0.5 for all 32 original magnitudes.

For each `word_slot`, take four bytes starting at `word_slot * BYTES_PER_WORD` in the lane's packed fragment. Pack them into one register word and run the same even and odd lookups as in step 03. Apply the original sign and the saved exponent to each result. Place the eight BF16 values starting at `word_slot * WEIGHTS_PER_WORD` in the output fragment. The final copy writes the whole group with 128-bit atoms when the output address is 16-byte aligned.

The fused kernel uses the same pattern when staging B directly in registers. A lane reads the scale for one column and reuses it as it decodes successive eight-value K chunks. [Fused register path](../../rdna3/w4a16/03-fused-dequant-matmul/solution.py#L936)

## Compare the two ownership layouts

For the same 1,024 weights, step 03 uses four blocks and issues 128 scale reads across their lanes. This step uses one block and issues 32. Both touch the same 32 distinct scale addresses. The new layout also gives each lane four times as much weight work and launches one quarter as many blocks.

On Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1, both decoders used the same packed inputs and preallocated aligned BF16 output. These are median GPU times from 33 shuffled pairs of samples per shape. Each sample timed eight replays of a warmed 16-launch graph.

| Decoded shape `(N, K)` | Step 03 register LUT | Step 05 scale reuse |
| --- | ---: | ---: |
| `(2, 1024)` | 1.97 µs | 2.10 µs |
| `(256, 3072)` | 5.52 µs | 5.38 µs |
| `(5760, 3072)` | 204.79 µs | 215.03 µs |

Scale reuse helped at the middle shape and took longer at the smallest and largest shapes. The timings compare the complete ownership layouts, including the changes in work per lane and block count. For the middle shape, the generated kernel has one byte-scale load and eight LUT permutes per block. Step 03 has one byte-scale load and two LUT permutes per block. The compiler's VGPR count rises from 26 to 89.

## Practice

Fill the two expressions in [practice.py](practice.py).

1. `scale_slot` selects the scale for the lane's entire 32-weight group.
2. `first_byte` selects the first byte of the current word in the lane's 16-byte packed fragment.

The checker compares every BF16 weight with a CPU reference for K = 1,024, 1,056, and 2,048, checks guard values around an offset output buffer, and covers all 4,096 code and scale pairs, including negative zero and NaN scales. [Worked solution](solution.py)

Run from the repository root.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/05-scale-reuse/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/05-scale-reuse/solution.py
```

The starter reports the first missing expression. The completed exercise reports that scale reuse matches the reference for all three K sizes and all code and scale pairs.

## Revision question

If lane 1 moved its four-word window eight weights forward, which words could still use scale slot 1?

<details><summary>Answer</summary>

The first three words cover local K slots 40–63 and can reuse scale slot 1. The last word covers slots 64–71 and needs scale slot 2. Aligning the four-word window to the start of a 32-weight group gives one scale for the whole window.

</details>

[Previous · Register LUT](../03-register-lut/README.md) · [MXFP4 format](../README.md) · [Next · Look up scaled BF16 bytes](../06-scaled-bf16-lut/README.md) · [Fused register lookup](../../rdna3/w4a16/03-fused-dequant-matmul/README.md)
