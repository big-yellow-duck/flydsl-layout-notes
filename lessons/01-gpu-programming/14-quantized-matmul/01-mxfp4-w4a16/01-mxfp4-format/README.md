# 14.1.1 · Read an MXFP4 weight

Stage 15 loads each weight of B as a BF16 value. MXFP4 stores each weight as a four-bit code and shares a scale across 32 weights. This saves storage by offering a small set of values at a scale chosen for the group. In **W4A16**, B uses four-bit weight codes and A keeps its 16-bit BF16 activations. [Stage 15 · Mixed-width edge loads](../../../13-matmul/15-edge-load-widths/README.md)

## Start with one 1D block

A full MXFP4 block represents 32 weights. Each packed byte holds two four-bit codes, called nibbles. One scale applies to the entire block.

| Tensor | Shape | Contents |
| --- | --- | --- |
| `b_packed` | `(16,)` | 16 `uint8` bytes, each holding two FP4 codes |
| `b_scales` | `(1,)` | One E8M0 scale stored as a `uint8` byte |
| Dequantized weights | `(32,)` | 32 decoded values multiplied by the same scale |

For weight index `i` from 0 to 31, read `b_packed[i // 2]`. The low nibble (bits 0–3) gives the code for even `i`, and the high nibble (bits 4–7) gives the code for odd `i`. Both weights use `b_scales[0]`.

For example, if the first byte is `0x32`, weight 0 uses code `0x2` and weight 1 uses code `0x3`. These decode to `1.0` and `1.5`. With a scale byte of `126`, the shared multiplier is `0.5`, so the first two dequantized weights are `0.5` and `0.75`.

### When the final block is partial

In this lesson's packing layout, a 1D vector of 24 weights uses 12 packed bytes and one scale. For any valid index `i`, the scale is still `b_scales[i // 32]`. A vector of 56 weights uses 28 packed bytes and two scales. The first covers indices 0–31, and the second covers indices 32–55.

The decoder needs the logical weight count to check bounds before reading or writing. For example, vectors of 23 and 24 weights both use 12 bytes. With 23 weights, the last byte's high nibble is unused and the decoded shape is `(23,)`. Checkpoint exporters may pad the final block to 32 slots, so the stored shape depends on the export layout.

### Practice decoding a vector

In the [1D practice](1d/practice.py), fill in the packed byte count, scale count, and decoded output shape from `weight_count`. Round up to count a byte that holds only one code and a scale that covers a partial block. The exercise passes the vector to the scalar GPU decoder as a single-column matrix, so consecutive vector positions share a scale in groups of 32.

Run from the repository root.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/1d/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/1d/solution.py
```

The starter reports the first unfinished TODO. The [1D solution](1d/solution.py) checks every decoded value for lengths 32, 24, 23, and 56. The 23-weight case checks that the unused high nibble stays out of the output. In the 56-weight case, the scale changes at index 32, where the first value of the tail is `2.0`.

## What fits in four bits

An E2M1 code has one sign bit, two exponent bits, and one mantissa bit. The low three bits select a magnitude. Add the sign bit to get the negative form, including signed zero.

| Low three bits | `000` | `001` | `010` | `011` | `100` | `101` | `110` | `111` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2M1 magnitude | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |

A shared E8M0 scale multiplies these levels by a power of two. A byte of `126` gives `2^(126 − 127) = 0.5`, so the first positive levels become `0.25`, `0.5`, and `0.75`. To quantize a weight of `0.30` at this scale, divide by `0.5` to get `0.60` and round to the nearest E2M1 value, `0.5` (code `0x1`). Dequantization multiplies by the scale again and recovers `0.25`. A larger scale extends the range, and the gaps between levels grow with it. E8M0 reserves byte `255` for a NaN scale. [OCP Microscaling Formats v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf)

## Pack a 2D weight matrix along K

Store the logical weight matrix as `(N, K)`, with one output channel per row and one input feature per column. Packing along K treats each row as its own 1D vector. Each row starts a fresh byte and a fresh scale block, so its last high nibble is unused when K is odd.

| Tensor | Shape | Lookup for output channel `n` and input feature `k` |
| --- | --- | --- |
| `b_packed` | `(N, math.ceil(K / 2))` | `b_packed[n, k // 2]`, low nibble for even `k`, high for odd `k` |
| `b_scales` | `(N, math.ceil(K / 32))` | `b_scales[n, k // 32]` |
| Dequantized weights | `(N, K)` | One decoded value at `[n, k]` |

In the [2D practice](2d/practice.py), derive the input shapes, then select the matching weight and scale rows for each output channel. The exercise decodes each row with the 1D solution and stacks the results. With `N = 2` and `K = 33`, each row has 17 packed bytes and two scales. In row 0, weight 32 uses the low nibble of byte 16 (`0x2` in `0x32`) and scale byte 128, giving `1.0 × 2 = 2.0`.

Run from the repository root.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/2d/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/2d/solution.py
```

The [2D solution](2d/solution.py) checks all 66 decoded weights. The last column is `[2.0, 0.5]` because each output channel has its own tail scale.

## Map each packed block to its scale

Start with a single output channel. A full block has 16 packed bytes and one scale. With `G = math.ceil(K / 32)` blocks, use the same coordinate `(byte_in_block, block)` for both lookups.

| View | Shape | Strides | Byte offset within the channel |
| --- | --- | --- | --- |
| Packed weights | `(16, G)` | `(1, 16)` | `byte_in_block + 16 * block` |
| Scales | `(16, G)` | `(0, 1)` | `block` |

**The zero stride broadcasts the scale.** Moving from byte 0 to byte 15 changes the packed offset while the scale offset stays fixed. Advancing the block changes the scale offset by one. Both nibbles in each byte use that scale.

For a matrix, prepend the output channel to the coordinate. The packed layout advances by `math.ceil(K / 2)` bytes per channel, and the scale layout advances by `G` bytes per channel. For `K = 33`, the second block has only one stored byte per channel. The layouts describe a full 16-byte tile, so the kernel checks the packed row width before mapping a byte. A decoder also checks the logical weight count before using the final high nibble.

In the [block layout practice](2d/block_layout_practice.py), fill in the scale layout using the shared block shape. The [solution](2d/block_layout_solution.py) checks every stored byte of a 56-weight vector and a `(2, 33)` matrix. For channel 1 of the matrix, the last byte maps to packed offset 33 and scale offset 3.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/2d/block_layout_practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/2d/block_layout_solution.py
```

## Decode an individual weight with an identity layout

Use an identity layout over the **logical** weights, with shape `(K,)` for a vector or `(N, K)` for a matrix. `fx.make_view` pairs it with a zero coordinate to create a coordinate-only view. `fx.flat_divide` groups the coordinates into 32-position tiles along K, and `fx.slice` selects the current tile. Each valid lane reads its own logical coordinate from that tile.

The practice programs use the same Torch fixtures and expected BF16 outputs as the earlier 1D and 2D exercises. Each valid lane loads from both input tensors, decodes one FP4 code, and stores the scaled BF16 value at the logical coordinate it owns.

In 1D, fill in the packed byte coordinate, nibble shift, and scale coordinate. Each lane selects a one-byte slice from each input and a one-element slice from the output. `fx.make_fragment_like` allocates lane-local fragments, and `fx.copy` loads the two input bytes into those fragments. The lane decodes and scales its value, writes it to its BF16 output fragment, and copies that fragment to its output slice.

In 2D, define the memory movement before decoding, following the [naive matmul copy-plan walkthrough](../../../13-matmul/00-naive/README.md). Each block selects 16 packed bytes, one scale byte, and 32 output slots from one channel. All three tile views use the coordinate `(nibble_in_byte, byte_in_block)`. Fill in the packed and scale strides. The packed view advances once per byte, the scale stays fixed across the tile, and the output advances once per logical weight.

`fx.make_tiled_copy` uses one thread/value layout for both the 8-bit load plan and the 16-bit store plan. Each lane partitions the two input tiles with `partition_S` and its output tile with `partition_D`. Lanes 0 and 1 load the same packed byte and scale into their own register fragments. The nibble shift selects a different code in each lane. Each lane writes one BF16 register value and copies it back to its own output slot.

| Exercise | Practice | Solution | Decoded checkpoint |
| --- | --- | --- | --- |
| 1D | [Layout practice](1d/layout_practice.py) | [Layout solution](1d/layout_solution.py) | Weight 32 of the 56-weight vector is `2.0` |
| 2D | [Layout practice](2d/layout_practice.py) | [Layout solution](2d/layout_solution.py) | The final column of the `(2, 33)` matrix is `[2.0, 0.5]` |

Trace block `(x, y) = (1, 1)` in the 2D exercise. Lane 0 owns weight `(1, 32)`. It loads `packed[1, 16] = 0x54` and `scales[1, 1] = 125`. The low nibble decodes to `2.0`, and the scale multiplies it by `0.25`, so the lane stores `0.5` at `out[1, 32]`. The other lanes in that tile skip the loads and store because their K indices are out of bounds.

From the repository root, run each starter with `pixi run python` and its path below. Replace `layout_practice.py` with `layout_solution.py` to run the completed decoder.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/1d/layout_practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/2d/layout_practice.py
```

## Follow the scalar kernel's row-major packing

The next exercise uses B with shape `(K,N) = (33,3)` and packs adjacent codes from the flattened matrix. The scale groups still run along K. For each column, rows `0–31` share one scale. Row `32` starts a second, partial K block with its own scale. The scale matrix has shape `(2,3)` and stores the following bytes.

| K rows | Scale for column 0 | Scale for column 1 | Scale for column 2 |
| --- | ---: | ---: | ---: |
| 0–31 | 128 | 127 | 126 |
| 32 | 129 | 126 | 125 |

![Rows 0 through 31 of B share one scale per column. Row 32 uses a new scale row. In column 1, E8M0 bytes 127 and 126 give scales 1 and 0.5.](../../../../../assets/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/block-scales.svg)

Follow column 1 down the diagram. The same code `0x1` would give `0.5` in the first block and `0.25` in the second block. The code and scale are addressed separately. The scale row is `k // 32` for K coordinate `k`.

This lesson packs the weight codes consecutively in row-major order. Even flat indices use a byte's low nibble, the low four bits. Odd flat indices use its high nibble. In the exercise, byte `0x32` holds code `0x2` for `B[0,2]` in its low nibble and code `0x3` for `B[1,0]` in its high nibble. The row boundary falls between the two nibbles.

The 99 weights take 50 packed bytes and six scale bytes. A dense BF16 B takes 198 bytes. The last packed byte has one unused high nibble, and the last K block still needs one scale per column.

## Revision question

If `B[32,1]` has code `0x1`, which scale byte applies, and what value does the decoder return?

<details><summary>Answer</summary>

The scale is `b_scales[1,1] = 126` because `32 // 32 = 1`. Code `0x1` has magnitude `0.5`, so the decoded value is `0.5 × 2^(126 − 127) = 0.25`.

</details>

[Previous · Mixed-width BF16 edge loads](../../../13-matmul/15-edge-load-widths/README.md) · [MXFP4 W4A16](../README.md) · [Next · Decode one weight per thread](../02-scalar-dequant/README.md)
