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

In the [1D practice](01-dequant-1d/practice.py), fill in the packed byte count, scale count, and decoded output shape from `weight_count`. Round up to count a byte that holds only one code and a scale that covers a partial block. The scalar GPU decoder assigns one logical weight to each thread and uses one scale per 32 consecutive weights.

Run from the repository root.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/01-dequant-1d/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/01-dequant-1d/solution.py
```

The starter reports the first unfinished TODO. The [1D solution](01-dequant-1d/solution.py) checks every decoded value for lengths 32, 24, 23, and 56. The 23-weight case checks that the unused high nibble stays out of the output. In the 56-weight case, the scale changes at index 32, where the first value of the tail is `2.0`.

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

### From checkpoint storage to WMMA

Storing linear weights as `W[N, K]` is common in inference checkpoints. For example, gpt-oss stores its MoE projection weights as packed FP4 blocks with a scale for each group of 32 consecutive values along the last axis. For one expert, flatten the group and byte axes into a single packed K axis. Each output channel then occupies one row of packed bytes and one row of scales, just as in the table above. [gpt-oss checkpoint format](https://github.com/openai/gpt-oss#precision-format)

The earlier matmul lessons write the right-hand operand as `B[K, N]` so that `C = A @ B`. For the same weight, `B[k, n] = W[n, k]`. A WMMA kernel can load directly from channel-first storage and stage each tile into the lane and register layout its instruction expects. This avoids a separate transpose of the weight buffer. A loader that supports strides can also use a logical `(K, N)` view of the decoded buffer with strides `(1, K)`. A loader written for contiguous `B[K, N]` needs its address calculation changed to read that view.

In the [2D practice](02-dequant-2d/practice.py), derive the input shapes, then select the matching weight and scale rows for each output channel. The local GPU decoder handles each row as a vector, and the launcher stacks the results. With `N = 2` and `K = 33`, each row has 17 packed bytes and two scales. In row 0, weight 32 uses the low nibble of byte 16 (`0x2` in `0x32`) and scale byte 128, giving `1.0 × 2 = 2.0`.

Run from the repository root.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/02-dequant-2d/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/02-dequant-2d/solution.py
```

The [2D solution](02-dequant-2d/solution.py) checks all 66 decoded weights. The last column is `[2.0, 0.5]` because each output channel has its own tail scale.

## Give each lane one packed byte

Start from the unit of storage. One lane loads a packed byte, decodes its low and high nibbles using the same scale, and produces two adjacent BF16 outputs. A 32-lane block covers up to 64 weights from one output channel. The vector exercise uses a single-row view, and the matrix exercise selects a row and a K tile from a 1D grid. [Tiled copy walkthrough](../../../08-tiled-copy/README.md)

| Block view | Full tile shape | Slot selected by lane `t` |
| --- | --- | --- |
| Packed weights | `(1, 32)` | Byte `t` |
| Scales | `(1, 2)` | Scale `t // 16` |
| Output | `(1, 64)` | BF16 slots `2*t` and `2*t + 1` |

For the matrix, `block_layout` maps `(channel, K tile)` to a flat block ID with K tiles advancing first. `fx.idx2crd` recovers the pair from `block_idx.x`. The packed, scale, and output views are each divided with `fx.flat_divide` and sliced at that same block coordinate.

The packed and scale loads use separate tiled copy plans with the same 8-bit atom. Both plans assign one value to each copy slot. The packed plan uses the lane ID as its slot. The scale plan uses `scale_slot`, so lanes 0–15 request the first scale and lanes 16–31 request the second. Each lane partitions both sources with `partition_S`. The output plan uses the packed thread layout with two values per lane, then `partition_D` selects that lane's adjacent BF16 slots.

`fx.make_fragment_like` allocates the lane's registers. The 8-bit copies fill the packed and scale fragments once. The lane decodes and scales both nibbles and fills the output fragment. One predicate per 16-bit store allows the low-nibble result to be written when the high nibble falls outside K.

For `N = 2` and `K = 33`, flat block 1 selects channel 1 and K tile 0. Lane 16 loads `b_packed[1, 16] = 0x54` and `b_scales[1, 1] = 125`. Code `0x4` decodes to `2.0` and the scale multiplies it by `0.25`, giving `out[1, 32] = 0.5`. The store for weight 33 is masked. Lanes 17–31 skip both loads and stores.

### Practice assigning blocks and lanes

| Exercise | Expressions to fill in order | Worked solution | Decoded checkpoint |
| --- | --- | --- | --- |
| [1D layout practice](01-dequant-1d/layout_practice.py) | Use `packed_thread_layout` to assign one byte to each lane, then compute `scale_slot` for that lane. | [1D layout solution](01-dequant-1d/layout_solution.py) | In the 65-weight vector, weights 32 and 64 are `2.0` and `1.0`. |
| [2D layout practice](02-dequant-2d/layout_practice.py) | Use `block_layout` to number K tiles within each channel, then use `output_value_layout` to give each lane two adjacent outputs along K. | [2D layout solution](02-dequant-2d/layout_solution.py) | The final columns for K = 33 and K = 65 are `[2.0, 0.5]` and `[1.0, 8.0]`. |

Both checkers compare every output, including the first lane of a second K tile at K = 65. Run the starters from the repository root. Each reports the first missing expression. Use the corresponding `layout_solution.py` path to run a completed decoder.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/01-dequant-1d/layout_practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/02-dequant-2d/layout_practice.py
```

## Decode a packed word with a register lookup

The LUT exercise gives each lane four packed bytes and keeps the same checkpoint-style channel layout. Two lookups recover the magnitudes for all eight nibbles. Trace one register word, then implement scale ownership and tail masking in the 2D decoder. [Register LUT exercise](03-register-lut/README.md)

## Follow the fused kernel's flat packing

The fused staging lesson uses B with shape `(K,N) = (33,3)` and packs adjacent codes from the flattened matrix. The scale groups still run along K. For each column, rows `0–31` share one scale. Row `32` starts a second, partial K block with its own scale. The scale matrix has shape `(2,3)` and stores the following bytes.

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

[Previous · Mixed-width BF16 edge loads](../../../13-matmul/15-edge-load-widths/README.md) · [MXFP4 W4A16](../README.md) · [Next · Run unfused dequantization](../02-scalar-dequant/README.md)
