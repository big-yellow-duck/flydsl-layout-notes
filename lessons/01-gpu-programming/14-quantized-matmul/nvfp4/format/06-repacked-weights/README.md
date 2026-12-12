# 06 · Decode repacked NVFP4 weights to BF16 or FP16

[Lesson 05](../05-scale-reuse/README.md) reuses one scale across two eight-weight words. Here we prepare weights once in the split-nibble layout used by vLLM’s RDNA3 backend. The standalone FlyDSL kernel in `dequant.py` writes a dense matrix `W[N,K]`. The fused dot kernel performs the same lookup inside its K loop and consumes the values immediately.

## Split each word before tiling

Each checkpoint byte contains two adjacent codes. For each group of eight weights, move the first four codes into the low nibbles and the next four into the high nibbles. Each entry below lists the low nibble first.

| Layout | Byte 0 | Byte 1 | Byte 2 | Byte 3 |
| --- | --- | --- | --- | --- |
| Checkpoint | K0, K1 | K2, K3 | K4, K5 | K6, K7 |
| Prepared | K0, K4 | K1, K5 | K2, K6 | K3, K7 |

For codes 0 through 7, hex bytes `10 32 54 76` become `40 51 62 73`. This preserves all four bits of every code, including the sign bit. The low and high nibble lookups now each yield four consecutive K positions. The decoder assembles the BF16 or FP16 bytes directly in output order.

Start with `N=65` and `K=80`. Checkpoint `packed` has shape `(65,40)`, and `scales` has shape `(65,5)`. Follow channel 64, K64–79. Its eight packed bytes are `0x32`, its scale byte is `0x3c` (1.5), and its FP32 tensor divisor is 2.

Each four-byte run of `32 32 32 32` becomes `22 33 22 33` in hex. The repacker then pads to 64-channel × K64 tiles. The same K16 scale still covers both words.

| Tensor | Prepared shape | Worked shape |
| --- | --- | --- |
| `prepared.packed` | `(ceil(N/64), ceil(K/64), 64, 32)` | `(2, 2, 64, 32)` |
| `prepared.scales` | `(ceil(N/64), ceil(K/64), 64, 4)` | `(2, 2, 64, 4)` |
| `prepared.tables` | `(2, 256, 4)` int32 words | `(2, 256, 4)` |

After padding, reshape each input into `(channel_tile, local_channel, k_tile, width)`. Move the K-tile axis before the local channel axis and copy the resulting order into contiguous storage.

```python
channel_first_tiles = rows.reshape(n_tiles, TILE_N, k_tiles, width)
tiles = channel_first_tiles.transpose(1, 2)
return tiles.clone(memory_format=torch.contiguous_format)
```

Here `width` is 32 weight bytes or four scale bytes. Channel 64 maps to channel tile 1, local channel 0. K64 maps to K tile 1, local K0. The split bytes go into `prepared.packed[1,1,0,0:8]`, and `scales[64,4]` moves to `prepared.scales[1,1,0,0]`.

![The prepared weight and scale tile supplies palette row 0x3c and produces BF16 values 0.75 and 1.125.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/format/06-repacked-weights/tiled-dequant.svg)

## Select the tile and decode a group

The launch geometry is fixed. Each 256-thread block owns one panel. Thread `t` selects local channel `t // 4` and scale slot `t % 4`. Each lane reads eight bytes and one scale. A lane skips the group if its channel or first K position is outside the logical matrix.

The trace launches four blocks. Block 3 selects tile (1, 1). Lane 0 reads channel 64, K64–79. Its scale byte `0x3c` indexes row 60 of the selected table.

Preparation multiplies the E4M3FN block scale by the FP32 tensor multiplier, then multiplies by each E2M1 magnitude before rounding. For a divisor, use its reciprocal as the multiplier. Table 0 holds BF16 and table 1 holds FP16. Each 4 KiB table has 256 rows. Each row stores eight low bytes followed by eight high bytes.

```python
index = fx.Int32(scale[0]) & 255
palette_source = fx.slice(palette, (index, None))
```

The lane loads all four int32 words once and reuses them for both K8 words. Byte permutations select magnitudes, and an XOR applies each sign to the high byte. The low nibbles of `0x22` and `0x33` give codes 2 and 3 at K64 and K65. Their values are `1 × 1.5 ÷ 2 = 0.75` and `1.5 × 1.5 ÷ 2 = 1.125`. The lane writes two 128-bit stores.

```python
prepared = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
bf16 = dequantize_repacked_weights(prepared)
fp16 = dequantize_repacked_weights(prepared, dtype=torch.float16)
```

Reuse the prepared object while weights and scales stay fixed. The [fused WMMA lesson](../../rdna3/w4a16/06-repacked-weights/README.md) and [packed-dot lesson](../../rdna3/w4a16/07-packed-dot-gemv/README.md) prepare the same bytes, scale panels and tables. For an unaligned caller-supplied output view, the lesson wrapper copies from an aligned temporary after decoding.

## Practice

1. Combine K0 and K4 from checkpoint bytes `b0` and `b2` into `first_byte`.
2. Move the K-tile axis before the local channel axis in `tiles`.
3. Convert the scale byte to an unsigned table index with `fx.Int32(scale[0]) & 255`.

The checker verifies split bytes, scale tiles, padding and offset output buffers. It checks all 4,096 code–scale pairs in both output formats against a direct checkpoint decode. [Practice](practice.py) · [Worked solution](solution.py)

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format
pixi run --locked python "$format/06-repacked-weights/practice.py"
pixi run --locked python "$format/06-repacked-weights/solution.py"
```

**Revision question.** Where does K68 land in the prepared word for channel 64, and which scale does it use?

<details>
<summary>Answer</summary>

K68 is position 4 in the word starting at K64. It occupies the high nibble of `prepared.packed[1,1,0,0]` and shares `prepared.scales[1,1,0,0]` with K64–79.

</details>

<details>
<summary>Historical timings for the earlier checkpoint-order decoder</summary>

These measurements predate the split-nibble layout and fixed launch geometry.

On Radeon 8060S (`gfx1151`), both decoders wrote the same dense BF16 weights into a preallocated output. The sweep tried eight and 16 weights per lane with 32, 64, 128 and 256 threads. The fastest prepared configurations below were remeasured in two shuffled rounds of nine batches and five graph replays per batch. GPU events timed each replay. The final column starts with the original checkpoint layout and runs preparation on every replay. [Lesson 05 decoder and tuning](../05-scale-reuse/timings.md)

| Workload `(N,K)` | Lesson 05 (ms) | Lesson 06 prepared (ms) | Weights/lane × threads | Prepare + decode (ms) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic `(256,3072)` | 0.0092 | 0.0079 | 16 × 256 | 0.0657 |
| Qwen3.8-27B down `(5120,17408)` | 1.005 | 1.134 | 16 × 256 | 1.772 |
| Qwen3.8-27B gate `(17408,5120)` | 1.002 | 1.085 | 8 × 256 | 1.709 |

The prepared path cut about 14% from the medium case. It took about 13% longer on down and 8% longer on gate. Standalone decode still has to write every BF16 value to global memory, and each group also issues the palette lookup. These measurements cover the combined layout and lookup change. [Qwen checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615/model.safetensors)

</details>

[Previous · Reuse one scale](../05-scale-reuse/README.md) · [Format](../README.md) · [Next · Decode and run BF16 matmul](../../rdna3/w4a16/02-dequant-matmul/README.md)
