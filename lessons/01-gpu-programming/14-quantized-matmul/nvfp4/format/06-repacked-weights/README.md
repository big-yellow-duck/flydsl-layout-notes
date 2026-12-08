# 06 · Decode repacked NVFP4 weights to BF16

Lesson 05 reuses one E4M3FN scale across both packed words of a K16 group. Here, prepare fixed-scale weights once using the same storage as the fused inference lesson. Each workgroup reads a compact weight tile, and each lane gets BF16 values from a table that includes both scales. The result is a dense channel-first matrix `W[N,K]`. [Scale reuse](../05-scale-reuse/README.md) · [Fused repacked weights](../../rdna3/w4a16/06-repacked-weights/README.md)

## Repack the checkpoint

Start with `N=65` and `K=80`. Checkpoint `packed` has shape `(65,40)`, and `scales` has shape `(65,5)`. Follow channel 64, K64–79. Its eight packed bytes are `0x32`, its scale byte is `0x3c` (1.5), and its FP32 tensor divisor is 2.

The repacker groups the checkpoint into 64-channel × K64 tiles. It pads the final tiles with whole K16 groups and channels. Each stored K16 group still contains eight weight bytes in checkpoint nibble order and one scale byte. The last axes in both prepared tensors are contiguous.

| Tensor | Prepared shape | Worked shape |
| --- | --- | --- |
| `prepared.packed` | `(ceil(N/64), ceil(K/64), 64, 32)` | `(2, 2, 64, 32)` |
| `prepared.scales` | `(ceil(N/64), ceil(K/64), 64, 4)` | `(2, 2, 64, 4)` |
| `prepared.palette` | `(256, 4)` int32 words | `(256, 4)` |

After padding, reshape each input into `(channel_tile, local_channel, k_tile, width)`. Move the K-tile axis before the local channel axis and copy the resulting order into contiguous storage.

```python
channel_first_tiles = rows.reshape(n_tiles, TILE_N, k_tiles, width)
tiles = channel_first_tiles.transpose(1, 2)
return tiles.clone(memory_format=torch.contiguous_format)
```

Here `width` is 32 weight bytes or four scale bytes. Channel 64 maps to channel tile 1, local channel 0. K64 maps to K tile 1, local K0. So `packed[64,32:40]` moves to `prepared.packed[1,1,0,0:8]`, and `scales[64,4]` moves to `prepared.scales[1,1,0,0]`.

![The prepared weight and scale tile supplies palette row 0x3c and produces BF16 values 0.75 and 1.125.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/format/06-repacked-weights/tiled-dequant.svg)

## Select the tile and decode a group

The trace launches four blocks of 32 threads with `Config(16, 32)`. Block 3 selects prepared tile `(1,1)`. The packed and scale buffers retain their rank-four storage views. The output tile comes from dividing the original `(65,80)` BF16 view by `(64,64)`. Lane 0 takes local row 0, local K0–15. Its scale slot is `local_k // 16 = 0`. Lanes skip whole spans outside logical N or K.

During preparation, each raw E4M3FN byte selects one of 256 palette rows. A row contains eight BF16 results computed by multiplying the E2M1 magnitudes by the block scale and then by the FP32 tensor multiplier before rounding. The preparation code turns a divisor into its reciprocal. Each 16-byte row stores eight low bytes followed by eight high bytes, for 4 KiB total.

```python
scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
palette_source = fx.slice(palette_rows, (0, None, scale_byte, 0))
fx.copy(palette_atom, palette_source, palette_register)
```

The lane reuses this row for both eight-weight words. Byte permutations select low and high BF16 bytes using the three magnitude bits of each nibble. The nibble's sign XORs into the high byte, then the result goes back into consecutive K order. In `0x32`, the low code 2 selects `1 × 1.5 ÷ 2 = 0.75` at K64, and high code 3 selects `1.5 × 1.5 ÷ 2 = 1.125` at K65. With an aligned output, the lane writes two 128-bit copies into `W[64,64:80]`.

```python
prepared = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
weights = dequantize_repacked_weights(prepared, config=Config(16, 32))
```

Reuse `prepared` while the checkpoint weights and both scales are fixed. The decoder also accepts the prepared object from the fixed-scale fused lesson.

## Compare standalone decode

On Radeon 8060S (`gfx1151`), both decoders wrote the same dense BF16 weights into a preallocated output. The sweep tried eight and 16 weights per lane with 32, 64, 128 and 256 threads. The fastest prepared configurations below were remeasured in two shuffled rounds of nine batches and five graph replays per batch. GPU events timed each replay. The final column starts with the original checkpoint layout and runs preparation on every replay. [Lesson 05 decoder and tuning](../05-scale-reuse/timings.md)

| Workload `(N,K)` | Lesson 05 (ms) | Lesson 06 prepared (ms) | Weights/lane × threads | Prepare + decode (ms) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic `(256,3072)` | 0.0092 | 0.0079 | 16 × 256 | 0.0657 |
| Qwen3.8-27B down `(5120,17408)` | 1.005 | 1.134 | 16 × 256 | 1.772 |
| Qwen3.8-27B gate `(17408,5120)` | 1.002 | 1.085 | 8 × 256 | 1.709 |

The prepared path cut about 14% from the medium case. It took about 13% longer on down and 8% longer on gate. Standalone decode still has to write every BF16 value to global memory, and each group also issues the palette lookup. These measurements cover the combined layout and lookup change. [Qwen checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615/model.safetensors)

## Practice

1. Set `tiles` by moving the K-tile axis before the local channel axis. The scaffold pads and reshapes each tensor before your transpose.
2. Set `scale_slot` from the lane's first local K coordinate. Two adjacent eight-weight spans share one K16 scale.
3. Set `palette_source` to all four words in the row selected by the raw scale byte. Block 3, lane 0 reads row 60.

The checker restores both checkpoint tensors from tiles, verifies the dense result and offset output buffers, and exercises all 4,096 code–scale pairs. [Practice](practice.py) · [Worked solution](solution.py)

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format
pixi run --locked python "$format/06-repacked-weights/practice.py"
pixi run --locked python "$format/06-repacked-weights/solution.py"
```

**Revision question.** Which palette row and scale slot would an eight-weight lane use for channel 64, K72–79?

<details>
<summary>Answer</summary>

Its local K starts at 8, so `8 // 16 = 0`. It reads `prepared.scales[1,1,0,0]` and uses palette row `0x3c`, just like the lane covering K64–71.

</details>

[Previous · Reuse one scale](../05-scale-reuse/README.md) · [Format](../README.md) · [Next · Decode and run BF16 matmul](../../rdna3/w4a16/02-dequant-matmul/README.md)
