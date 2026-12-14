# 06 · Repack NVFP4 weights into panels

[Lesson 05](../../../format/05-scale-reuse/README.md) decodes a block scale once for two eight-weight words. Keep that arithmetic and change how the lane finds its bytes. Repack the checkpoint once, then pass the FP32 tensor scale at each decode.

```python
prepared = repack_nvfp4_weights(packed, scales)
weights = dequantize_repacked_weights(prepared, divisor, scale_is_divisor=True)
```

## Choose the panel shape

`Config.tile_n` counts channels in a panel. `Config.tile_k` counts weights per channel in that panel. Choose both at repack time. The decoder reads `prepared.config`, so the two steps always use the same layout.

```python
config = Config(tile_n=32, tile_k=64)
prepared = repack_nvfp4_weights(packed, scales, config=config)
weights = dequantize_repacked_weights(prepared, divisor, scale_is_divisor=True)
```

One lane owns one K16 group. The checkpoint fixes `GROUP_K = 16`, and each packed word holds `WORD_K = 8` codes. A panel must have positive integer dimensions, contain whole K16 groups and fit in one gfx1151 block of at most 1,024 threads.

| Panel N × K | Groups per channel | Threads per block | Packed bytes | Scale bytes |
| --- | ---: | ---: | ---: | ---: |
| 64 × 64 (default) | 4 | 256 | 2,048 | 256 |
| 32 × 64 | 4 | 128 | 1,024 | 128 |
| 64 × 32 | 2 | 128 | 1,024 | 128 |

The two 128-thread panels illustrate why both dimensions matter. Thread 3 owns channel 0, group 3 in the 32 × 64 panel and channel 1, group 1 in the 64 × 32 panel. Changing the dimensions requires repacking. Use the 64 × 64 default for the panel layout consumed by the vLLM kernels.

## Split each word before tiling

Each checkpoint byte contains two adjacent codes. For each group of eight weights, move the first four codes into the low nibbles and the next four into the high nibbles. Each entry below lists the low nibble first.

| Layout | Byte 0 | Byte 1 | Byte 2 | Byte 3 |
| --- | --- | --- | --- | --- |
| Checkpoint | K0, K1 | K2, K3 | K4, K5 | K6, K7 |
| Prepared | K0, K4 | K1, K5 | K2, K6 | K3, K7 |

For codes 0 through 7, hex bytes `10 32 54 76` become `40 51 62 73`. This preserves all four bits of every code, including the sign bit. The low and high nibble lookups now each yield four consecutive K positions. The decoder can now visit the values in K order.

Start with `N=65` and `K=80`. Checkpoint `packed` has shape `(65,40)`, and `scales` has shape `(65,5)`. Follow channel 64, K64–79. Its eight packed bytes are `0x32`, its scale byte is `0x3c` (1.5), and its FP32 tensor divisor is 2.

Each four-byte run of `32 32 32 32` becomes `22 33 22 33` in hex. The worked example uses the default 64-channel × K64 tiles. The same K16 scale still covers both words.

| Tensor | Prepared shape | Worked shape |
| --- | --- | --- |
| `prepared.packed` | `(ceil(N/tile_n), ceil(K/tile_k), tile_n, tile_k/2)` | `(2, 2, 64, 32)` |
| `prepared.scales` | `(ceil(N/tile_n), ceil(K/tile_k), tile_n, tile_k/16)` | `(2, 2, 64, 4)` |

After padding, reshape each input into `(channel_tile, local_channel, k_tile, width)`. Move the K-tile axis before the local channel axis and copy the resulting order into contiguous storage.

```python
channel_first_tiles = rows.reshape(n_tiles, tile_n, k_tiles, width)
tiles = channel_first_tiles.transpose(1, 2)
return tiles.clone(memory_format=torch.contiguous_format)
```

Here `width` is 32 weight bytes or four scale bytes. Channel 64 maps to channel tile 1, local channel 0. K64 maps to K tile 1, local K0. The split bytes go into `prepared.packed[1,1,0,0:8]`, and `scales[64,4]` moves to `prepared.scales[1,1,0,0]`.

![One K8 word changes from adjacent codes to two groups of four in the low and high nibbles.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/06-repacked-weights/split-nibbles.svg)

## Assign the output panel and K16 groups

The launcher puts `blocks_n * blocks_k` blocks on X. Each block owns a `TILE_N × TILE_K` rectangle of `W[N,K]`. The K panel advances first. For the default 64 × 64 panels and `W[65,80]`, the four blocks cover these output slices after clipping to the matrix bounds.

| Block | Panel | Output |
| ---: | --- | --- |
| 0 | (0, 0) | `W[0:64, 0:64]` |
| 1 | (0, 1) | `W[0:64, 64:80]` |
| 2 | (1, 0) | `W[64:65, 0:64]` |
| 3 | (1, 1) | `W[64:65, 64:80]` |

```python
output_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
block_layout = fx.make_ordered_layout((n_panels, k_tiles), (1, 0))
block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
block_row = fx.get_scalar(block_coords[0])
block_col = fx.get_scalar(block_coords[1])
output_tiles = fx.flat_divide(output_view, (TILE_N, TILE_K))
block = (None, None, block_row, block_col)
output_block_view = fx.slice(output_tiles, block)
```

Each NVFP4 scale covers `GROUP_K = 16` consecutive weights in one row. Divide the block into `1 × 16` spans. A 64 × 64 block has four spans per row, so lanes 0–3 cover row 0 and lane 4 starts row 1.

```python
groups_per_row = TILE_K // GROUP_K
thread_layout = fx.make_ordered_layout((TILE_N, groups_per_row), (1, 0))
lane_coords = fx.idx2crd(fx.thread_idx.x, thread_layout)
local_row = fx.get_scalar(lane_coords[0])
local_group = fx.get_scalar(lane_coords[1])
channel = block_row * TILE_N + local_row
first_k = block_col * TILE_K + local_group * GROUP_K
lane_valid = (channel < n) & (first_k < k)
output_lane_tiles = fx.flat_divide(output_block_view, (1, GROUP_K))
if lane_valid:
    output_lane_view = fx.slice(output_lane_tiles, (0, None, local_row, local_group))
```

The second divide gives `(1, 16, 64, 4)`. The slice fixes the single row inside the span at zero, keeps all 16 values and selects the lane’s local row and group. In block 3, lane 0 owns `W[64,64:80]`. Lane 1 starts at K80 and lane 4 starts at channel 65. Both skip the loads and stores.

## Slice the operands for that output

The packed weight and scale views use the same block coordinate. Each 64 × 64 output tile needs 64 × 32 packed bytes and 64 × 4 scale bytes.

```python
weight_tiles = fx.flat_divide(weight_view, (TILE_N, row_bytes))
scale_tiles = fx.flat_divide(scale_view, (TILE_N, groups_per_row))
weight_block_view = fx.slice(weight_tiles, block)
scale_block_view = fx.slice(scale_tiles, block)
```

The input copies reuse `thread_layout` through `fx.make_layout_tv` and `fx.make_tiled_copy`. Each lane uses `partition_S` to read eight packed bytes and one scale byte. Two 128-bit stores write the two K8 halves of its output span.

In block 3, lane 0 decodes `0x3c` to 1.5 and applies the reciprocal divisor to get 0.75. It reuses this factor for all 16 values. Codes 2 and 3 at K64 and K65 represent 1 and 1.5, so the first outputs are 0.75 and 1.125.

The two register constants from lesson 05 still supply the E2M1 magnitudes. The split word changes which byte and nibble contain each code. For a position `slot` from 0 through 7, `slot // 4` picks the low or high nibble and `slot % 4` picks the byte. Multiply the signed FP32 value by the group scale, then convert to BF16 or FP16. Changing the divisor to 4 halves the outputs while the prepared panels stay the same.

## Practice

1. Combine K0 and K4 from checkpoint bytes `b0` and `b2` into `first_byte`.
2. Move the K-tile axis before the local channel axis in `tiles`.
3. Set `byte_index` for each position of a split K8 word.

The checker verifies split bytes, scale tiles, padding and offset output buffers. It checks all 4,096 code–scale pairs in both output formats against a direct checkpoint decode. [Practice](practice.py) · [Worked solution](solution.py)

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format
pixi run --locked python "$format/06-repacked-weights/practice.py"
pixi run --locked python "$format/06-repacked-weights/solution.py"
```

**Revision question.** Where does K68 land in the prepared word for channel 64, and which scale does it use?

<details>
<summary>Answer</summary>

K68 is position 4 in the word starting at K64. It occupies the high nibble of `prepared.packed[1,1,0,0]` and shares `prepared.scales[1,1,0,0]` with K64–79.

</details>

[Previous · Reuse one scale](../../../format/05-scale-reuse/README.md) · [RDNA 3 format](../README.md) · [Next · Look up scaled weights](../07-dequant-lookup/README.md)
