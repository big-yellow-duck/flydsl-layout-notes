# 07 · Look up scaled NVFP4 weights

[Lesson 06](../06-repacked-weights/README.md) applies the tensor scale at each decode. When a layer’s scale stays fixed, we can prepare all 256 block scales and eight E2M1 magnitudes in advance. The panel contents, one-dimensional grid, tiled copies and K16 ownership stay the same.

```python
prepared = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
bf16 = dequantize_lookup(prepared)
fp16 = dequantize_lookup(prepared, dtype=torch.float16)
```

## Reuse the panel configuration

As in [lesson 06](../06-repacked-weights/README.md#choose-the-panel-shape), pass `config` only when repacking. The decoder reads `prepared.config` and passes the tile dimensions to the kernel as `fx.Constexpr` arguments. Each block launches `tile_n * (tile_k // GROUP_K)` threads. The default 64 × 64 panels match vLLM.

```python
config = Config(tile_n=64, tile_k=32)
prepared = repack_nvfp4_weights(
    packed, scales, divisor, scale_is_divisor=True, config=config
)
weights = dequantize_lookup(prepared)
```

This panel uses 128 threads and two K16 groups per channel. Changing the panel dimensions changes the weight and scale strides. The lookup table still has one row per possible scale byte.

## Prepare the two tables

Preparation multiplies the E4M3FN block scale by the FP32 tensor multiplier, then multiplies by each E2M1 magnitude before rounding. For a divisor, use its reciprocal as the multiplier. Table 0 holds BF16 and table 1 holds FP16. Each 4 KiB table has 256 rows. Each row stores eight low bytes followed by eight high bytes.

```python
scaled_blocks = block_scales * multiplier
values = scaled_blocks.reshape(PALETTE_ROWS, 1) * levels
```

`prepared.tables` has shape `(2, 256, 4)` in int32 words. Each decode receives one table on the GPU. Each lane selects its row at runtime from the block-scale byte. If the layer multiplier changes, prepare the tables again.

## Follow one K16 group

Start with the 2D view `W[N,K]`. As in [lesson 06](../06-repacked-weights/README.md#assign-the-output-panel-and-k16-groups), the first divide gives each block a rectangle. For `W[65,80]` and 64 × 64 tiles, block 3 maps to panel `(1, 1)`, starting at row 64 and K64.

```python
output_tiles = fx.flat_divide(output_view, (TILE_N, TILE_K))
block = (None, None, block_row, block_col)
output_block_view = fx.slice(output_tiles, block)
```

One scale covers `GROUP_K = 16` consecutive weights along K. Divide the block again into `1 × 16` spans. With four groups per row, lane `t` selects `local_row = t // 4` and `local_group = t % 4`.

```python
output_lane_tiles = fx.flat_divide(output_block_view, (1, GROUP_K))
if lane_valid:
    output_lane_view = fx.slice(output_lane_tiles, (0, None, local_row, local_group))
```

Only lane 0 is in bounds for block 3. It reads eight packed bytes and one scale byte, then writes `W[64,64:72]` and `W[64,72:80]`.

The eight checkpoint bytes are all `0x32`. The prepared bytes alternate between `0x22` and `0x33`. Scale byte `0x3c` selects row 60, which already includes the divisor of 2.

![The prepared weight and scale tile supplies palette row 0x3c and produces BF16 values 0.75 and 1.125.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/format/07-dequant-lookup/tiled-dequant.svg)

```python
index = fx.Int32(scale[0]) & 255
palette_source = fx.slice(palette_view, (index, None))
```

The lane loads all four int32 words once and reuses them for both K8 words. Byte permutations select magnitudes, and an XOR applies each sign to the high byte. The low nibbles of `0x22` and `0x33` give codes 2 and 3 at K64 and K65. Their values are `1 × 1.5 ÷ 2 = 0.75` and `1.5 × 1.5 ÷ 2 = 1.125`. The lane writes two 128-bit stores.

Reuse the prepared object while weights and scales stay fixed. The [fused WMMA lesson](../../rdna3/w4a16/06-repacked-weights/README.md) and [packed-dot lesson](../../rdna3/w4a16/07-packed-dot-gemv/README.md) prepare the same bytes, scale panels and tables. For an unaligned caller-supplied output view, the lesson wrapper copies from an aligned temporary after decoding.

## Practice

1. Compute `scaled_blocks` by combining each FP32 block scale with the tensor multiplier.
2. Convert the loaded scale byte to an unsigned row `index` between 0 and 255.
3. Use `fx.slice` to select all four words of that row as `palette_source`.

The checker verifies split bytes, scale tiles, padding and offset output buffers. It checks all 4,096 code–scale pairs in both output formats against a direct checkpoint decode. [Practice](practice.py) · [Worked solution](solution.py)

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format
pixi run --locked python "$format/07-dequant-lookup/practice.py"
pixi run --locked python "$format/07-dequant-lookup/solution.py"
```

**Revision question.** Why can K64 and K79 use the same table row even when their E2M1 codes differ?

<details>
<summary>Answer</summary>

Both positions share one K16 scale byte. The row contains all eight magnitudes at that scale. Each code selects its own magnitude and supplies its own sign.

</details>

<details>
<summary>Historical timings for the earlier checkpoint-order decoder</summary>

These measurements predate the split-nibble layout and one-group-per-lane mapping.

On Radeon 8060S (`gfx1151`), both decoders wrote the same dense BF16 weights into a preallocated output. The sweep tried eight and 16 weights per lane with 32, 64, 128 and 256 threads. The fastest prepared configurations below were remeasured in two shuffled rounds of nine batches and five graph replays per batch. GPU events timed each replay. The final column starts with the original checkpoint layout and runs preparation on every replay. [Lesson 05 decoder and tuning](../05-scale-reuse/timings.md)

| Workload `(N,K)` | Lesson 05 (ms) | Lesson 06 prepared (ms) | Weights/lane × threads | Prepare + decode (ms) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic `(256,3072)` | 0.0092 | 0.0079 | 16 × 256 | 0.0657 |
| Qwen3.8-27B down `(5120,17408)` | 1.005 | 1.134 | 16 × 256 | 1.772 |
| Qwen3.8-27B gate `(17408,5120)` | 1.002 | 1.085 | 8 × 256 | 1.709 |

The prepared path cut about 14% from the medium case. It took about 13% longer on down and 8% longer on gate. Standalone decode still has to write every BF16 value to global memory, and each group also issues the palette lookup. These measurements cover the combined layout and lookup change. [Qwen checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615/model.safetensors)

</details>

[Previous · Repack weights](../06-repacked-weights/README.md) · [Format](../README.md) · [Next · Decode and run BF16 matmul](../../rdna3/w4a16/02-dequant-matmul/README.md)
