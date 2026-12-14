# 07 · Repack NVFP4 weights into 4D panels

[Lesson 06](../06-fp8-register-lut/README.md) reads checkpoint rows directly. Here we prepare the weights once so each GPU block can read one contiguous **64-channel × K64 panel**. Inside that panel, each thread gets four bytes whose low and high nibbles decode into two consecutive runs of four FP8 values.

```python
panels = repack_nvfp4_weights(packed)
values, scales, multiplier = decode_fp8(panels, scales, multiplier)
```

Reuse `panels` across calls. Passing the original 2D `packed` tensor to `decode_fp8` also works and repeats the preparation each time.

We use the [RDNA 3 lesson’s default panel](../../../rdna3/format/06-repacked-weights/README.md). For a full panel the block needs `64 × 32 = 2,048` distinct bytes. Packing them back to back gives the smallest possible address span for that block. Padding costs extra space at the edges. This layout minimizes the span, but choosing the fastest panel size on RDNA 4 would require timing the target workload.

## 1. Split the nibbles within each K8 word

Start with 65 channels and 80 weights per channel. The checkpoint has 40 bytes per row, two E2M1 codes per byte. Read the low nibble first. Follow the first four bytes of row 0 in hex.

| Layout | Byte 0 | Byte 1 | Byte 2 | Byte 3 |
| --- | --- | --- | --- | --- |
| Checkpoint | `91` (K0, K1) | `b2` (K2, K3) | `d4` (K4, K5) | `f6` (K6, K7) |
| Split | `41` (K0, K4) | `d9` (K1, K5) | `62` (K2, K6) | `fb` (K3, K7) |

```python
words = packed.view(65, 10, 4)
codes = torch.stack((words & 15, words >> 4), dim=-1).flatten(-2)
split = codes[..., :4] | (codes[..., 4:] << 4)
```

The first word expands to `1 9 2 b 4 d 6 f`. Pair code `1` with code `4` to get `1 | (4 << 4) = 0x41`. The low-nibble lookup now gives K0–3 and the high-nibble lookup gives K4–7. Both preserve the signs.

![Lane 0 converts the split word into eight FP8 bytes in K order.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/07-repacked-weights/fp8.svg)

## 2. Put all rows of a panel together

A K64 span occupies 32 bytes. Pad the 65 rows to 128 and each 40-byte row to 64 bytes. Split both dimensions, then move the K panel ahead of the local row.

```python
rows = torch.nn.functional.pad(split.reshape_as(packed), (0, 24, 0, 63))
channel_first = rows.view(2, 64, 2, 32)
panels = channel_first.transpose(1, 2)
panels = panels.contiguous()
```

| Step | Axes | Shape | Byte strides |
| --- | --- | --- | --- |
| View | N panel, local row, K panel, byte | (2, 64, 2, 32) | (4096, 64, 32, 1) |
| Transpose | N panel, K panel, local row, byte | (2, 2, 64, 32) | (4096, 32, 64, 1) |
| Contiguous copy | N panel, K panel, local row, byte | (2, 2, 64, 32) | (4096, 2048, 32, 1) |

For any checkpoint coordinate `(row, k)`, locate the prepared byte as follows.

```python
word_start = (k % 64 // 8) * 4
byte = word_start + k % 4
value = panels[row // 64, k // 64, row % 64, byte]
code = (value >> (4 if k % 8 >= 4 else 0)) & 15
```

The transpose changes how we index the storage. The copy physically moves the bytes. Row 1’s first word now follows row 0’s first 32 bytes. Row 0’s K64 word moves to the start of the next panel.

![Read the offset below each 32-byte segment. Gold marks row 0 starting at K64.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/07-repacked-weights/panels.svg)

Follow row 64, K64–79 into the last panel. The fixture sets `packed[64,32:40]` to eight copies of `32` hex. Each word becomes `22 33 22 33`. Both words land in `panels[1,1,0,0:8]`, starting at byte `4096 + 2048 = 6144`.

## 3. Read the 4D tensor in FlyDSL

The kernel receives the contiguous 4D byte tensor and a dense row-major FP8 output of shape `(65,80)`. The grid is `(2,2,1)`. X selects the K panel and Y selects the N panel. Index the tensor in **N, K** order.

```python
tile_n, tile_k = fx.block_idx.y, fx.block_idx.x
panel = fx.slice(packed, (tile_n, tile_k, None, None))
inputs = fx.flat_divide(panel, (1, 4))
outputs = fx.flat_divide(dst, (1, 8))
```

Each block has 512 threads. Eight threads cover one row, so a wave of 32 threads reads four consecutive panel rows in 128 bytes when all lanes are active.

```python
local_row = fx.thread_idx.x // 8
word_index = fx.thread_idx.x % 8
row = tile_n * 64 + local_row
global_word = tile_k * 8 + word_index
if (row < n) & (global_word < k // 8):
    source_view = fx.slice(inputs, (0, None, local_row, word_index))
    target = fx.slice(outputs, (0, None, row, global_word))
```

In block (1,1), threads 0 and 1 load four bytes each with a 32-bit copy. Two register permutes per thread produce eight signed FP8 bytes for a 64-bit store. Thread 0 writes `values[64,64:72]` and thread 1 writes `values[64,72:80]`. Thread 2 starts at K80 and thread 8 starts at row 65. Both skip the copies.

## 4. Recover the scaled weights

The GPU writes unscaled FP8 values. Keep the original scale bytes `[65,5]` and FP32 multiplier `[0.5]`. The scale matrix gives the decoder the logical row count and the number of K16 groups before padding. Always pass the matching scales with prepared panels.

Both words in the last panel share `scales[64,4] = 0x3c` (1.5). Codes 2 and 3 decode to 1 and 1.5. Applying the scale and multiplier gives `W[64,64] = 1 × 1.5 × 0.5 = 0.75` and `W[64,65] = 1.125`.

## Practice

Complete [practice.py](practice.py) and compare with [solution.py](solution.py).

1. Fill in `split` to pair each code with the code four positions later. Check the first word against `41 d9 62 fb`.
2. Fill in `panels` to swap the local row and K panel axes. The scaffold pads the rows, materializes the contiguous copy and runs the decoder.

The checker compares every prepared byte, including padding, with a direct coordinate mapping. It also checks the FP8 bits including signed zero, the original scale tensors, an output buffer and the reconstructed FP32 weights.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/07-repacked-weights
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

Where does row 64, K76 land, and which thread writes it?

<details><summary>Answer</summary>

K76 is position 4 in the word starting at K72. It occupies the high nibble of `panels[1,1,0,4]`. Thread 1 in block (1,1) writes it using the second lookup.

</details>

[NVIDIA NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) · [Previous](../06-fp8-register-lut/README.md) · [RDNA 4 format](../README.md) · [Next](../08-dequant-lookup/README.md)
