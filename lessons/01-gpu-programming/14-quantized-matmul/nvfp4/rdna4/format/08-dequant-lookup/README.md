# 08 · Write one K16 group per lane

Reuse the 4D weights from [lesson 07](../07-repacked-weights/README.md). Each K16 scale covers two adjacent K8 words. Giving both words to one lane lets it load eight bytes together, look up both words and write all 16 FP8 values in one store.

```python
panels = repack_nvfp4_weights(packed)  # Skip this line if already prepared.
values, scales, multiplier = decode_fp8(panels, scales, multiplier)
```

## Keep the panel and widen the lane

Continue with `(N,K) = (65,80)`. The checkpoint rows have shape `(65,40)`. The repacker splits the nibbles, pads the edges and groups the bytes into contiguous panels of shape `(2,2,64,32)` in (N panel, K panel, local row, byte) order. The grid stays `(2,2,1)`. Each block reads one panel and writes its valid part of the dense `(65,80)` output.

| Per 64 × 64 panel | Lesson 07 | Lesson 08 |
| --- | ---: | ---: |
| Weights per lane | 8 | 16 |
| Threads per row | 8 | 4 |
| Threads per block | 512 | 256 |
| Load per active lane | 32 bits | 64 bits |
| Store per active lane | 64 bits | 128 bits |

```python
tile_n, tile_k = fx.block_idx.y, fx.block_idx.x
panel = fx.slice(packed, (tile_n, tile_k, None, None))
inputs = fx.flat_divide(panel, (1, 8))
outputs = fx.flat_divide(dst, (1, 16))
```

The kernel argument `packed` holds the prepared panels. Divide the thread index by four to get the local row. The remainder selects the K16 group. In block (0,0), threads 0–3 cover row 0 and thread 4 starts row 1.

## Look up both words

Follow thread 0. The checkpoint starts with `91 b2 d4 f6 80 a3 c5 e7` in hex. The 64-bit copy reads `panels[0,0,0,0:8]`. Its first four bytes contain K0–7 and the next four contain K8–15.

![Each blue word yields two registers. Teal holds the low-nibble lookup and gold holds the high-nibble lookup.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/08-dequant-lookup/fp8.svg)

The split nibbles put each lookup result in K order. Place the two registers from word 0 at positions 0 and 1, then the two from word 1 at positions 2 and 3.

```python
words = source.load().bitcast(fx.Uint32)
decoded = fx.make_rmem_tensor(4, fx.Uint32)
for index in fx.range_constexpr(2):
    first, second = _lookup(fx.Uint32(words[index]))
    pair_offset = 2 * index
    decoded[pair_offset] = first
    decoded[pair_offset + 1] = second
output.store(decoded.load().bitcast(fx.Uint8))
fx.copy(store, output, target)
```

The bitcast exposes all 16 bytes in order for the 128-bit store. Register 2 begins with `00 80`, preserving positive and negative zero at K8 and K9.

## Check the last panel

In block (1,1), only row 64 and K64–79 are valid. Thread 0 now handles the entire span that took two threads in lesson 07. It reads `panels[1,1,0,0:8]` and writes `values[64,64:80]`. Thread 1 starts at K80 and thread 4 starts at row 65, so both skip the copies.

The decoder returns the original scale bytes of shape `(65,5)` and the FP32 multiplier `[0.5]`. The checker applies `scales[64,4] = 0x3c` (1.5) to all 16 values. The first two weights are still `1 × 1.5 × 0.5 = 0.75` and `1.5 × 1.5 × 0.5 = 1.125`.

## Practice

Fill in TODO 1, `pair_offset`, in [practice.py](practice.py). Compute the starting register for word `index`. Compare with [solution.py](solution.py). The scaffold supplies the repacker, panel selection, lookup and copies. The checker verifies the panel bytes and padding, every FP8 bit including signed zero, the original scales and the reconstructed weights.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/08-dequant-lookup/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/08-dequant-lookup/solution.py
```

Which lane writes K16 in row 0?

<details><summary>Answer</summary>

Lane 1. Each lane writes 16 consecutive weights.

</details>

[NVIDIA NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) · [Previous](../07-repacked-weights/README.md) · [RDNA 4 format](../README.md) · [Next](../09-scaled-dequant/README.md)
