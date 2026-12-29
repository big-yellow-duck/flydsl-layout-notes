# 08 · Decode NVFP4 with two lookups per expert

How can a single 16-byte load supply all 16 weights in a block? The scale byte selects a row in memory. Each FP4 magnitude then selects a value from that row in registers. The sign comes from the fourth bit of the nibble.

[Lesson 07](../07-dequant-lookup/README.md) used a table for one projection and repacked the weights into panels. Here we keep the checkpoint bytes in their original order and give each expert its own table. Follow expert 1 through the first packed byte, `0xD5`.

## Prepare the palette once

One projection has two experts with FP32 tensor multipliers `[0.5, 0.25]`. For every expert, PyTorch enumerates all 256 E4M3FN byte patterns and all eight unsigned E2M1 magnitudes. It rounds once, after combining both scales with the magnitude.

```python
keys = torch.arange(256, device=factors.device, dtype=torch.uint8)
scales = factors[:, None] * keys.view(torch.float8_e4m3fn).float()
levels = factors.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
values = (scales[..., None] * levels).bfloat16()
```

The 256 rows cover every possible **byte pattern**, including signed zeros and both NaN codes. Preparation needs only the tensor multipliers. The actual block scale bytes stay in the checkpoint and become indices at inference.

Each logical row contains eight BF16 values. Store their eight low bytes first and then their eight high bytes. Four INT32 words hold those 16 bytes. A projection needs `256 × 16 = 4096` bytes per expert. Two projections for 256 experts occupy 2 MiB in total.

## Follow block (1, 0), thread 0

The example decodes one row per expert with `K = 32`. Strides count elements of the given type.

| Incoming view | Shape | Strides | Type |
| --- | --- | --- | --- |
| packed | (2, 16) | (16, 1) | UINT8 |
| scales | (2, 2) | (2, 1) | UINT8 |
| palette | (2, 256, 4) | (1024, 4, 1) | INT32 |
| out | (2, 32) | (32, 1) | BF16 |

The grid is `(2, 1, 1)` with 32 threads per block. Block x selects the expert. Each thread owns group `32 * blockIdx.y + threadIdx.x`. Only threads 0 and 1 have work in this example. The kernel divides each packed row into eight-byte spans, the scales into single bytes and the output into eight-value spans.

### Lookup 1 · Read one row from memory

Thread 0 reads packed bytes 16–23 and scale byte 2. The scale byte is `0x30`. Its numeric E4M3FN value is 0.5, but its unsigned index is **48**.

```python
key = _scale_key(fx.Int32(scale[0]))
row = fx.slice(palette, (expert, key, None))
fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), row, entry)
```

The row starts at INT32 offset `1 × 1024 + 48 × 4 = 1216`, or byte offset 4864. Its values already include the multiplier `0.25 × 0.5 = 0.125`.

![Expert 1 uses scale key 48 to load eight BF16 values. Both nibbles of 0xD5 select the gold entry at index 5.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/08-expert-palettes/two-lookups.svg)

### Lookup 2 · Select bytes in registers

The first 32-bit word holds eight FP4 codes. A permutation brings four adjacent nibbles into the low bits of four bytes. Mask each byte with `0x07` to form four selectors. The two calls to `_permute` below use AMD's `v_perm_b32` to select corresponding low and high bytes from registers.

```python
indices = _selectors(codes)
low = _permute(palette[1], palette[0], indices)
signs = (codes << 4) & 0x80808080
high = _permute(palette[3], palette[2], indices) ^ signs
```

The low nibble `0x5` selects magnitude 5, which stands for 3. The scaled value is `3 × 0.125 = 0.375`, BF16 bits `0x3EC0`. The high nibble `0xD` also selects 5. XOR toggles the high byte from `0x3E` to `0xBE`, yielding **−0.375**. No second global load is needed to select a magnitude.

The kernel interleaves the low and high bytes again. It reuses the same palette row for both packed words and issues two 128-bit stores to BF16 offsets 32–39 and 40–47. The first pair is `out[1, 0:2] = [0.375, -0.375]`.

## Practice

The [starter](practice.py) supplies preparation, both packed words, sign handling, stores and checks. Fill these expressions in order and compare with the [solution](solution.py).

1. **TODO 1** — `key` in `_scale_key`. Keep the low eight bits of the integer so a sign-extended byte such as −1 selects row 255.
2. **TODO 2** — `indices` in `_selectors`. Keep three bits in each byte independently. The four bytes in `0x0F080D05` should produce `0x07000505`.

```bash
pixi run --frozen python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/08-expert-palettes/practice.py
pixi run --frozen python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/08-expert-palettes/solution.py
```

The starter reports `Practice not finished` until both TODOs are complete. Expect `Exercise passed: expert 1, k=0..1 = [0.375, -0.375]`. The checker compares both complete output rows with direct PyTorch arithmetic, then runs all 256 scale bytes for both experts.

## Revision question

If expert 0 reads the same `0xD5` and `0x30`, which lookup changes?

<details><summary>Answer</summary>

Row 48 now comes from expert 0’s table. Its tensor multiplier is 0.5, twice expert 1’s. Both selectors still pick entry 5, giving +0.75 and −0.75.

</details>

See the [NVIDIA NVFP4 format](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) and the [column-strips MoE kernel](../../../../../17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/08-column-strips/README.md), which feeds these values directly into dot products.

[Previous · Look up scaled weights](../07-dequant-lookup/README.md) · [RDNA 3 format](../README.md) · [Next · Decode and run BF16 matmul](../../w4a16/02-dequant-matmul/README.md)
