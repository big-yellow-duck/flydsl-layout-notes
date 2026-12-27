# 02 · Repack FP8 rows into 4 × 64 panels

[Lesson 01](../01-half-bridge/README.md) checks what a weight means. Here we change where the byte lives. A fused kernel can reuse this preparation across activation batches. The design borrows the panel layout from [dense NVFP4](../../../../nvfp4/rdna3/format/06-repacked-weights/README.md). E4M3FN already uses a full byte, so four rows of 64 weights occupy 256 bytes.

## Give the two buffers matching coordinates

The fixture uses `B[12,192]` with byte strides `(192,1)`. The checkpoint bytes repeat from `00` through `FF`. Divide B into 4 × 64 tiles. Physical output `packed[3,3,4,64]` has byte strides `(768,256,64,1)`. Its first two axes select groups of rows and K positions.

For the copy, present both views as `(local row, local K, row group, K group)`. Each view now accepts exactly the same coordinates.

```python
src_tiles = fx.flat_divide(b_global, (4, 64))
layout = fx.make_layout((4, 64, n // 4, k // 64), _panel_layout(k))
dst_tiles = fx.make_view(fx.get_iter(packed_global), layout)
```

| View | Local row | Local K | Row group | K group |
| --- | ---: | ---: | ---: | ---: |
| Source byte strides | 192 | 1 | 768 | 64 |
| Destination byte strides | 64 | 1 | 768 | 256 |

## Follow one copy

Launch grid `(2,1,1)` with `(128,1,1)` threads per block. Each group of 16 threads takes a panel. Block 0 takes eight panels. Only the first group in block 1 has live data.

![Thread 21 moves 16 bytes from checkpoint offsets 272–287 to panel offsets 336–351](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/02-repack-panels/panel.svg)

Thread 21 is owner 5 in panel 1. The 4 × 4 thread layout gives owner 5 local row 1 and vector 1. Each vector has 16 bytes, so the first local K position is 16. Add the panel origin 64 to get K = 80.

```python
source = owner.partition_S(src)
target = owner.partition_D(dst)
codes = fx.make_fragment_like(source)
fx.copy(atom, source, codes)
fx.copy(atom, codes, target)
```

`B[1,80]` starts at `192 + 80 = 272`. Its byte is `0x10`. The same byte now lives at `packed[0,1,1,16]`, offset `256 + 64 + 16 = 336`. The [FlyDSL](https://github.com/ROCm/FlyDSL) 128-bit buffer atom moves the next 15 bytes with it.

## Measure preparation

The [paired benchmark](../../../../../../../experiments/fp8-w8a16-rdna3/format/reuse.py) starts both paths at the original E4M3FN weights. The PyTorch control copies the transposed view into a preallocated output. Both implementations materialize the same contiguous panels. Median µs on a Radeon 8060S follow.

| Projection | N × K | PyTorch | FlyDSL | Paired speedup |
| --- | --- | ---: | ---: | ---: |
| Output | 5,120 × 6,144 | 434 | 288 | 1.51× |
| QKV | 14,336 × 5,120 | 1,030 | 665 | 1.54× |
| QKVZ | 16,384 × 5,120 | 1,192 | 763 | 1.56× |

This measures preparation alone. A consumer must use the new strides. The [64-call experiment](../../../../../../../experiments/fp8-w8a16-rdna3/format/README.md) found different results across projections. Keep the original rows for [W8A16 dispatch](../../w8a16/03-dispatch/README.md).

## Practice

Use [practice.py](practice.py) and [solution.py](solution.py). The scaffold supplies block selection, the tiled copy and the output checker.

1. Set `row_stride` to the byte distance between consecutive rows within a panel.
2. Set `panel_stride` to the byte distance between consecutive K panels in one row group.

Expect `0x10` at byte 336. The checker compares all nine panels with a PyTorch transpose, reconstructs the original matrix and verifies both output guards.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/02-repack-panels/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/02-repack-panels/solution.py
```

**Revision.** What changes if K doubles to 384?

<details><summary>Answer</summary>

A row group contains six K panels. Its stride doubles to 1,536 bytes. The local row stride stays 64 and each panel still occupies 256 bytes.

</details>

[Previous · Decode through FP16](../01-half-bridge/README.md) · [Format](../README.md) · [Next · Register decode](../../w8a16/01-register-decode/README.md)
