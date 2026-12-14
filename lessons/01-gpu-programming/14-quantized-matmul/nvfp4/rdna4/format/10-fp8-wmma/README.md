# 10 · Scale each FP8 WMMA result at the K16 boundary

[Lesson 09](../09-scaled-dequant/README.md) multiplied every decoded weight by its scale. For a matrix product, all 16 terms of a K16 dot product share the same weight scale. We can multiply their sum once and keep the FP8 values in registers through WMMA.

```python
panels = repack_nvfp4_weights(packed)
c = matmul_nvfp4_fp8(a, panels, scales, multiplier)
```

The kernel computes `C = A @ W.T` directly from the panels. It accepts unscaled E4M3FN activations and returns FP32. This first WMMA exercise requires positive multiples of 16 for M, N and K. It also accepts 2D checkpoint weights and repacks them before launch.

## Reuse the two groups from lesson 09

Take M16, N16 and K32. The first row of `A[16,32]` is all ones. Channel 0 of the checkpoint contains only `0x22`, so both groups decode to ones. Scale bytes `0x38` and `0x3c` represent 1 and 1.5. The multiplier is 0.5.

For output row `m`, channel `n` and group `g`, let `Q` be the unscaled values produced by the register lookup.

```text
partial[g] = sum(A[m,k] × Q[n,k] for k in group g)
C[m,n]     = sum(partial[g] × block_scale[n,g] × multiplier for every g)
```

![Two equal dot products contribute 8 and 12 to the same FP32 output.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/10-fp8-wmma/scaling.svg)

For `C[0,0]`, the first 16 products contribute 8 and the second 16 contribute 12. Combining the unscaled partials first would lose which terms need which factor. The example gives exactly 20. For general inputs, rounding each weight to BF16 in lesson 09 can change the result. This lesson checks against weights reconstructed in FP32.

## Feed a wave from the same panels

One 32-thread block owns one 16 × 16 output tile. X selects 16 channels and Y selects 16 activation rows. Here the grid is (1,1,1). The contiguous inputs are FP8 activations `[16,32]`, prepared bytes `[1,1,64,32]`, scale bytes `[16,2]` and the FP32 multiplier `[1]`. The output is row-major FP32 `[16,16]`.

```python
atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
```

In [lesson 08](../08-dequant-lookup/README.md) one thread read both words. Here two lanes supply the K8 halves of each K16 operand. Each lane loads eight activation bytes and four prepared weight bytes. Two register permutes expand the weight word to eight signed FP8 values.

| Group | Lane | Activation row 0 | Channel 0 panel bytes | Scale |
| --- | ---: | --- | --- | --- |
| 0 | 0 | K0–7 | 0–3 | `scales[0,0]` |
| 0 | 16 | K8–15 | 4–7 | `scales[0,0]` |
| 1 | 0 | K16–23 | 8–11 | `scales[0,1]` |
| 1 | 16 | K24–31 | 12–15 | `scales[0,1]` |

```python
channel = tile_n * 16 + lane % 16
half = lane // 16
panel = fx.slice(packed, (channel // PANEL, group // 4, None, None))
word_index = (group % 4) * 2 + half
```

Four K16 groups fit in a K64 panel. Group 4 switches to the next panel and starts at word indices 0 and 1 again. The scale index continues to 4.

## Keep two accumulators

The wave computes 256 dot products per K16 step. Each lane owns eight FP32 output slots in one channel, so the same scale applies to all eight. Initialize `total` once before the loop. Inside the loop, clear `partial` before each WMMA.

```python
partial.fill(0)
fx.gemm(atom, partial, left, right, partial)
group_scale = _load_scale(scale_tiles, channel, group) * factor
for slot in fx.range_constexpr(8):
    contribution = partial[slot] * group_scale
    total[slot] = total[slot] + contribution
```

After the final group, the tiled C copy writes the running totals to the output. No dense weight matrix is allocated.

## Practice

In [practice.py](practice.py), fill TODO 1, `contribution`, using the current `partial[slot]` and `group_scale`. The scaffold handles the panel reads, register lookup, WMMA, running total and store. Expect `C[0,0] = 20`. The [solution](solution.py) checks every output against a CPU matrix product, including a single group and a (32,80,80) case crossing both panel axes with a supplied output buffer.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/10-fp8-wmma
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

What goes wrong if the second WMMA starts with the first scaled total of 8?

<details><summary>Answer</summary>

The second partial becomes 24. Multiplying by 0.75 scales the earlier 8 again. Adding that contribution to the retained total gives 26 instead of 20.

</details>

[AMD RDNA 4 WMMA layout](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/) · [Previous](../09-scaled-dequant/README.md) · [RDNA 4 format](../README.md) · [NVFP4](../../../README.md) · [Next · W4A8 matmul](../../w4a8/01-fused-matmul/README.md)
