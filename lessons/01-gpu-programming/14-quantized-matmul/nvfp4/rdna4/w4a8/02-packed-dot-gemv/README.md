# 02 · Use FP8 dot products for short activation batches

At M=1, a 16-row WMMA tile computes fifteen rows that the caller discards. [RDNA 3 lesson 07](../../../rdna3/w4a16/07-packed-dot-gemv/README.md) gives a few lanes one output column and reduces their K partials. Here the same mapping uses native FP8 dot4 on gfx1201. We keep the [WMMA lesson’s panels](../01-fused-matmul/README.md) so either kernel can consume the same layer.

## Trace one output

Follow the first case in [solution.py](solution.py). A has shape [1,32] and contains E4M3FN ones. The checkpoint has 16 channels, each with 16 packed bytes and two block scales. For channel 0 every byte is `0x22`, each FP4 code means 1, and the scale bytes are `0x38` and `0x3c`. The FP32 tensor divisor is 2.

```python
weights = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
schedule = Config(1, 16, 32, 1, lanes_per_column=2)
out = matmul_nvfp4_packed_dot(a, weights, config=schedule)
```

The [repack](../../format/07-repacked-weights/README.md) yields weight and scale panels of shapes [1,1,64,32] and [1,1,64,4]. For channel n and group g, the first three indices are `[n // 64, g // 4, n % 64]`. Within that row the weight starts at byte `8 * (g % 4)` and its scale at byte `g % 4`.

Launch one block of 32 threads. Lane `t` owns column `t // 2` and group `t % 2`. So lanes 0 and 1 compute C[0,0]. Each uses a 128-bit copy for 16 activation bytes, a 64-bit copy for eight packed weight bytes and an 8-bit copy for its scale.

![Read lanes 0 and 1 from left to right. The arrow joins two independently scaled partials.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/02-packed-dot-gemv/lanes.svg)

The two packed words each hold eight codes. The [register LUT](../../format/08-dequant-lookup/README.md) turns their low and high nibbles into four signed FP8 words in K order. Each activation word already holds four consecutive FP8 values. The first dot in lane 0 covers K0–3 and the last covers K12–15.

```python
first = _dot4(activation[base], w0, fx.Float32(0))
second = _dot4(activation[base + 1], w1, first)
third = _dot4(activation[base + 2], w2, second)
partial = _dot4(activation[base + 3], w3, third)
accum[index] = _accumulate(accum[index], partial, scale)
```

The [GFX12 dot4 instruction](https://releases.llvm.org/23.1.0/docs/AMDGPU/AMDGPUAsmGFX12.html) accumulates into FP32. Start fresh at each K16 boundary. Both partials are 16. Lane 0 contributes 16 × 1 and lane 1 contributes 16 × 1.5. A shuffle with XOR distance 1 exchanges the contributions. Lane 0 stores BF16((16 + 24) × 0.5) = **20**.

## Scale the mapping

- `lanes_per_column` sets how many lanes share the K reduction. Each wave handles `32 // lanes_per_column` columns at a time. Extra columns in `group_tile_n` reuse A.
- `waves_per_group_n` first covers columns, then splits K across any remaining waves. Multiple K waves exchange FP32 sums through LDS and synchronize once before the final writer applies the tensor scale.
- `group_tile_m` reuses decoded weights across activation rows. The search includes a 16-row tile. More rows increase the live activation and accumulator count.
- `stage_k` and `k_unroll` control how many loads the compiler can overlap. The two cache modifiers independently affect A and the packed weights with scales.

Without an explicit schedule, the launcher picks an exact measured dot preset or falls back to the inherited dot selector. It stays on dot for the experiment. See the [comparison with tuned WMMA](results/README.md) before selecting a kernel for inference.

## Practice

Complete TODO 1, `updated`, in [practice.py](practice.py). Add the current K16 contribution to `acc` using `partial` and `scale`. The scaffold supplies the four dots, reduction and output multiplier. Check C[0,0] = 20. The checker compares all outputs against decoding the original checkpoint and tests partial tiles, multi-wave reduction and output guards.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/02-packed-dot-gemv
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

What changes if lane 1’s scale becomes 0.5?

<details><summary>Answer</summary>

The four dots still sum to 16 in each lane. Lane 1 contributes 8, so lane 0 writes (16 + 8) × 0.5 = 12.

</details>

[Previous · FP8 WMMA](../01-fused-matmul/README.md) · [Next · Compute roofline](../03-compute-roofline/README.md) · [RDNA 4 W4A8](../README.md)
