# 18 · Reduce a BF16 dot product inside one wave

At M=1, a 16-row matrix instruction has only one useful output row. Give a wave one weight row and let its lanes share the K dimension. Each lane forms partial sums with packed BF16 dot products. Five shuffles finish a 32-lane sum.

Use the checkpoint layout from [stage 17](../17-native-transposed-b/README.md). This lesson runs on gfx1201.

## Work out C[0, 35] a second way

Call `matmul_bf16(a, w.T)` with contiguous BF16 `A[2,512]` and `W[64,512]`. The logical `B[512,64]` has strides `(1,512)`. The launcher passes the original weight rows to the device as `b`, with element strides `(512,1)`. Output `C[2,64]` uses strides `(64,1)`.

* Row 0 of A has eight leading ones, `2, 3` at K positions 24–25 and `−1, 4` at 280–281. All its other entries are zero. Row 1 holds `k % 3 − 1`.
* Row `j` of W alternates `j % 8 + 1` and `−1`. Row 35 therefore repeats the pair `4, −1`.
* Launch 64 blocks of 32 threads. The example sets `group_tile_m=2`, `group_tile_n=1`, `stage_k=256` and `lanes=32`. Block 35 owns both outputs in column 35. Follow lane 3.

## Load one vector per lane

```python
b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
b_global_lane_tiles = fx.flat_divide(b_global_view, (1, 8))
chunk = (step * UNROLL + u) * LANES + lane
b_global_lane_view = fx.slice(b_global_lane_tiles, (0, None, col, chunk))
fx.copy(load_b, b_global_lane_view, b_register_fragment)
```

Here `UNROLL=1`. Lane 3 reads chunks 3 and 35, starting at K offsets `3 × 8 = 24` and `35 × 8 = 280`. The W offsets are 17,944 and 18,200 BF16 elements. A uses the same K positions in each hidden row. The two accumulators share the loaded weight vector.

A 128-bit copy supplies eight BF16 values. Bitcasting to four 32-bit words preserves the bits of each pair. `_dot2` interprets each word as two BF16 operands and adds their products to one FP32 sum.

```python
pos = (i * COLS + j) * CHAINS + p % CHAINS
c_accum[pos] = _dot2(a_register_pairs[i * 4 + p], b_pairs[p], c_accum[pos])
```

For this preset `COLS=CHAINS=1`. Row 0 uses slot 0 and row 1 uses slot 1. For row 0, lane 3 adds `2 × 4 + 3 × (−1) = 5` and `(−1) × 4 + 4 × (−1) = −8`. Its partial sum is **−3**.

## Add the lanes

![Lane 0 has 12 and lane 3 has minus 3. Mask 2 brings the total to 9.](../../../../assets/01-gpu-programming/13-matmul/18-wave-dot/reduction.svg)

```python
for l in fx.range_constexpr(LANES.bit_length() - 1):
    partner = fx.Float32(fx.gpu.shuffle_xor(total, 1 << l, 32))
    total = total + partner
```

The first mask pairs lane 2 with lane 3. Lane 2 now has −3. At mask 2, lane 0 combines its 12 with lane 2’s −3 to get 9. The remaining groups contribute zero. All lanes execute the shuffles. Only the group leader converts to BF16 and stores. Row 0 goes to element 35 and row 1 to element 99.

The new `lanes` setting can divide a wave into independent groups of 8 or 16. With 16, two groups work on different columns. Four masks stop at 8, so a partial sum cannot cross the group boundary. More columns per group reuse each A load and need additional accumulators.

## Practice

Complete [practice.py](practice.py) in order. The scaffold supplies the typed buffer copies, packed dot helper, output ownership and checks. See [solution.py](solution.py) for the full kernel.

1. `chunk` maps a stage, unrolled step and lane to a group of eight K values.
2. `pos` selects the accumulator for the hidden row, column and independent sum.
3. `partner` reads the FP32 sum from the lane selected by the current XOR mask.

```bash
pixi run python lessons/01-gpu-programming/13-matmul/18-wave-dot/practice.py
pixi run python lessons/01-gpu-programming/13-matmul/18-wave-dot/solution.py
```

The unfinished starter names the first missing expression. Expect `C[0, 35] = 9, all 128 outputs and guard rows checked` after completion. A seeded single-row test also compares 96 outputs against FP32.

## Which shapes justify the change?

The declared benchmark covers seven M=1 projections with seeded BF16 weights. Each entry is the mean of two R9700 per-card medians in microseconds with repeated weights. The timed graphs read the original A and W through to the contiguous BF16 result.

| N | K | Stage 17 | vLLM | Stage 18 |
|---:|---:|---:|---:|---:|
| 75,968 | 2,560 | 623.00 | 622.67 | 613.72 |
| 28,672 | 8,192 | 764.29 | 750.54 | 741.30 |
| 8,192 | 28,672 | 756.98 | 749.37 | 740.85 |
| 14,336 | 12,288 | 566.99 | 563.52 | 556.99 |
| 12,288 | 14,336 | 566.54 | 563.60 | 556.95 |
| 29,568 | 8,192 | 790.87 | 773.71 | 764.32 |
| 12,288 | 18,432 | 726.73 | 722.90 | 714.46 |

At `N=28672, K=8192`, stage 18 saves 3.0% relative to stage 17 and 1.2% against vLLM. [rocprofv3 counters](../../../../experiments/rdna4-bf16-skinny/coursepmc.csv) show 40 VGPRs and zero LDS bytes for dot, versus 256 VGPRs and 50,176 LDS bytes for stage 17. Both fetched about 448 MiB. Dot issued more load instructions because each wave reads A. The reduction saves compute and shared storage while the weight traffic stays the same.

A single row alone cannot choose the kernel. At `N=K=2048` the same preset took 18.90 µs, behind stage 17 at 18.84 µs and vLLM at 18.54 µs. [All timings](../../../../experiments/rdna4-bf16-skinny/course_measurements.csv) include the losing cases and first use after eviction. [The selector experiment](../../../../experiments/rdna4-bf16-skinny/README.md) checks measured shapes individually.

## Review

What would happen if only lane 0 executed the five shuffles?

<details><summary>Answer</summary>

The other lanes would never exchange their partial sums. Lane 2 could not collect lane 3’s −3, and lane 0 could read from inactive lanes. Keep the entire reduction active and predicate the final store.

</details>

See [FlyDSL’s primitives](https://github.com/ROCm/FlyDSL/blob/0653ff888bad3787c759eabeeeefbfa1aa2df50b/python/flydsl/expr/primitive.py) and [MLIR’s GPU shuffle operation](https://mlir.llvm.org/docs/Dialects/GPU/#gpushuffle-gpushuffleop).

[Previous · Native transposed B](../17-native-transposed-b/README.md) · [BF16 matmul](../README.md) · [Next · Read an MXFP4 weight](../../14-quantized-matmul/mxfp4/format/README.md)
