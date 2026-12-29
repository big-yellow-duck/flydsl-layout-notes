# 17 · Read transposed B straight from the checkpoint

A vocabulary projection multiplies a few hidden states by thousands of weight rows. The checkpoint already keeps each row contiguous along K. Use that layout to load eight BF16 values at once, then let two waves share the hidden states.

Start with [B register staging](../16-right-register-staging/README.md) and [buffer bounds](../14-targeted-guards/README.md). This lesson runs on gfx1201.

## Follow output C[0, 35]

Take row-major `A[2,512]` and row-major `W[64,512]`. The Python call `matmul_bf16(a, w.T)` sees a column-major `B[512,64]` with element strides `(1,512)`. The launcher passes `b.T` to the kernel as `W`, with strides `(512,1)`. Both transposes are views of the same storage. The device argument named `b` therefore has axes `(N,K)`.

* Row 0 of A starts with eight ones. Positions 24, 25, 280 and 281 hold `2, 3, −1, 4`. The other entries are zero. Row 1 holds `k % 3 − 1`.
* Row `j` of W alternates `j % 8 + 1` at even positions with `−1` at odd ones. Row 35 alternates `4, −1`.
* C is a row-major `[2,64]` BF16 result. Four pairs contribute `4 × (4 − 1) = 12`. The remaining two pairs add `2 × 4 − 3 = 5` and `−1 × 4 − 4 = −8`. Expect **9** at element offset 35.

## Choose a weight row

The worked preset uses `BM=16`, `BN=32`, `BK=256` and `pad=8`. Each of the two blocks starts 64 threads. The global view retains the physical axes and the finite buffer size.

```python
b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
b_global_block_tiles = fx.flat_divide(b_global_view, (BN, BK))
b_global_block_view = fx.slice(b_global_block_tiles, (None, None, block, step))
```

Block 1 covers rows 32–63. Within that block, row 3 supplies logit 35. The staging plan assigns `BK // 8 = 32` vectors per row. Thread 35 starts on odd rows at vector 3. As it walks rows 1, 3, 5 and onward, it copies eight values beginning at local K offset 24.

![Thread 35 reads weight row 35 in two K stages and reuses a padded LDS row](../../../../assets/01-gpu-programming/13-matmul/17-native-transposed-b/row.svg)

| Step | Global K range | First W element offset | First LDS element offset |
|---|---|---:|---:|
| 0 | 24–31 | 35 × 512 + 24 = 17,944 | 3 × 264 + 24 = 816 |
| 1 | 280–287 | 35 × 512 + 280 = 18,200 | 816 |

The 128-bit buffer copy fills `b_staging_fragment`. A 128-bit universal copy publishes those values in LDS. Only the LDS row pitch includes `pad`. The kernel prefetches the next stage into registers while computing the current one. The barrier before publication keeps the next write from replacing values another wave still needs.

## Consume the tile

Each wave computes 16 output columns. Wave 0 of block 1 computes columns 32–47, including column 35. The WMMA copy plan assigns the consuming lanes independently of the staging thread.

```python
b_lds_block_tiles = fx.flat_divide(b_lds_block_view, (BN, 16))
b_lds_mma_view = fx.slice(b_lds_block_tiles, (None, None, 0, step))
fx.copy(read, b_lds2reg_thread_copy.partition_S(b_lds_mma_view), b_mma_destination)
fx.gemm(atom, c_accum, a_register_mma_fragment, b_register_mma_fragment, c_accum)
```

Here `step` counts K16 fragments **inside** a stage. It runs from 0 to 15 each time. The contributions at 24 and 280 both use fragment 1. Accumulation stays in FP32 until the final BF16 store. The finite A and C buffers handle the 14 inactive rows. Every N and K tile must be complete.

## Practice

In [practice.py](practice.py), fill the three expressions in order. The scaffold supplies the copy plans, barriers, WMMA operation and output checker. Compare with [solution.py](solution.py) after working through the two offsets.

1. `b_global_block_tiles` divides the physical weight into `(BN,BK)` tiles.
2. `b_global_block_view` fixes the output block and the global K stage.
3. `b_lds_mma_view` fixes the local tile and the K16 fragment.

```bash
pixi run python lessons/01-gpu-programming/13-matmul/17-native-transposed-b/practice.py
pixi run python lessons/01-gpu-programming/13-matmul/17-native-transposed-b/solution.py
```

The starter stops at the first missing expression. The completed checkpoint prints `C[0, 35] = 9, all 128 outputs and guard rows checked`. It also compares a seeded `[1,2048]` input and 96 weight rows against an FP32 reference.

## When does the layout pay off?

These are the declared Qwen3-30B-A3B BF16 head cases at K=2048. TP2 uses the first half of the vocabulary. Each number is the mean of two R9700 per-card medians in microseconds for repeated graph replay.

| M | Full head, stage 16 | vLLM | Stage 17 | TP2, stage 16 | vLLM | Stage 17 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1009.06 | 1006.57 | 987.85 | 506.93 | 504.47 | 492.72 |
| 5 | 1013.18 | 1046.36 | 987.70 | 509.83 | 547.09 | 493.09 |
| 8 | 1023.41 | 1012.53 | 987.84 | 515.44 | 505.58 | 492.75 |
| 16 | 1039.19 | 1031.17 | 988.00 | 524.51 | 515.45 | 492.84 |
| 32 | 1109.50 | 1052.32 | 993.08 | 546.55 | 525.28 | 498.46 |

All paths start with the original hidden states and checkpoint weights. The [tuned stage 16](../../../../experiments/rdna4-bf16-skinny/course_baseline.csv) computes `(W @ A.T).T`. Its timed graph includes the contiguous input and result conversions. Stage 17 writes the result directly in the requested order. At M=32 on the full head this saves about 10.5% against stage 16. At M=1, vLLM still edges out stage 17 on both vocabulary sizes.

[The measurements](../../../../experiments/rdna4-bf16-skinny/course_measurements.csv) include 40 interleaved rounds on each GPU for repeated weights and first use after eviction. [The experiment](../../../../experiments/rdna4-bf16-skinny/README.md) describes the software, checks and timings.

## Review

If `pad` changes from 8 to 0, which of thread 35’s offsets change?

<details><summary>Answer</summary>

Both global offsets stay the same. The local LDS position moves to `3 × 256 + 24 = 792` in each stage. The caller still holds exactly 64 rows of 512 values.

</details>

Read [AMD’s RDNA 4 matrix core guide](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/) and [FlyDSL’s primitives](https://github.com/ROCm/FlyDSL/blob/0653ff888bad3787c759eabeeeefbfa1aa2df50b/python/flydsl/expr/primitive.py).

[Previous · B register staging](../16-right-register-staging/README.md) · [BF16 matmul](../README.md) · [Next · Wave dot products](../18-wave-dot/README.md)
