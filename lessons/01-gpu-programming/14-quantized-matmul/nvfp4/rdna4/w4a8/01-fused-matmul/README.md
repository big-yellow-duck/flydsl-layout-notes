# 01 · Fuse repacked NVFP4 weights into FP8 WMMA

Combine [RDNA 3 lesson 06’s scheduling and repacking](../../../rdna3/w4a16/06-repacked-weights/README.md) with the [RDNA 4 K16 calculation](../../format/10-fp8-wmma/README.md). The kernel reads FP8 activations and packed weights, accumulates FP32 partials and writes BF16. It never materializes dense weights.

```python
weights = repack_nvfp4_weights(packed, scales, tensor_scale)
out = matmul_nvfp4_repacked(a, weights)
```

Prepare once per layer. For a checkpoint that stores a divisor, pass `scale_is_divisor=True`. If the FP8 activation values also have a tensor-wide dequantization multiplier, pass the product of the two multipliers. The example uses unit activation scale.

## Follow output (0, 0)

Use the first fixture in [solution.py](solution.py). M, N and K are 16, 16 and 32. Activation row 0 contains ones. Channel 0 has sixteen checkpoint bytes of `0x22`, so each signed FP4 code represents 1. The two E4M3FN scale bytes are `0x38` and `0x3c`. The tensor divisor is 2.

| Operand | Input | Prepared storage |
| --- | --- | --- |
| A | E4M3FN [16, 32] | Contiguous rows |
| W | uint8 [16, 16] | [1, 1, 64, 32] split-nibble bytes |
| Block scales | uint8 [16, 2] | [1, 1, 64, 4] E4M3FN bytes |
| Tensor scale | FP32 scalar | FP32 [1] containing 0.5 |
| Output | Optional BF16 [16, 16] | Contiguous rows |

The first two panel axes are N64 and K64. Both tensors use local channel as their third axis. For group `g` of channel `n`, select `[n // 64, g // 4, n % 64]`. The packed byte offset within that row is `8 * (g % 4)`. The scale offset is `g % 4`. Each K8 word pairs K0 with K4, K1 with K5 and so on, exactly as in [the repacking lesson](../../format/07-repacked-weights/README.md).

The fixture explicitly launches a single wave of 32 threads with a 16 × 32 output tile and a K64 stage. Half the columns and the final two K16 groups are inactive. The copy predicates mask the tail. Lanes 0 and 16 supply the first and second K8 halves for channel 0.

| K group | Lane 0 bytes | Lane 16 bytes | WMMA partial | Block scale | Contribution |
| --- | --- | --- | ---: | ---: | ---: |
| K0–15 | 0–3 | 4–7 | 16 | 1 | 16 |
| K16–31 | 8–11 | 12–15 | 16 | 1.5 | 24 |

## Match the RDNA 4 fragments

For one 16 × 16 × 16 instruction, each lane supplies eight FP8 values per operand in **two 32-bit registers**. RDNA 3’s BF16 kernel supplies sixteen 16-bit values per operand, duplicating the K16 fragment across the half-waves. The RDNA 4 direct path loads one 32-bit packed word per lane and K16 group. The register LUT produces two signed FP8 registers in K order. The cooperative LDS path still fetches both words for a group, or four words for two adjacent groups.

Each lane owns eight FP32 result slots per output atom. A larger tile repeats those slots across the wave’s M and N atoms. All M slots of one channel share its scale. The kernel clears the temporary fragment for every group and uses an FP32 fused multiply-add into the running accumulator.

```python
partial.fill(0)
fx.gemm(mma_atom, partial, a_r_tile, b_r_tile, partial)
# For each output slot in this channel, the FP32 operation is
# c_accum[slot] += partial[slot] * block_scale
```

After the last K reduction, the epilogue gives `BF16((16 + 24) × 0.5) = 20`. Only the final writer applies the tensor multiplier. The block scales stay inside the K loop.

## Choose a schedule

The port retains all 18 fields of `NvFp4GemmConfig`. Pass `config=` to override the measured gfx1201 presets. Other shapes use the inherited shape selector, including its bulk/tail row split. Shapes that would leave the WMMA path in the original selector use the base WMMA configuration here.

| Fields | Work controlled |
| --- | --- |
| `group_tile_m`, `group_tile_n`, `stage_k` | Rows, channels and K depth per stage |
| `waves_per_group_m`, `waves_per_group_n` | Cooperating waves that divide one output tile |
| `wave_groups_m`, `wave_groups_n`, `traversal_group_m` | Independent tiles per block and visit order across blocks |
| `left_in_registers`, `right_in_registers` | Direct registers or cooperative LDS staging for each operand |
| `b_lds_mode` | Baseline, padded or padded and swizzled B rows |
| `k_unroll`, `left_cache_modifier`, `right_cache_modifier` | Prefetch loop unrolling and buffer cache policies |
| `paired_weight_loads` | One 128-bit weight load and one 16-bit scale load for two aligned K16 groups on the LDS path |
| `palette_in_lds` | Cache 256 FP32 scale values in LDS or convert E4M3FN directly. The eight FP4 magnitudes always reside in registers. |
| `workgroup_split_k`, `split_k` | Reduce FP32 partials within a workgroup through LDS and across workgroups through per-thread arrival counters |

The prefetch pipeline primes the first stage, fetches the next while consuming the current one, then drains the final stage. The last arriving global split reduces the partials and stores the output in the same kernel. A separate allocation per call keeps concurrent scratch buffers independent. The launcher caches compiled kernels with dynamic M.

[Large M · Fused WMMA versus BF16 torch.mm](results/large/README.md) compares prepared panels and raw checkpoints through M=8196.

## Practice

Complete TODO 1, `scaled`, in [practice.py](practice.py). Use the reduced `value` and tensor `factor` in FP32. The scaffold handles BF16 conversion and the final copy. Check for 20 at (0, 0). The checker compares all outputs against independent checkpoint decoding and tests tail masks, output sentinels, both reduction scopes, row splitting, all four operand placements and the LDS palette.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

Why can the tensor multiplier move past both split-K reductions while the block scale stays inside the loop?

<details><summary>Answer</summary>

Every term shares the tensor multiplier. The block scale can change every 16 terms. Adding unscaled groups first would discard which partial needs which scale.

</details>

[Performance and roofline](results/README.md) · [AMD RDNA 4 WMMA layout](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/) · [Previous](../../format/10-fp8-wmma/README.md) · [RDNA 4 W4A8](../README.md)

[Next · Packed FP8 dot GEMV](../02-packed-dot-gemv/README.md)
