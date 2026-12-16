# 07 · Repack weights and scales in one GPU pass

The [previous lesson](../06-tune-stages/README.md) tuned the GEMM. For one-off calls, preparing the layer still took longer than a short projection. Replace the series of tensor permutations with one FlyDSL kernel. The inference API and both panel layouts stay unchanged.

## Follow the first word

Trace a checkpoint with N=16 and K=32. The source views are uint8 [16,16] and [16,2]. The outputs are [1,1,64,32] and [1,1,64,4]. A single block of 256 threads writes the complete panel including zeros outside the source. Thread t owns row `t // 4` and K16 group `t % 4`. Thread 0 loads bytes 0–7 and scale 0. Consider the first four bytes with codes 0 through 7.

![Nibble permutation for the first eight K positions](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/07-single-pass-repack/trace.svg)

The two byte permutes select low and high candidates. After masking, the low word is `0x03020100` and the high word is `0x70605040`. Merge them to get **0x73625140**. The two words of a K16 group go to one eight-byte store. Its unchanged scale goes to the matching group in the scale panel.

```python
weights = repack_nvfp4_weights(packed, scales, tensor_scale)
out = matmul_nvfp4_repacked(a, weights)
```

The kernel takes eight-byte aligned GPU inputs. CPU and unaligned inputs retain the tensor implementation. A divisor still needs a scalar reciprocal. Keep prepared weights for repeated calls.

The [panel audit](audit.csv) checks both padded and full projection shapes against the reference and records register counts, spills and scratch usage.

## Measure from the raw checkpoint

On R9700 at M=128, hold the column-scaled WMMA schedule fixed and compare the two preparation methods. For [down projection](../../../../../../../experiments/nvfp4-rdna4/results/columns.csv), raw checkpoint to output fell from 1958.458 to 331.643 µs. For the [retuned gate projection](../../../../../../../experiments/nvfp4-rdna4/results/columns_128.csv), the same comparison went from 1947.861 to 317.204 µs. Prepared gate times were 168.842 and 167.761 µs. The improvement comes from preparing the layer. [Benchmark details](../../../../../../../experiments/nvfp4-rdna4/README.md#retuning-m128)

The [BF16 comparison](../../../../../../../experiments/nvfp4-rdna4/README.md#bf16-comparison-after-single-pass-packing) changed after this optimization. Starting from raw checkpoint bytes, fused WMMA beat direct BF16 decode plus torch.mm at all seven tested M values from 1024 to 8196 on both projections. At M=8196 gate took 10.113 ms versus 11.683 ms.

The [automatic-width sweep](../../../../../../../experiments/nvfp4-rdna4/auto-width/course/README.md) times the complete single-pass pipeline against the earlier lesson 07 presets. The panels and preparation kernel are identical on both sides. At M=64, moving to a 64 × 64 K64 tile with four waves reduced down time from 448.965 to 256.043 µs and gate time from 281.484 to 246.670 µs.

## Count the launches

At M=8196 on gfx1201, both projection presets use `NvFp4RowSplitConfig`. The first launch uses 128 × 128 tiles for rows 0–8191. The second uses the M=16 WMMA preset for rows 8192–8195. This leaves 12 unused rows in the last tile instead of 124. Both launches use column scaling and share the same weight and scale panels. Repacking an aligned raw checkpoint adds one preparation kernel before the two WMMA launches.

In the [matched HIP graph comparison](../../../../../../../experiments/nvfp4-rdna4/README.md#row-splitting-at-m8196), the tuned single grid took 1.78% longer on down and 0.76% longer on gate with prepared panels. To compare the two schedules with the same inputs, use the explicit override for either measured projection.

```python
from solution import SINGLE_LAUNCH_PRESETS, matmul_nvfp4_repacked

shape = (a.shape[0], weights.channels, weights.k)
split = matmul_nvfp4_repacked(a, weights)
single = matmul_nvfp4_repacked(a, weights, config=SINGLE_LAUNCH_PRESETS[shape])
```

## Practice

Complete TODO 1 in [practice.py](practice.py). Combine `low` and the already masked `high` in `merged`. The checker verifies the traced word and compares both panels byte for byte with the CPU implementation before checking the final BF16 outputs. Compare your result with [solution.py](solution.py). Run both from the repository root.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/07-single-pass-repack
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
pixi run --locked python "$lesson/audit.py"
```

Which positions does the first byte of the second word hold?

<details><summary>Answer</summary>

K8 is in the low nibble and K12 is in the high nibble.

</details>

[Previous](../06-tune-stages/README.md) · [RDNA 4 W4A8](../README.md) · [Next · LDS tuning](../08-lds-tuning/README.md)
