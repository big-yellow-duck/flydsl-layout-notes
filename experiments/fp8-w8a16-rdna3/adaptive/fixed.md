# Does one fixed FP8 panel work across layers?

On the Radeon 8060S, **8 × 512 is a simple default for these aligned projections**. The adaptive rule already selects that layout for QKV and QKVZ. Its only difference on the three full projections is using 32 × 512 for output. On that matrix, the fixed 8 × 512 pack was 0.51% faster by geometric mean over 18 values of M. Neither choice cleared the [win rule](adaptive-repack/README.md#benchmark) against the other at any M.

## Fixed 8 × 512 versus the current dispatcher

Against [lesson 03](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md), the fixed path had a lower paired median in 54 of 54 cases, with a geometric mean speedup of **1.049×**. Only 15 cases met the [promotion threshold](adaptive-repack/README.md#benchmark). Lesson 03 reads checkpoint rows and uses byte lookups. The fixed path uses the finite FP16 bridge, panel order and swizzled LDS for the tall tile. This comparison includes all three changes. It excludes one-time packing.

| Projection | Geometric mean speedup | Clear wins | M = 1 | M = 8 | M = 64 | M = 2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Output](results/once/out-eight.json) | 1.076× | 11/18 | 1.070× | 1.153× | 1.105× | 1.055× |
| [QKV](results/once/qkv-eight.json) | 1.038× | 2/18 | 1.005× | 1.017× | 1.091× | 1.036× |
| [QKVZ](results/once/qkvz-eight.json) | 1.035× | 2/18 | 1.005× | 1.015× | 1.096× | 1.036× |

Each speedup is based on paired lesson 03 time divided by fixed time. The output measurement completes the earlier QKV and QKVZ runs with the same kernel hash, device, checkpoint revision, seeds and timing protocol. The [harness](once.py) labels the candidate timing column `adaptive` in these files. The `--eight` mode fixes its layout to `8x512` across all M. Run `pixi run --locked python experiments/fp8-w8a16-rdna3/adaptive/once.py --eight` for all three projections.

## Keep the conversion identical

The [comparison with lesson 03](adaptive-repack/timings.md) includes the finite FP16 conversion path and a change to LDS staging. To isolate the layout, [this benchmark](fixed.py) uses the same FP8 conversion, WMMA or dot dispatcher, LDS settings, activation inputs, scales and output buffers for all packs. They use the same compute schedule and physical dimensions on all 54 full projection cases. For a shape that does not divide into complete panels, the fixed packs round up to complete panels and the adaptive rule keeps its original padding budget. This can change the compute schedule on cropped inputs.

Each pack is created once per rotated layer and reused across M. Only the fused projection is timed. A fixed panel identical to the selected one reuses the same graph samples, giving exactly 1×. The harness verifies that the selected bytes and launch configurations agree with the standalone exercise.

## Measurements

Each cell shows the geometric mean of paired **adaptive time divided by fixed time**. Values above one favor the fixed panel. Padding is extra weight storage relative to the logical byte count. The first three rows cover M from 1 to 2048. The remaining rows use M = 1, 32 and 256. The K and Z projections are separate checkpoint tensors. The last three rows are K crops.

| Projection | N × K | Adaptive | 8 × 512 padding | 8 × 512 | 16 × 512 | 32 × 512 | 128 × 64 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [out](results/once/fixed/out.json) | 5120 × 6144 | 32x512 | 0.00% | 1.0051× | 1.0025× | 1.0000× | 0.9710× |
| [qkv](results/once/fixed/qkv.json) | 14336 × 5120 | 8x512 | 0.00% | 1.0000× | 0.9958× | 0.9959× | 0.9712× |
| [qkvz](results/once/fixed/qkvz.json) | 16384 × 5120 | 8x512 | 0.00% | 1.0000× | 0.9975× | 0.9924× | 0.9766× |
| [k](results/once/fixed/k.json) | 1024 × 5120 | 32x512 | 0.00% | 1.0057× | 1.0038× | 1.0000× | 0.9870× |
| [z](results/once/fixed/z.json) | 6144 × 5120 | 8x512 | 0.00% | 1.0000× | 0.9948× | 0.9911× | 0.9716× |
| [k64](results/once/fixed/k64.json) | 5120 × 4864 | 32x64 | 5.26% | 0.9911× | 0.9899× | 0.9888× | 0.9971× |
| [edge](results/once/fixed/edge.json) | 1024 × 1552 | small | 31.96% | 1.6495× | 1.6335× | 1.6448× | 1.6292× |
| [tail](results/once/fixed/tail.json) | 5120 × 5100 | 8x512 | 0.39% | 1.0000× | 0.9955× | 0.9970× | 0.9451× |

Across the 54 full projection cases, fixed 8 × 512 achieved 1.0017× over adaptive. The 36 exact matches are QKV and QKVZ. The earlier 128 × 64 panel lost decisively to adaptive in 14 cases. None of the three K512 panel heights showed a clear advantage over adaptive in either direction.

The K = 1552 crop illustrates the cost of choosing a width unconditionally. The adaptive rule keeps K = 1552 with a 16 × 16 panel (`small`). Rounding K to 2048 adds 31.96% storage but enables dot for M = 1, reducing median time from 24.0 to 9.4 µs. At M = 256 the 128 × 64 panel rounds K to 1600, adding only 3.09% storage, and took 52.5 µs against 75.9 µs for 8 × 512. At K = 4864 and M = 256 the adaptive 32 × 64 panel took 375.0 µs against 395.2 µs for 8 × 512. These shape-specific timing differences include any changes to compute tiles induced by padding.

See the [fixed-layout follow-up](rotation.md) for the exact byte rotation, WMMA scheduling and large-tile experiments.

## Reproduce

The [same timing harness](once.py) rotates three real layers, tests scaled FP32 references, guards output rows and probes captured sign and scale changes. Three seeds each give eleven interleaved rounds. The paired test budgets 552 directional comparisons. The stored samples use `panel` for 128 × 64 and `small` for 16 × 16. For the fixed versus adaptive comparison, run the first command with the cached checkpoint or the second to summarize saved results.

```bash
pixi run --locked python experiments/fp8-w8a16-rdna3/adaptive/fixed.py
pixi run --locked python experiments/fp8-w8a16-rdna3/adaptive/fixed.py --report
```
