# Exact FP8 rotation and WMMA scheduling

**Keep ordinary E4M3FN bytes in the [fixed 8 × 512 panel](fixed.md).** Moving a bit during preparation reduced the number of vector instructions. On a Radeon 8060S the resulting geometric mean speedup was 1.0009× across 54 projections and row counts. None cleared the paired win rule. These experiments use the fixed reader as the baseline throughout.

## Prepare once

From this directory, use [prepare_fixed](rotation.py) with a contiguous finite E4M3FN weight matrix or its raw bytes. All variants accept the same logical `[N,K]` and the original FP32 scale. Each call uses one fused kernel. Only M and the compute schedule may change between calls.

```python
from rotation import matmul_fp8, prepare_fixed

w = prepare_fixed(b, "rotated")  # omit the second argument for ordinary bytes
for x in batches:
    y = matmul_fp8(x, w, scales)
```

The [packer and reader](adaptive.py) rotate only the seven magnitude bits, moving the lowest mantissa bit to bit 6. For example, `0x39` (1.125) becomes `0x5C`. The high byte of the intermediate half is `0x1C` and the low byte is `0x80`. The half bits `0x1C80` encode 1.125 / 256. Widening to FP32 and multiplying by 256 gives exactly 1.125 before BF16 conversion.

```python
encoded = (codes & 0x80) | ((codes & 0x7E) >> 1) | ((codes & 1) << 6)
# Four stored bytes arrive together in one 32-bit word.
hi = word & 0xBFBFBFBF
lo = (word << 1) & 0x80808080
```

The two permutations form half pairs as in the existing bridge. Keeping the correction inside the decoder preserves the range of intermediate products. Both NaN codes are rejected at load time. The sign stays in bit 7, so flipping signs in a captured buffer works in both formats. A compile-time flag selects the decoder. The cache key includes the encoding because shapes and dtypes alone cannot distinguish the buffers.

## Which changes helped?

The [timing driver](rotation.py) checks scaled FP32 references, output guards, captured weights and scales. Each graph visits three real checkpoint layers. Three new seeds give eleven interleaved rounds each, excluding preparation, compilation and allocation. The [win rule](adaptive-repack/README.md#benchmark) budgets 756 directional comparisons. Raw times, launch settings and paired samples are saved for [output](results/rotation/out-test.json), [QKV](results/rotation/qkv-test.json) and [QKVZ](results/rotation/qkvz-test.json).

Each ratio below is the geometric mean of paired medians on the same cases. Above one favors the candidate. The row counts differ because some schedules operate only on specific compute tiles. No candidate beat plain bytes decisively in any individual case.

| Candidate | What changes | Cases | Over plain | Over rotation alone |
| --- | --- | ---: | ---: | ---: |
| `rotated` | Rotate the bytes, preserve the compute presets | 54 | 1.0009× | 1.0000× |
| `word` | Decode four bytes per chunk during K16 steps | 6 | 0.9991× | 0.9978× |
| `late` | Delay the next panel's conversion to the second half of the stage | 22 | 0.9981× | 0.9920× |
| `post` | Place each conversion after the current WMMA in source order | 17 | 0.9989× | 0.9998× |
| `plain-group1` | Traverse N before advancing to the next 256-row block, original bytes | 9 | 1.0010× | 0.9971× |
| `group1` | Same traversal with rotated bytes | 9 | 1.0109× | 1.0049× |

The source order gives the compiler scheduling opportunities. It does not force a particular instruction issue order. On output at M = 48, delayed conversion lost decisively to the unchanged rotated schedule. Removing M grouping with rotated bytes improved output at M = 512, 1024 and 2048 by about 3.5% over plain, with little benefit on the wider projections.

## Large-M reuse

The short [output](results/rotation/out-screen.json), [QKV](results/rotation/qkv-screen.json) and [QKVZ](results/rotation/qkvz-screen.json) screens include even conversion across steps, two K32 LDS slots, row groups of one or eight and 512-row tiles with N64 or N128. Each screen used one seed and six rounds. The baseline uses a 256 × 128 tile with a K64 stage, swizzled LDS and one slot.

Doubling the rows to 512 lets more output rows consume each decoded B tile. K32 limits storage for A and decoded B to 40 KiB at N128 with swizzling. The 512 threads have only 256 distinct K16 vectors of B. The first version duplicated loads and conversion and let only the first 256 threads publish B. The follow-up assigns a distinct K8 vector to each thread using a 64-bit global copy and one 128-bit BF16 LDS store.

Across the [output](results/rotation/out-compact.json), [QKV](results/rotation/qkv-compact.json) and [QKVZ](results/rotation/qkvz-compact.json) follow-up screens, the best 512-row schedule still trailed the original 256-row tile on every case. The K8 control on the original 256-row tile also failed to show a consistent benefit.

## Hardware counters

The [profiler](profile_rotation.py) collects four counter groups in separate rocprofv3 passes, with three launches per configuration after warmup. The [raw counter samples](results/rotation/counters.json) cover 110 configurations. These are dispatch totals. The external read volume weights each GL2 external read request by its reported size, including all operands. The LDS wait column gives the raw `SQ_WAIT_INST_LDS_sum` counter in millions. It is not elapsed time.

| Projection and M | Variant | VGPRs | Scratch bytes | VALU instructions, millions | LDS wait, millions | External reads, MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Output 1 | plain | 104 | 0 | 5.279 | 0 | 30.06 |
| Output 1 | rotated | 96 | 0 | 4.541 | 0 | 30.07 |
| QKV 64 | plain | 256 | 0 | 9.268 | 0.289 | 72.66 |
| QKV 64 | rotated | 256 | 0 | 8.120 | 0.243 | 72.58 |
| Output 512 | plain | 256 | 12 | 11.759 | 15.15 | 47.02 |
| Output 512 | rotated | 256 | 12 | 10.776 | 14.93 | 46.27 |
| Output 512 | reuse512 | 256 | 860 | 40.035 | 3.18 | 2680.62 |
| Output 512 | reuse512k8 | 216 | 0 | 8.005 | 67.65 | 46.44 |

Rotation cut dynamic VALU instructions by 14.0% on output M = 1 and 12.4% on QKV M = 64. Similar read volume and nearly unchanged timings limit the case for changing the encoding. For the 512-row tile, K8 ownership removed scratch and most of the extra memory traffic. The LDS wait counter was still 4.46× that of the 256-row plain baseline. The higher wait count is consistent with a cost from having twice as many K stages and synchronization points.

## Reproduce

Use the pinned environment from the repository root. Only the timing and profiler runs need the cached [checkpoint](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/fixtures.py). The checker verifies all 254 finite bytes, signed zero, both invalid encodings, unaligned tails, guarded channel-scaled outputs and alternating plain and rotated launches. The profiler requires bit-identical results when summation order is held constant. The N64 variant changes the starting K offset per output column, so its reference uses the same tile with unrotated weights and a separate scaled FP32 check.

```bash
dir=experiments/fp8-w8a16-rdna3/adaptive
pixi run --locked python "$dir/check_rotation.py"
pixi run --locked python "$dir/rotation.py" --screen
pixi run --locked python "$dir/rotation.py" --compact
pixi run --locked python "$dir/rotation.py"
pixi run --locked python "$dir/profile_rotation.py"
pixi run --locked python "$dir/rotation_report.py"
```
