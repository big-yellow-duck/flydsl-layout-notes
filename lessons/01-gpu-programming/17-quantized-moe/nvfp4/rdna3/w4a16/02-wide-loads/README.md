# 02 · Fetch several K16 groups in a window

Gate and up read two packed rows for every activation row. Fetch four K16 groups from each weight row together. Down keeps the two-group window from lesson 01. Both projections use the same expert palettes.

Start from [01 · routed wmma](../01-routed-wmma/README.md). The [input contract](../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Locate byte 81 inside a wider view

For gate/up on this input, `STEPS = 4`. A packed window is 32 bytes. The matching scale window is four bytes. The input activation view still holds K16 groups.

```python
weight_rows, scale_rows = _expert_rows(packed, scales, expert)
groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
scales_view = fx.flat_divide(scale_rows, (1, STEPS))
```

![Window two covers bytes 64 through 95 and group ten contains byte 81](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/02-wide-loads/window.svg)

For gate row 3, lanes 3 and 19 select window `block = 2`. Two aligned 128-bit copies cover bytes 64–95. Step 2 selects bytes 80–87, with byte 81 one byte into this group. The matching activation starts at K160.

```python
stage = _stage(block, step, STEPS)
src = fx.slice(a_groups, (0, None, input_row, stage))
fx.copy(load_a, src, gathered)
```

Using `step` alone would read K32–47. Use the absolute group for A and the local step for the packed register window. The two results still meet at `activated[3,3]`. Down restores slot 0 through `sorted_ids[3]`.

The launcher chooses the window by projection for every token count. If H is indivisible by 64, gate/up uses one K16 group. If I is indivisible by 32, down uses one K16 group.

## Check the launch and result

A single wave of 32 threads sorts the four routes by expert. Three 16-row tiles and 16 output-column tiles give 48 one-wave workgroups per projection. The reducer uses a `(2,2)` grid of 128 threads. One palette launch uses six workgroups of 256 threads for the three experts and two projections.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `decode-m64-p50` (64 tokens), median latency fell from **7,569.3 to 4,391.5 µs** compared with lesson 01. Across the 12 inputs the speedup ranged from 1.346–1.724×. The closest case had 12/12 paired wins.

Compared with the [previous version of this lesson](../../../../../../../experiments/nvfp4-moe-rdna3/results/palette.csv), the median latency reduction across the 12 cases was **15.9%**. The 64-token case went from 5,162.9 to 4,391.5 µs. This comparison includes both the palette and the projection-specific load widths.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../experiments/nvfp4-moe-rdna3/results/lessonsA.json) · [Reproduce](../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `group_index`. Compute the absolute K16 group from `block`, `step` and `width`. With `(2,2,4)` you should get 10.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/02-wide-loads/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/02-wide-loads/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why is the scale window four bytes while the packed window has 32?</summary>

Each K16 group has eight weight bytes but shares one scale. Four groups therefore take 32 weight bytes and four scale bytes.

</details>

[Tuning matmul across M](../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/04-tune-matmul/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · 01 · routed wmma](../01-routed-wmma/README.md) · [Parent · W4A16](../README.md) · [Next · 03 · expert palettes](../03-expert-palettes/README.md)
