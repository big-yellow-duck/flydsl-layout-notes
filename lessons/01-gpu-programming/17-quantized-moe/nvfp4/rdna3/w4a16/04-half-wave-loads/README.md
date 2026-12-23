# 04 · Share packed loads between paired lanes

RDNA 3 WMMA needs the same column in the two halves of a wave. Those lanes can cooperate on the fetch, then duplicate the register values just before WMMA uses them.

Start from [03 · expert palettes](../03-expert-palettes/README.md). The [input contract](../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Give each lane a disjoint view

Each packed window contains eight K16 groups, or 64 weight bytes and eight scale bytes. `groups` divides the final axis into 64-byte windows. `scales_view` divides the scale axis into groups of eight.

```python
groups = fx.flat_divide(packed, (1, 1, 8 * STEPS))
scales_view = fx.flat_divide(scales, (1, 1, STEPS))
```

![Lanes 3 and 19 exchange their disjoint halves of the packed row](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/04-half-wave-loads/lanes.svg)

Lanes 3 and 19 both need column 3. At block 0, lane 3 reads bytes 0–63 and lane 19 reads 64–127. Group 10 is in lane 19's window at step 2. Byte 81 is its local byte 17. The partner of either lane is `lane XOR 16`.

```python
remote[i] = fx.shuffle_xor(u32[i], MMA, WAVE)
temp[i] = (lane // MMA == half).select(u32[i], remote[i])
```

The first half iteration exchanges the packed words and the scale words. Both lanes now choose window 0, then both choose window 1 from the saved values. `stage = (block × 2 + half) × 8 + step` covers all 16 groups once in each lane. The palette decodes the selected words for WMMA. Down uses the same exchange and scatters to slot 0.

When the K width cannot be divided into complete 256-value blocks, the code uses one K16 group per step and skips the exchange.

## Check the launch and result

A single workgroup of 256 threads sorts the four routes by expert. Three 16-row tiles and 16 output-column tiles give 48 one-wave workgroups per projection. The reducer uses a `(2,2)` grid of 128 threads. Palette preparation uses six groups of 256 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `decode-m64-p50` (64 tokens), the median went from **3,956.2 to 1,995.7 µs** against [03 · expert palettes](../03-expert-palettes/README.md), a 1.982× speedup. The gain across the 12 declared inputs ranged from 1.314× to 2.308×. The closest paired result was 12/12 wins.

At 64 tokens gate/up fetches went from 1,268 to 340 MiB and down fetches from 219 to 101 MiB. Gate/up uses 168 VGPRs, up from 128. A separate [fixed-width exchange control](../../../../../../../experiments/nvfp4-moe-rdna3/results/sh4ab.json) isolates the lane exchange from tuning its window size.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../experiments/nvfp4-moe-rdna3/results/lessonsA.json) · [Reproduce](../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `source_window`. Compute the window number from `block` and the 16-lane half containing `lane`. For block 0, lanes 3 and 19 must yield windows 0 and 1.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/04-half-wave-loads/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/04-half-wave-loads/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Can the two lanes keep their different values and call WMMA immediately?</summary>

No. They represent the same column in the WMMA B fragment. Each step needs matching data in both lanes. Exchanging the packed operands before lookup provides that duplication.

</details>

[Packed weight access in the matmul track](../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/06-repacked-weights/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · 03 · expert palettes](../03-expert-palettes/README.md) · [Parent · W4A16](../README.md) · [Next · Decode · 05 · packed dots](../decode/05-packed-dots/README.md) · [Next · Prefill · 05 · row reuse](../prefil/05-row-reuse/README.md)
