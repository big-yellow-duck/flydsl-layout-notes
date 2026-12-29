# 09 · Skip the arithmetic of empty gate waves

All four waves help load a gate stage. Sometimes just two of them own live outputs. Guard the private matrix work in gate/up and leave the cooperative part of the loop intact.

Start from [Prefill · 08 · gate rows](../08-gate-rows/README.md). The [input contract](../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 65 times. It has 130 tokens and 260 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Find an empty wave row

Repeat the two tokens 65 times. Expert 0 has 130 rows, split into 96 and 34 for gate/up. Look at the second gate workgroup along M for this expert. Its descriptor is `(0,96,34)`. The four waves have local row offsets `[0,0,48,48]` and column offsets `[0,32,0,32]`.

![With 34 valid rows two waves skip WMMA and all four waves still participate in every barrier](../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/09-active-waves/waves.svg)

A wave needs the multiply when its first local row precedes the live count. Both wave columns in a wave row agree. The first two waves therefore run the multiply and the last two skip it. For expert 2 there are 65 rows. Both wave rows compute and the second stores only 17 live rows per column.

## Guard one part of the loop

```python
sync()
stage_values()
sync()
fetch(groups, scale_rows, block + 1)
if fx.const_expr(PAIR):
    if _active_wave(m_offset, rows):
        compute()
else:
    compute()
lookup(expert)
```

An idle wave still brings its own share of activations and packed weights. It looks up scales, writes LDS and participates in both barriers. The same guard applies when draining the last stage. Down keeps its unconditional multiply. The epilogue still checks the individual outputs of a partially occupied wave.

For the first row of expert 2, the live gate waves supply `activated[195,3] = 2.921875`. The first down tile gathers that compact row. A route for token 0 still writes the same weighted contribution for channel 5.

## Check the launch and result

The 260-route fixture still schedules with 288 threads and builds six palettes. The two projection grids reserve 20 and 28 workgroups of four waves each. The reduction grid is `(2,130)` with 128 threads. The number of launched waves stays fixed.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `prefill-4097-8192-p50` (8,027 tokens), the median went from **20,809.6 to 20,365.6 µs** against [Prefill · 08 · gate rows](../08-gate-rows/README.md), a 1.022× speedup. The gain across the 5 declared inputs ranged from 1.003× to 1.023×. The closest paired result was 23/32 wins.

At 8,027 tokens the sum of gate wave cycles fell from 7.33 to 6.99 billion. Instruction count rose from 384.71 to 386.01 million. The instruction count alone misses the gain. A separate trial that also guarded down regressed on shorter prompts.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../experiments/nvfp4-moe-rdna3/results/p9.json) · [Reproduce](../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `run_wave`. Compare `first`, the local offset of the first row of a wave, with `rows`. Verify the boundary with 48 and 49 live rows.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/09-active-waves/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/09-active-waves/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why is a return before the first barrier unsafe for the last two waves?</summary>

Their threads own part of the next LDS tile, including weights used by the first two waves. They must also reach the same workgroup barriers. Only the private multiply may be skipped.

</details>

[NVFP4 W4A16 matmul](../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Prefill · 08 · gate rows](../08-gate-rows/README.md) · [Parent · Prefill](../README.md) · [Next · Prefill · 10 · down tails](../10-down-tails/README.md)
