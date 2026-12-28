# 08 · Interleave strips of output columns

Skip sorting and give each wave one route. The route index selects the activation and output row directly. With up to three tokens, visit every panel of one route before the next. For larger batches, interleave short strips across routes so nearby blocks can reuse weights.

Start from [Decode · Small · 06 · live palettes](../06-live-palettes/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Map a block to a panel

A panel is the set of columns produced by one wave. Its width `COLS` depends on how many lanes share a dot product. `COLUMNS` counts panels, and `SPAN` must divide that count to keep the grid rectangular.

```python
COLUMNS = (N + COLS - 1) // COLS
SPAN = COLUMNS if R <= 3 * TOP_K else min(WIDTH, COLUMNS & -COLUMNS)
band = fx.block_idx.x // SPAN
route = band % R
panel = _panel(fx.block_idx.x, band, SPAN, R)
requested = panel * COLS + lane // SUB
```

In the two-token trace there are 32 panels per route. The entire width fits into one strip. Block 0 serves route 0. Lane 12 has `12 // 4 = 3` and takes part in gate channel 3. Down block 0, lanes 20–23 produce channel 5.

![Four tokens give 32 routes per strip and map block 2115 to route 1 and column 67](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/08-column-strips/strips.svg)

## Try a second strip

For four Qwen4 tokens, `R = 32`. Gate/up has 512 one-column panels. A strip spans 64 panels, so 2,048 blocks cover one strip across all routes. Block 2,115 has `band = 33` and `route = 1`. Its strip number is 1 and its local offset is 3, so it produces column 67. Down produces four columns per wave. It still has 512 panels per route.

The inverse mapping `block = (panel // SPAN × R + route) × SPAN + panel % SPAN` proves that each pair appears once. The dot products, bank indices and output order stay unchanged.

## Check the launch and result

The trace still needs six palette groups, 128 waves per projection and four reducer groups. The extra `[4,512]` test uses eight routes, 128 panels per route and two strips. The Qwen4 example launches `32 × 512` groups for each projection.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `answer-majority-2-8-p95` (4 tokens), the median went from **218.9 to 206.7 µs** against the original route-major order, a 1.059× speedup. The gain across the 7 declared inputs ranged from 1.014× to 1.219×. The closest paired result was 28/28 wins.

The four-token decode sample `d4` showed a gate/up fetch counter of 34.0 MiB against 36.1 MiB, while instruction count rose from 11.12 to 11.53 million. The interleave also beat sorted four-row dots on all seven cases. The three-token check favored the previous order.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/s8.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `panel_number`. Recover the strip number from `band` and `routes`. Scale it by `span` and add the offset of `block` within a strip.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/08-column-strips/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/08-column-strips/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why use the lowest set bit of the panel count?</summary>

It is a power of two that divides the panel count. Capping it at 64 preserves divisibility. For 96 panels this gives three strips of 32 without any remainder.

</details>

[NVFP4 W4A16 matmul](../../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Decode · Small · 06 · live palettes](../06-live-palettes/README.md) · [Parent · Small decode](../README.md) · [Next · Integrated dispatch](../../../11-integrated-dispatch/README.md)
