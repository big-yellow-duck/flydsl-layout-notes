# 01 · Route packed weights through WMMA

The first problem is keeping a token's identity while grouping its computation with other tokens. Use the original route number to gather the input and to put each expert's answer back in the right slot.

Start from [BF16 expert ownership](../../../../../15-bf16-moe/expert-ownership/README.md). The [input contract](../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## From token order to expert order

A flattened slot is `route = token × 2 + slot`. The four expert IDs in slot order are `[2,0,0,1]`. The scheduler counts `[2,1,1]`, so the expert starts are `[0,2,3]`. It stores three triples `(expert, first, rows)` in `tiles`. The first tile contains routes 1 and 2 in either order. The last is `(2,3,1)` and `sorted_ids[3] = 0`.

![Four token slots become three expert tiles and route zero comes back to slot zero](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/01-routed-wmma/routes.svg)

```python
position = first + fx.min(lane % MMA, rows - 1)
input_row = _input_row(sorted_ids[position], TOP_K)
```

Inside the last tile all input lanes repeat position 3 to keep the WMMA fragment full. Integer division takes route 0 back to token 0. Only live output rows store. The workgroup owning this tile and columns 0–15 has linear ID `2 × 16 = 32`.

## Decode two K16 groups from one window

[Format lesson 06](../../format/06-route-palettes/README.md) prepares a 16-byte record for each possible scale byte. Here each expert owns one bank for gate/up and another for down. This lets multiple routes reuse the rounded BF16 magnitudes. The checkpoint stays packed.

First, `_expert_rows(packed, scales, expert)` selects two views of one expert without copying any bytes. It widens the expert ID before multiplying by the stride. For example, with `H = I = 2048`, expert 512 starts at byte `512 × 2048 × 2048 = 2**31` in the packed gate/up tensor. A signed 32-bit offset would overflow here. The K loop only needs the row and window within that expert.

For K divisible by 32, `fx.flat_divide(weight_rows, (1, 16))` groups two K16 steps. Block 5 contains bytes 80–95 and scale keys 10–11. K163 falls in step 0 at byte 81. Gate channel 3 starts at byte `(2 × 512 + 3) × 128`. Adding 81 gives absolute byte **131537**. Its scale sits at byte `(2 × 512 + 3) × 16 + 10 = 16442`. For an odd number of groups, use one group per window throughout.

```python
palette_rows = fx.flat_divide(palette, (1, 1, 4))
key = fx.Int32(codes[step]) & 255
source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
```

Lanes 3 and 19 supply the same column to wave32 WMMA. Each copies four words from that record. For each packed word, `_decode_word` selects the low and high BF16 bytes by magnitude and restores the nibble sign. `fx.gemm(atom, result, a_reg, b_reg, result)` updates the FP32 accumulator. A second accumulator consumes the up row. Store their activation at `activated[3,3]`. Down reads this compact row, restores `route = sorted_ids[3]` and writes `parts[0,5]`. The reducer visits the two original slots in order.

## Check the launch and result

A single wave of 32 threads sorts the four routes by expert. Three 16-row tiles and 16 output-column tiles give 48 one-wave workgroups per projection. The reducer uses a `(2,2)` grid of 128 threads. One palette launch uses six workgroups of 256 threads for the three experts and two projections.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

Compared with the [previous version of this lesson](../../../../../../../experiments/nvfp4-moe-rdna3/results/palette.csv), the median latency reduction across the 12 cases was **45.3%**. The 64-token case went from 13,665.1 to 7,569.3 µs. The change includes both the prepared lookup and the two-group load.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../experiments/nvfp4-moe-rdna3/results/lessonsA.json) · [Reproduce](../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `token_index`. Recover the token row from `route` and `slots`. Route 1 belongs to token 0 and route 2 starts token 1.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/01-routed-wmma/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/01-routed-wmma/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why can expert 0's two routes trade positions without changing the sum?</summary>

Each position keeps its original route ID. Down restores the ID before reduction, so the sum still visits slots in their original order.

</details>

[Fused NVFP4 matmul](../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/03-fused-dequant-matmul/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · BF16 expert ownership](../../../../../15-bf16-moe/expert-ownership/README.md) · [Parent · W4A16](../README.md) · [Next · 02 · wide loads](../02-wide-loads/README.md)
