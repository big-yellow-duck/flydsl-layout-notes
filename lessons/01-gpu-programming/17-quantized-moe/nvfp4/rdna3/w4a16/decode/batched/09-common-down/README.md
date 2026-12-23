# 09 · Share the down projection across lists

Keep the live expert choice for gate/up. Once both gate kernels have written their rows, one WMMA down grid can walk both lists. This removes a projection launch and the dot-product reduction for short down tiles.

Start from [Decode · Batched · 08 · counted experts](../08-counted-experts/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 3 times. It has 6 tokens and 12 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Turn two arrays into one index space

The six-token fixture still produces `total = [1,12,2]`. There is no additional descriptor array. In the WMMA gate grid only tile 0 is active. In the WMMA down grid three tiles are active.

![One WMMA down grid indexes the large list and then the short list](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/09-common-down/union.svg)

```python
large = total[0]
tasks = _wmma_tiles(large, total[2], PAIR)
```

For `tile < large` the kernel reads `tiles[tile]`. The remaining down tiles use a local index into `light`.

```python
index = tile - large
expert = light[index, 0]
first = light[index, 1]
rows = light[index, 2]
```

Down tile 2 reads `light[1] = (2,9,3)`. Its first three lanes gather rows 9–11 of the compact activation. Other lanes can repeat a valid row. Only the three real rows are stored through `sorted_ids`.

## Bound the common grid

A short expert has at most four rows. Its one short descriptor is also exactly one 16-row down tile. The sum of both list lengths is therefore `sum_e ceil(count[e] / 16)`. The existing WMMA grid capacity is sufficient even when all experts are short. All gate stores complete before down reads the activation on the same stream.

## Check the launch and result

The repeated example uses one scheduling block and six palette blocks. Gate/up reserves 48 WMMA waves and 96 dot waves. The down grid uses all 48 WMMA waves. The final grid is `(2,6)` with 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `mixed-129-512-p50` (316 tokens), the median went from **2,904.4 to 2,790.0 µs** against [Decode · Batched · 08 · counted experts](../08-counted-experts/README.md), a 1.041× speedup. The gain across the 6 declared inputs ranged from 1.020× to 1.057×. The closest paired result was 21/24 wins.

At 316 tokens both down kernels together used 85.33 million instructions. The single down kernel used 76.43 million, with 104 VGPRs and no reported scratch. The fetched volume increased slightly. The full replay still improved.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/m9.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `task_count`. Return the live count for the WMMA grid. It receives `large`, `light` and the compile-time boolean `pair`. Test one large and two short tiles.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/09-common-down/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/09-common-down/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Would this still fit if a 12-row expert had three short descriptors?</summary>

The current argument would fail. That expert needs only one 16-row down tile. Counting three descriptors would use more space than the capacity proof allows.

</details>

[Runtime expert counts](../../../../../../../15-bf16-moe/expert-ownership/08-counted-decode/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Decode · Batched · 08 · counted experts](../08-counted-experts/README.md) · [Parent · Batched decode](../README.md) · [Next · Integrated dispatch](../../../11-integrated-dispatch/README.md)
