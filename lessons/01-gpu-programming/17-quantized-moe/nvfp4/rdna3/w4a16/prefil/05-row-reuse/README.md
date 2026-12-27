# 05 · Reuse each decoded weight across two row bands

For prefill, the cost of reconstructing weights for each row tile grows with the prompt. Put a second 16-row band in the same wave. A single decoded B fragment can then feed both bands.

Start from [04 · half wave loads](../../04-half-wave-loads/README.md). The [input contract](../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 21 times. It has 42 tokens and 84 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Follow a lane through two row bands

The repeated fixture gives counts `[42,21,21]` and expert 2 begins at sorted row 63. Both halves of wave32 need the same A rows. For lane 19 the row in band 0 is `19 % 16 = 3`. The row in band 1 is `16 + 3 = 19`.

![Two WMMA row bands share one decoded weight fragment while the last band has only five live rows](../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/05-row-reuse/bands.svg)

```python
position = first + fx.min(_band_row(band, lane), rows - 1)
```

The two compact rows are 66 and 82. Every route to expert 2 selects a repeat of token 0. Both see 2 at K index 163. Lane 3 is the partner of lane 19. The paired lanes still read different halves of the packed K window. After exchange and decode they have the same weight fragment.

## Grow A and C together

```python
for j in fx.range_constexpr(MMA):
    a_reg[MMA * band + j] = gathered[j]
```

The two A fragments share the B register fragment at each `fx.gemm`. The accumulator covers `32 × 16` outputs. Each lane now owns 16 FP32 results per projection plane. Band 1 has five live rows for expert 2. The rest repeat the final valid row to keep the loads in bounds. A store predicate drops those extra results. The down pass gathers `activated[82,3]` and uses `sorted_ids[82]` to identify its destination slot.

## Check the launch and result

With 84 routes and three experts the scheduler has one block of 256 threads. Six blocks prepare palettes. Expert 0 takes two row tiles and the others one each. Each projection reserves five tiles times 16 panels, giving 80 one-wave groups with 64 live. The reducer grid is `(2,42)` with 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `prefill-4097-8192-p50` (8,027 tokens), the median went from **35,521.5 to 27,659.9 µs** against [04 · half wave loads](../../04-half-wave-loads/README.md), a 1.284× speedup. The gain across the 4 declared inputs ranged from 1.021× to 1.313×. The closest paired result was 11/14 wins.

For this trace, row tiles fell from 4,132 to 2,133. Gate/up instruction count fell from 1,903.92 to 1,088.38 million. It used 208 VGPRs in place of 168. Continue with buffer loads for medium prompts or cooperative staging for longer prompts.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../experiments/nvfp4-moe-rdna3/results/pref5.json) · [Reproduce](../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `source_row`. Map a band and a wave lane to a local row. Lanes 3 and 19 should agree in each band.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/05-row-reuse/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/05-row-reuse/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why can this lose when all experts have four or fewer rows?</summary>

The first band already covers the live rows. The second band adds accumulator state and padded computation without saving a weight decode.

</details>

[NVFP4 W4A16 matmul](../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · 04 · half wave loads](../../04-half-wave-loads/README.md) · [Parent · Prefill](../README.md) · [Next · Prefill · Medium · 06 · buffer loads](../medium/06-buffer-loads/README.md) · [Next · Prefill · 06 · shared stage](../06-shared-stage/README.md)
