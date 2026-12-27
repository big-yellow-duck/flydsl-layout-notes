# 06 · Load aligned vectors through buffer resources

A 32-row tile keeps a second set of accumulators in each lane. Reduce the register cost of addressing the inputs by taking aligned chunks from buffer resources. Keep both row bands and the half-wave exchange.

Start from [Prefill · 05 · row reuse](../../05-row-reuse/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 21 times. It has 42 tokens and 84 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Split one activation vector

Expert 2 begins at compact row 63 of the repeated fixture. The second band of lane 19 uses row 82. The gate gather follows the original token. At K group 10 the 16 BF16 elements are channels 160–175, or 32 bytes.

![Two 128-bit reads load channels 160 through 175 and the first includes index 163](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/medium/06-buffer-loads/split.svg)

```python
for part in fx.range_constexpr(_activation_copies(MMA)):
    src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
    dst8 = fx.slice(fx.flat_divide(gathered, (8,)), (None, part))
    fx.copy(load_a, src8, dst8)
```

A 128-bit buffer load copies eight BF16 elements. The first vector contains the value 2 at offset 3, and the second covers 168–175. Down uses the same address calculation with the compact activation row as input. Its first vector at K group zero includes `activated[82,3]`.

## Keep the checkpoint packed

`fx.rocdl.make_buffer_tensor` describes a common tensor base. The wide path uses four 16-byte reads for an eight-group weight window, one 8-byte read for the scales and one 16-byte read per palette lookup. Aligned BF16 rows use `BufferCopy128b`. For views starting at an odd BF16 element the narrower copy preserves the exact starting address. K widths that cannot supply both complete half-wave windows use one K16 group per step.

## Check the launch and result

With 84 routes and three experts the scheduler has one block of 256 threads. Six blocks prepare palettes. Expert 0 takes two row tiles and the others one each. Each projection reserves five tiles times 16 panels, giving 80 one-wave groups with 64 live. The reducer grid is `(2,42)` with 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `mixed-513-1023-p95` (632 tokens), the median went from **4,107.8 to 3,907.3 µs** against [Prefill · 05 · row reuse](../../05-row-reuse/README.md), a 1.051× speedup. The gain across the 6 declared inputs ranged from 1.030× to 1.051×. The closest paired result was 23/24 wins.

At 632 tokens gate/up used 168 VGPRs against 208. It issued 144.75 million instructions against 154.82 million. The fetch counter rose from 503 to 551 MiB. The complete graph still won on all six cases. For a longer input, compare the shared stage on the sibling path.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/medfinal.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `row_chunks`. Convert an activation length in elements to 16-byte chunks. Test lengths 8 and 16. Include the two bytes per BF16 element.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/medium/06-buffer-loads/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/medium/06-buffer-loads/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why does channel 163 use element offset 3 even though it is the high nibble of a weight byte?</summary>

The activation has one BF16 element per channel. The weight has two codes per byte. Index 163 is element 3 of the first activation vector in group 10, and code 1 of weight byte 81.

</details>

[NVFP4 W4A16 matmul](../../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Prefill · 05 · row reuse](../../05-row-reuse/README.md) · [Parent · Medium prefill](../README.md) · [Next · Integrated dispatch](../../../11-integrated-dispatch/README.md)
