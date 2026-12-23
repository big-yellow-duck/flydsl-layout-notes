# 07 · Use buffer resources for staged activations and palettes

The shared stage has several input streams. Put aligned activations and the fixed-size lookup records behind buffer descriptors. Keep the packed weight bytes and scale keys on their previous loads.

Start from [Prefill · 06 · shared stage](../06-shared-stage/README.md). The [input contract](../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 35 times. It has 70 tokens and 140 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Gather a complete record

Continue with expert 2 at row 105. For the first panel, thread 14 covers output columns 3 and 35 in gate and in up. At K block 2 it reads group 10 along the K axis. Its four items are gate 3, gate 35, up 3 and up 35.

![Four register records hold two gate lookups and two up lookups with four words each](../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/07-buffer-stage/records.svg)

```python
key = fx.Int32(keys[item]) & 255
source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
fx.copy(load_palette, source, fx.slice(t_dst, (None, item)))
```

`key` is the **value** of the scale byte. Group 10 for gate 3 has byte `0x38`, so lookup uses entry 56 of expert 2. A 128-bit copy brings four 32-bit words to the registers for this item. The first two contain the eight low bytes. The last two contain the high bytes.

```python
for q in fx.range_constexpr(4):
    cached[q] = lookups[_palette_word(item, q)]
```

Item 3, word 2 is slot 14. Gate 3 uses item 0 and up 3 uses item 2. Their reconstructed BF16 weights meet in the same LDS layout and WMMA instructions as before.

## Keep alignment explicit

The aligned A view uses `fx.rocdl.make_buffer_tensor(a, max_size=False)`. The lookup table is always 16-byte aligned. The packed B bytes and scale keys can be addressed independently of those two resources. The alternative loads for a BF16 view with an offset still operate on the original element coordinates.

## Check the launch and result

For 140 routes one scheduling block and six palette blocks prepare four live row tiles, two for expert 0 and one for each remaining expert. Each projection reserves five row tiles times four panels. Sixteen of the 20 workgroups are live. The final grid is `(2,70)`. All projection and reduction groups have 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `prefill-4097-8192-p50` (8,027 tokens), the median went from **22,477.9 to 22,258.7 µs** against [Prefill · 06 · shared stage](../06-shared-stage/README.md), a 1.010× speedup. The gain across the 5 declared inputs ranged from 1.005× to 1.019×. The closest paired result was 29/40 wins.

The improvement is small. Gate/up dropped from 488.64 to 469.78 million instructions. Down dropped from 421.47 to 412.21 million, using 208 VGPRs against 216. The comparison used 40 interleaved rounds per input. The experiment archive includes the variants that switched other streams.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../experiments/nvfp4-moe-rdna3/results/p7final.json) · [Reproduce](../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `palette_slot`. Find the word index of `q` within lookup record `item`. A 128-bit transfer covers four 32-bit words.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/07-buffer-stage/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/07-buffer-stage/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why does the up lookup for channel 3 use the same table as gate 3?</summary>

The two planes are different rows of the first checkpoint tensor. They share that expert's global multiplier. They can use different scale bytes to index different entries in the same table.

</details>

[NVFP4 W4A16 matmul](../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Prefill · 06 · shared stage](../06-shared-stage/README.md) · [Parent · Prefill](../README.md) · [Next · Prefill · 08 · gate rows](../08-gate-rows/README.md)
