# 07 · Use buffer loads in the down projection

The gate path keeps its four-row dots. In the down WMMA wave, make the base and bounds of each source explicit with a buffer resource. Leave the order of the K windows and weight decode unchanged.

Start from [Decode · Batched · 06 · projection tiles](../06-projection-tiles/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 21 times. It has 42 tokens and 84 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Cut a packed window into four reads

In the repeated example, expert 2 begins at compact row 63. Its first down tile covers rows 63–78. Follow lane 5 of its first output panel. It contributes to output column 5. Lane 21 is the matching lane in the upper half-wave.

![Four packed 16-byte parts correspond to eight scale groups in the lower half-window](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/07-buffer-down/bytes.svg)

Each group of 16 K elements occupies eight bytes and has one scale. Eight groups give the lower lane 64 bytes. Its partner loads bytes 64–127. The first part of lane 5 contains `w2[2,5,1]`. The high code uses the first scale and multiplies the nonzero activation at channel 3.

## Describe each transfer

```python
weight_rows, scale_rows = _expert_rows(packed, scales, expert)
if fx.const_expr(WIDE):
    weight_rows = fx.rocdl.make_buffer_tensor(weight_rows, max_size=False)
    scale_rows = fx.rocdl.make_buffer_tensor(scale_rows, max_size=False)
```

Each descriptor starts at the selected expert, so the buffer offset only needs to reach bytes within that matrix. The wide path slices a selected source window and its register destination into matching vectors. `load_w` is a `BufferCopy128b` atom with byte elements.

```python
pieces = fx.flat_divide(source, (16,))
destinations = fx.flat_divide(octets, (16,))
for part in fx.range_constexpr(_weight_copies(STEPS)):
    fx.copy(
        load_w, fx.slice(pieces, (None, part)), fx.slice(destinations, (None, part))
    )
```

Each half-wave reads eight scales with one 64-bit buffer transfer per lane. The aligned activation and lookup vectors also use buffer loads. Short K windows and offset views use narrower copies where needed. The two half-waves still exchange the packed windows before WMMA.

## Check the launch and result

For the repeated inputs the 96-thread scheduler makes 23 gate and seven down descriptors. Six groups build the palettes. Gate launches `23 × 32` waves, down reserves `8 × 16` waves and the final grid is `(2,42)` with 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `decode-m64-p50` (64 tokens), the median went from **1,611.4 to 1,573.1 µs** against [Decode · Batched · 06 · projection tiles](../06-projection-tiles/README.md), a 1.024× speedup. The gain across the 5 declared inputs ranged from 1.021× to 1.024×. The closest paired result was 30/32 wins.

At 64 tokens the down kernel went from 144 to 104 VGPRs and 46.52 to 42.14 million instructions. Fetch volume rose slightly. Gate/up stayed at 224 VGPRs. Buffer loads have to earn their place separately on each path.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/d7batch.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `packed_chunks`. Count 16-byte chunks for a window of `steps` groups. Check both four and eight groups.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/07-buffer-down/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/07-buffer-down/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Would a single 128-bit load cover all eight scales and weights?</summary>

No. The scales are in another tensor, and the weights alone occupy 64 bytes. The four weight transfers can share one buffer descriptor.

</details>

[NVFP4 W4A16 matmul](../../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Decode · Batched · 06 · projection tiles](../06-projection-tiles/README.md) · [Parent · Batched decode](../README.md) · [Next · Decode · Batched · 08 · counted experts](../08-counted-experts/README.md)
