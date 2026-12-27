# 05 · Accumulate packed BF16 pairs across K

With one or two tokens per expert, most of the rows in a 16-row WMMA tile are padding. Give a wave up to four rows and split each dot product across a power-of-two group of lanes.

Start from [04 · half wave loads](../../04-half-wave-loads/README.md). The [input contract](../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Keep pairs together

View each row as K16 activation groups and 32-byte weight windows. A weight window covers 64 K positions and four scale bytes. Each K16 activation group supplies eight packed BF16 pairs. `_decode_word` returns four packed pairs from four checkpoint bytes. These uint32 registers carry BF16 bit patterns.

![Lane 14 supplies the nonzero dot product and lane 12 stores the result](../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/05-packed-dots/reduction.svg)

Here `CHUNKS = 256 / 64 = 4`, so `SUB = 4` lanes cover a column. Eight columns fit in a wave. Lanes 12–15 cover gate column 3. Lane 14 owns depth window 2. Its step 2 reaches K160–175 and includes index 163, the high member of the pair (162,163).

```python
limb = _depth_lane(lane, SUB)
block = chunk * SUB + limb
stage = block * STEPS + step
```

## Reduce just the lanes of one column

`_dot_bf16_pair` calls `fx.rocdl.fdot2_f32_bf16_` with FP32 accumulators. Two partial sums per row keep consecutive pairs independent. Add the partials, then use XOR distances 1 and 2. All four lanes see a gate sum of 1. Only lane 12 has `limb == 0` and writes the activation. On down, that same rule gives one writer per route and column.

The group must divide the number of complete K windows. `CHUNKS & -CHUNKS` gives its largest power-of-two factor. Limit it to 32 for gate/up and eight for down. Those limits cover Qwen's K = 2048 and K = 512 in a single pass with four K16 groups per lane. An incomplete output-column group clamps loads and suppresses its extra stores.

## Check the launch and result

One 256-thread workgroup builds three row tiles. Six 256-thread workgroups prepare the banks. Each projection uses `3 × (256 / 8) = 96` wave32 workgroups. The reducer uses a `(2,2)` grid of 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `decode-m1-p50` (1 tokens), the median went from **209.4 to 94.9 µs** against [04 · half wave loads](../../04-half-wave-loads/README.md), a 2.207× speedup. The gain across the 7 declared inputs ranged from 1.030× to 2.207×. The closest paired result was 20/20 wins.

At 64 tokens, gate/up fetches fell from 340 to 193 MiB. The projection used 224 VGPRs and issued 130 million instructions, up from 76 million. A separate 316-token run favored 16-row WMMA once experts could reuse weights across more rows.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../experiments/nvfp4-moe-rdna3/results/d5final.json) · [Reproduce](../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `k_lane`. Find the lane's coordinate along K from `lane` and `lanes_per_column`. Lane 14 in a group of four must return 2. Lane 12 must return 0.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/05-packed-dots/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/05-packed-dots/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why would an extra XOR distance of four be wrong in this example?</summary>

It would cross the four-lane boundary and add a neighboring column's partial sum. Stop after the log₂(SUB) exchanges within this column.

</details>

[Packed dot GEMV](../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/07-packed-dot-gemv/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · 04 · half wave loads](../../04-half-wave-loads/README.md) · [Parent · Decode](../README.md) · [Next · Decode · Small · 06 · live palettes](../small/06-live-palettes/README.md) · [Next · Decode · Batched · 06 · projection tiles](../batched/06-projection-tiles/README.md)
