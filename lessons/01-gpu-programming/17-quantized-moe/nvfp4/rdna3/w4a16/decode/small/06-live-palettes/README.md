# 06 · Build lookup banks only for live experts

At one token Qwen's router picks eight experts out of 256. Preparing every expert's palette can cost more than the route scheduler. Reuse the ordered tile list to find exactly one writer per active expert.

Start from [Decode · 05 · packed dots](../../05-packed-dots/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Read the tile list before writing the table

The ordered list contains `(expert, first, rows)` records with strides `[3,1]`. A palette still has shape `[2E,256,4]` in int32 words. The projection code already knows how to index these banks by expert. The change is which banks get populated.

![Tile zero and the start of each new expert write a pair of banks](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/06-live-palettes/live.svg)

The example has tile experts `[0,1,2]`. The grid now assigns two workgroups per possible tile. Divide the block ID by two for the tile, and use its remainder for the projection. Block 4 reads tile 2 and plane 0.

```python
expert = tiles[tile, 0]
previous = tiles[fx.max(tile - 1, 0), 0]
if _first_tile(tile, expert, previous):
    key = fx.thread_idx.x
    scale = _decode_e4m3_scale(key)
```

Tile 2 follows expert 1, so its two workgroups populate banks 2 and 5. When an expert needs multiple four-row tiles, later tiles see the same expert in the previous record and skip the write. In the first tile the clamped predecessor is the tile itself. Treat it specially.

Only the live prefix of the list can issue a write. A previously active expert may have stale palette bytes, but no live tile can read them until the bank is rebuilt. Both projection grids and the final reduction are unchanged.

## Check the launch and result

The example still uses three valid tiles, six palette blocks, 96 waves per projection and four reducer blocks after the single schedule block. With one Qwen token, the palette grid shrinks from 512 to 16 workgroups.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `decode-m1-p50` (1 tokens), the median went from **95.3 to 85.3 µs** against [Decode · 05 · packed dots](../../05-packed-dots/README.md), a 1.118× speedup. The gain across the 5 declared inputs ranged from 1.024× to 1.118×. The closest paired result was 18/20 wins.

The palette dispatch dropped from 4,096 waves to 128 waves on the one-token trace. The full 2 MiB allocation remains available for capture. At higher occupancy many banks are live, so testing the predecessor becomes less useful.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/d6small.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `owns_bank`. Combine the tile-zero test with the expert-change test. The starter supplies `tile`, `expert` and `previous`. Accept `(0,0,0)` and `(2,2,1)` and reject `(1,0,0)`. Use a bitwise OR so the expression also works on FlyDSL values.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/06-live-palettes/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/06-live-palettes/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why is checking only whether the previous expert differs insufficient?</summary>

The first read of the predecessor is clamped to tile zero. It always compares equal. Without the explicit first-tile condition its banks would be missing.

</details>

[Route ranks](../../../../../../../15-bf16-moe/expert-ownership/07-route-ranks/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Decode · 05 · packed dots](../../05-packed-dots/README.md) · [Parent · Small decode](../README.md) · [Next · Decode · Small · 07 · direct routes](../07-direct-routes/README.md)
