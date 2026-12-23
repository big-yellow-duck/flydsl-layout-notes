# 08 · Give gate and up more rows per workgroup

The paired projection decodes two weight planes for each activation. Amortize that cost across 96 rows, while keeping the single-plane down tile at 64 rows. The row order and the 64-element K stages stay the same.

Start from [Prefill · 07 · buffer stage](../07-buffer-stage/README.md). The [input contract](../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 65 times. It has 130 tokens and 260 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Count both tile sizes from the same prefix

The 130-token example has expert counts `[130,65,65]`. Expert 0 takes two gate tiles and three down tiles. Experts 1 and 2 each take one gate tile and two down tiles. The three totals are `[7,260,4]` in down-tile, valid-route and gate-tile order.

![Four gate tiles and seven down tiles use the same 260 compact route rows](../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/08-gate-rows/sizes.svg)

The gate list ends with `(2,195,65)`. The down list ends with `(2,195,64)` and `(2,259,1)`. The last row contains a repeat of token 0. Both down tiles find the activation in the same compact storage, including `activated[259,3] = 2.921875`.

## Trace the extra rows into LDS

```python
BM, BN, BK = _projection_rows(PAIR), BLOCK, BLOCK
```

For `PAIR=True` there are still four waves in a 2 × 2 arrangement. Each now owns 48 rows by 32 columns, or three bands by two bands of 16 × 16. Each thread stages three K16 activation chunks across the M dimension. Thread 14 supplies local rows 3, 35 and 67. For the final expert the third load clamps to row 64. All three use the same K chunk index 2.

The activation region grows to `96 × 72 × 2` bytes. Both weight planes together still use `128 × 72 × 2` bytes. The total is 32,256 bytes per gate workgroup. The down pass keeps its 32 × 32 wave tiles and 18,432 bytes of LDS.

## Check the launch and result

For 260 routes the short scheduler rounds up to 288 threads. Six groups prepare palettes. The gate list reserves five tiles and uses four. Its grid has 20 groups with 16 live. Down reserves seven tiles and launches 28 groups. Each uses 128 threads. The 128-thread reduction grid is `(2,130)`.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `prefill-4097-8192-p50` (8,027 tokens), the median went from **21,068.1 to 19,779.4 µs** against [Prefill · 07 · buffer stage](../07-buffer-stage/README.md), a 1.065× speedup. The gain across the 5 declared inputs ranged from 1.034× to 1.065×. The closest paired result was 27/28 wins.

The recorded 8,027-token case needed 800 gate tiles instead of 1,133. Gate/up issued 384.71 million instructions against 469.78 million. The median fetch counter rose from 1,075 to 1,211 MiB. No scratch was reported. This is a win in total graph time even with higher measured fetch traffic.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../experiments/nvfp4-moe-rdna3/results/p8.json) · [Reproduce](../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `tile_rows`. Return the appropriate tile height for the compile-time variable `pair`. Verify that the scheduler and the stage use the same two constants.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/08-gate-rows/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/08-gate-rows/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why can a larger tile hurt on a shorter prompt even if its live rows still fit in LDS?</summary>

An expert with 64 rows fills one 64-row tile. A 96-row tile computes 32 extra rows for that expert. The saved weight loads must outweigh the padded arithmetic over the whole distribution.

</details>

[NVFP4 W4A16 matmul](../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Prefill · 07 · buffer stage](../07-buffer-stage/README.md) · [Parent · Prefill](../README.md) · [Next · Prefill · 09 · active waves](../09-active-waves/README.md)
