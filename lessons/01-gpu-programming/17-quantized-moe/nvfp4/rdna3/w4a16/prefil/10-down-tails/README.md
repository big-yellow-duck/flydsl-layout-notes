# 10 · Separate short final down tiles

Keep the 96-row gate grid. For down, split off final tiles of one to 32 rows into a second worklist. Both down grids use the same four-wave kernel. Only the number of staged activation rows changes.

Start from [Prefill · 09 · active waves](../09-active-waves/README.md). The [input contract](../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 65 times. It has 130 tokens and 260 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Send the last rows to one list

Repeat the two tokens 65 times. Expert 0 has 130 rows, leaving two after the two full down tiles. Each other expert has 65 rows, leaving one. The short down list holds `[(0,128,2),(1,194,1),(2,259,1)]`.

![Four main down tiles write full groups while three short descriptors write rows 128 to 129, 194 and 259](../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/10-down-tails/tails.svg)

The gate list has four entries. The main down list now has four, and the short list has three. The four-counter array holds `[4,260,4,3]` in main down, valid rows, gate and short down order. A single sorted row prefix is enough for all three lists.

```python
dtail = _tail_rows(size, BM)
num_tiles = fx.ceildiv(size - dtail, BM)
ng = fx.ceildiv(size, GATE_M)
if dtail > 0:
    short_down[down_light, 0] = expert
    short_down[down_light, 1] = start + size - dtail
    short_down[down_light, 2] = dtail
```

`_tail_rows` returns the remainder when it fits into a 32-row tile. Otherwise it returns zero. With 98 rows, the last 34 stay on the 64-row path. With 64 rows there is no remainder. In either case only the main list receives a descriptor for the final tile.

## Reuse the cooperative kernel

```python
BM = TAIL_ROWS if TAIL else _projection_rows(PAIR)
```

Each 32-row workgroup still has four waves. A wave accumulates 16 rows by 32 columns. Every thread loads one activation chunk instead of two. The 64-column weight plane stays intact. The new LDS footprint is `(32 + 64) × 72 × 2 = 13,824` bytes. The regular down workgroup still uses 18,432 bytes.

The last short tile starts at row 259. Lane 0 of the first wave gathers the first row. Channel 3 holds 2.921875. The epilogue uses `sorted_ids[259]` to restore the slot for that repeat of token 0. All three projection launches finish before slot reduction.

## Check the launch and result

The four prefixes use separate integer counters. For the 260-route fixture, clear and index each use one block. Counting and scattering use three blocks each. Six groups build palettes. Gate reserves 20 groups with 16 live. Main down reserves 28 with 16 live. Short down uses all 12 groups. The three projection grids use 128 threads per block and the reduction grid is `(2,130)`.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `prefill-4097-8192-p50` (8,027 tokens), the median went from **20,434.9 to 20,133.7 µs** against [Prefill · 09 · active waves](../09-active-waves/README.md), a 1.015× speedup. The gain across the 5 declared inputs ranged from 1.015× to 1.029×. The closest paired result was 30/40 wins.

The short kernel used 152 VGPRs against 208 for regular down. At 8,027 tokens the down instruction count was 376.35 million plus 31.26 million, against 412.21 million previously. Fetch traffic increased. A different attempt using a wave-private 32-row tail missed one comparison and remains in the experiment archive.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../experiments/nvfp4-moe-rdna3/results/p10final.json) · [Reproduce](../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `last_rows`. Return the length of the last incomplete tile from `count` and `span`. Check counts 64, 65 and 98. The caller applies the 32-row cutoff.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/10-down-tails/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/10-down-tails/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why is one short descriptor per expert enough?</summary>

The preceding 64-row tiles are all full. At most one final group remains. Groups of 33–63 rows stay in a single main tile. A group of 1–32 rows fits one short tile.

</details>

[NVFP4 W4A16 matmul](../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Prefill · 09 · active waves](../09-active-waves/README.md) · [Parent · Prefill](../README.md) · [Next · Integrated dispatch](../../11-integrated-dispatch/README.md)
