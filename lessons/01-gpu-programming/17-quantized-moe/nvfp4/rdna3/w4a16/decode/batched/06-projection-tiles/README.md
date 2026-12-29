# 06 · Choose different row tiles for the two projections

The gate/up matrix has a long K dimension. Down has a shorter K and four times as many output columns. Use packed dots for the first projection and a 16-row WMMA for down. The two row lists must describe the same sorted activation.

Start from [Decode · 05 · packed dots](../../05-packed-dots/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 21 times. It has 42 tokens and 84 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Partition rows once

The two `[capacity,3]` lists store triples `(expert, first, rows)`. The compact activation is `[84,256]` when the two-token example is repeated 21 times. Expert counts are `[42,21,21]` and the last expert begins at row 63.

![Six four-row gate tiles and two sixteen-row down tiles cover the same 21 rows](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/06-projection-tiles/lists.svg)

For expert 2, four-row dots produce six gate tiles. The first starts at 63 and the last at 83. Down needs two 16-row tiles starting at 63 and 79. Both consume the same activation addresses. At channel 3, the first value of this expert is `activated[63,3] = 2.921875`.

## Scan three counts together

For up to 1,024 routes and fewer than 1,024 experts, one workgroup packs three non-overlapping integer fields. The low 11 bits count rows. The next 10 count down tiles. The remaining non-sign bits count gate tiles. Each tile holds at least one route. With 1,024 routes and fewer experts, at least two routes share an expert and fit in the same tile. Each list therefore has at most 1,023 tiles. Larger shapes use separate prefix counts.

```python
count = fx.ceildiv(size, BM)
inclusive = _pack_counts(size, count, fx.ceildiv(size, 4))
```

After the inclusive scan, subtract the local contribution to find the start of each list.

```python
first_row = end % 2048 - size
first_tile = end // 2048 % 1024 - count
ng = fx.ceildiv(size, 4)
base = end // 2097152 - ng
```

With 84 routes the final `total` is `[7,84,23]` in down-tile, valid-row, gate-tile order. Larger calls compute three separate prefixes. Gate/up reads `gate_tiles` and `total[2:]`. Down reads `tiles` and `total[0]` and scatters to `parts[route]`.

## Check the launch and result

For the repeated fixture, one 96-thread block schedules the 84 routes and six 256-thread blocks prepare palettes. The gate grid reserves 23 row tiles times 32 wave groups of columns. Down reserves eight row tiles times 16 groups of columns. The eighth tile returns early. The reducer grid is `(2,42)` with 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `decode-m64-p50` (64 tokens), the median went from **1,736.3 to 1,593.2 µs** against [Decode · 05 · packed dots](../../05-packed-dots/README.md), a 1.090× speedup. The gain across the 4 declared inputs ranged from 1.040× to 1.118×. The closest paired result was 20/20 wins.

Down issued 46.5 million instructions in place of 73.2 million on this trace. Gate/up retained its packed dots. The extra descriptor list costs memory and the wider down tile lost to packed dots at one token.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/d6bat.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `packed_counts`. Pack `size`, `down` and `gate` using their field positions. Check `(21,2,6)` against `12,587,029` before running the scan.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/06-projection-tiles/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/06-projection-tiles/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Do the 23 gate tiles need to be reordered into seven down tiles?</summary>

Only the descriptors differ. Both grids read and write the same contiguous rows by sorted position. Launch order makes the gate results visible to down.

</details>

[Counted GPU worklists](../../../../../../../15-bf16-moe/expert-ownership/08-counted-decode/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Decode · 05 · packed dots](../../05-packed-dots/README.md) · [Parent · Batched decode](../README.md) · [Next · Decode · Batched · 07 · buffer down](../07-buffer-down/README.md)
