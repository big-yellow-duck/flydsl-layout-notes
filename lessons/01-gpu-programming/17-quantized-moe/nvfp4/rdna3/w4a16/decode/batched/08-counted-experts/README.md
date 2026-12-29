# 08 · Choose the instruction path from live counts

Two experts in the same captured call can have very different row counts. Keep the four-row dots for one to four rows and run a 16-row WMMA path for larger counts. Classify each expert once per replay.

Start from [Decode · Batched · 07 · buffer down](../07-buffer-down/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 3 times. It has 6 tokens and 12 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Split descriptors, keep one row space

The repeated trace gives counts `[6,3,3]`. The compact order groups expert 0 in rows 0–5, expert 1 in 6–8 and expert 2 in 9–11. Inside one expert the order can vary. Rows for expert 2 all come from repeats of token 0, so `activated[9,3]` is 2.921875 in any order.

![Three experts share a compact activation and choose different tile lists based on counts](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/08-counted-experts/lists.svg)

```python
small = _dot_rows(size)
count = fx.ceildiv(size - small, BM)
inclusive = _pack_counts(size, count, fx.ceildiv(small, DOT_ROWS))
```

`_dot_rows` returns the whole count or zero. Its test uses bitwise `&` for the device predicates. The scan packs a row prefix, a WMMA tile prefix and a dot tile prefix. The result `total = [1,12,2]` describes one WMMA tile, twelve valid rows and two dot tiles. `tiles[0] = (0,0,6)` and `light[:2] = [(1,6,3),(2,9,3)]`. No expert appears in both lists.

## Keep the graph fixed

The grids reserve space for each list. A workgroup reads its own list's live count on the GPU. Unused workgroups return early. A large expert gets `ceil(rows / 16)` WMMA tiles for each column panel. Each short expert gets a single dot tile per panel. Every workgroup retains its own fixed wave layout.

With more than 1,024 routes or at least 1,024 experts, separate clear, histogram, prefix and scatter kernels replace the short-call scan. The prefix kernel uses the same predicate. Changing IDs after graph capture can move work in either direction.

## Check the launch and result

The six-token fixture uses one 32-thread scheduler and six palette groups. Each WMMA projection reserves `3 × 16` waves with 16 live. Each dot projection reserves `3 × 32` waves with 64 live. The reducer grid is `(2,6)` with 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `mixed-129-512-p50` (316 tokens), the median went from **3,605.2 to 2,890.5 µs** against [Decode · Batched · 07 · buffer down](../07-buffer-down/README.md), a 1.247× speedup. The gain across the 6 declared inputs ranged from 1.062× to 1.247×. The closest paired result was 24/24 wins.

At 316 tokens gate/up issued 85.13 million instructions on WMMA plus 57.31 million on dots, down from 468.79 million with all four-row dots. The split also passed every comparison against common lesson 04. At 64 tokens the two extra projection grids still cost too much.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/m8.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `use_dot`. Use `rows` and `DOT_LIMIT` to select a live short expert. Check 0, 4 and 5. A zero count must produce no descriptor.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/08-counted-experts/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/batched/08-counted-experts/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Does the rule send the tail of a 17-row expert to the dot list?</summary>

No. The decision uses the count before tiling. The expert gets two WMMA tiles with 16 rows and one row. Classifying the remainder separately would require another policy.

</details>

[Runtime expert counts](../../../../../../../15-bf16-moe/expert-ownership/08-counted-decode/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Decode · Batched · 07 · buffer down](../07-buffer-down/README.md) · [Parent · Batched decode](../README.md) · [Next · Decode · Batched · 09 · common down](../09-common-down/README.md)
