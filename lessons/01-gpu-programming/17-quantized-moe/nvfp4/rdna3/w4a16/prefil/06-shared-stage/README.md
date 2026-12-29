# 06 · Share a K stage across four waves

One wave can reuse decoded weights across two row bands. A workgroup can reuse them across waves. Stage a 64-by-64 tile of activations and one tile per weight plane in local data share (LDS).

Start from [Prefill · 05 · row reuse](../05-row-reuse/README.md). The [input contract](../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`. The second exact test repeats both tokens 35 times. It has 70 tokens and 140 routes.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Assign a piece of each row to a thread

The repeated example has counts `[70,35,35]`. Expert 2 starts at compact row 105. A workgroup of 128 threads has four waves in a 2 × 2 arrangement. Each wave accumulates 32 rows by 32 columns in each plane.

![Four waves share a staged activation tile and two decoded weight planes](../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/06-shared-stage/stage.svg)

A stage has four K16 chunks per row. Thread 14 has chunk 2. Dividing by four gives row 3. The second loading iteration advances by `128 // 4 = 32` rows.

```python
row = _row_in_stage(tid, j, NT, STEPS)
dest = fx.slice(sa_tiles, (0, None, row, chunk))
fx.copy(vector, fx.slice(a_dst, (None, j)), dest)
```

For stage block 2, thread 14 supplies K group `2 × 4 + 2 = 10`. This includes K index 163. The first load comes from sorted position 108 and the second clamps local row 35 to 34. The first B load covers column 3. The two wave rows can read the same decoded weight.

## Avoid overwriting a live stage

```python
for block in range(fx.ceildiv(K, BK) - 1):
    sync()
    stage_values()
    sync()
    fetch(groups, scale_rows, block + 1)
    compute()
    lookup(expert)
```

The first barrier protects readers of the previous stage. The second makes the new LDS data visible to all four waves. They cover workgroup memory. The next global fetch targets private registers and can start while the current stage is still in use. The last stage drains without another fetch.

The physical pitch is 72 BF16 elements for 64 logical elements. Gate/up allocates `(64 + 2 × 64) × 72 × 2 = 27,648` bytes. Down needs 18,432 bytes. The epilogue masks padded rows and columns.

## Check the launch and result

For 140 routes one scheduling block and six palette blocks prepare four live row tiles, two for expert 0 and one for each remaining expert. Each projection reserves five row tiles times four panels. Sixteen of the 20 workgroups are live. The final grid is `(2,70)`. All projection and reduction groups have 128 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `prefill-4097-8192-p50` (8,027 tokens), the median went from **25,870.2 to 21,978.7 µs** against [Prefill · 05 · row reuse](../05-row-reuse/README.md), a 1.177× speedup. The gain across the 5 declared inputs ranged from 1.104× to 1.204×. The closest paired result was 14/14 wins.

The profiler counted 325.02 million vector ALU instructions for gate/up and 251.62 million for down. The wave-private version issued 918.55 and 558.59 million. The larger block also consumed 248 gate VGPRs. This trade pays off most clearly on the long prompts.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../experiments/nvfp4-moe-rdna3/results/p6.json) · [Reproduce](../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `stage_row`. Use integer division of the thread number by the number of chunks and add the row stride for the loading iteration. Thread 14 should cover rows 3 and 35.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/06-shared-stage/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/06-shared-stage/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Can the two waves responsible for the last 32 rows exit early if those rows are empty?</summary>

They still own pieces of the shared operands. All waves must participate in the loading phase and the workgroup barriers. An inactive wave could conditionally skip only the private arithmetic.

</details>

[NVFP4 W4A16 matmul](../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Prefill · 05 · row reuse](../05-row-reuse/README.md) · [Parent · Prefill](../README.md) · [Next · Prefill · 07 · buffer stage](../07-buffer-stage/README.md)
