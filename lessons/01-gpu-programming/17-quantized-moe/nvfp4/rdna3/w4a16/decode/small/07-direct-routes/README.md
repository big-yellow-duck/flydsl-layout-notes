# 07 · Address a route directly

At one token every selected expert usually has one row. Sending four rows through each dot product can repeat the same arithmetic four times. Give a workgroup a single original route and remove the sort.

Start from [Decode · Small · 06 · live palettes](../06-live-palettes/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Derive the bank from the route count

In the two-token trace the flat IDs are `[2,0,0,1]`. A workgroup reads one of those IDs directly. Route 0 needs `x[0]` and expert 2. Route 2 needs `x[1]` and expert 0. The two visits to expert 0 are separate jobs.

![Route and expert indexing select different banks when there are fewer routes than experts](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/07-direct-routes/routes.svg)

A palette still needs a unique writer. Use `min(R,E)` banks in each plane. With four routes and three experts, bank 2 belongs to expert 2. Keep just token 0 and the same expert moves to bank 0 because there are only two routes.

```python
bank = _bank(route, expert, R, E)
```

When `R < E` the palette kernel follows the ID in its own route slot. Two slots selecting the same expert get identical data in different banks. When `R ≥ E` the palette kernel uses one writer per expert. A projection ignores invalid IDs. The final sum masks invalid slots.

## Follow the address through both dots

```python
route = fx.block_idx.x // fx.ceildiv(N, COLS)
```

The gate wave splits K into power-of-two subgroups as before. Only one partial sum per output is needed for each of gate and up. The activation for this route goes to `activated[0,3]`, then down reads row 0 and writes `parts[0,5]`. Both intermediate arrays use route order.

## Check the launch and result

For the two-token case six 256-thread workgroups build the palettes. Each projection has four K64 chunks, so four lanes cooperate on one column and a wave handles eight columns. The grid has `4 × 32 = 128` one-wave groups per projection. Four 128-thread groups reduce the two output rows.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `decode-m1-p50` (1 tokens), the median went from **85.0 to 77.1 µs** against [Decode · Small · 06 · live palettes](../06-live-palettes/README.md), a 1.102× speedup. The gain across the 6 declared inputs ranged from 1.023× to 1.102×. The closest paired result was 24/24 wins.

At one token gate/up dropped from 224 to 104 VGPRs per thread and from 4.39 to 2.78 million instructions. On a separate four-token answer trace with 24 active experts this version took about 220 µs against 213 µs with sorting. That case motivates the next lesson.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/d7tiny.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `bank_row`. Choose the bank for the current plane. Test the same expert with four routes and with two.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/07-direct-routes/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/07-direct-routes/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>What happens when token 0 and token 1 both select expert 0?</summary>

Their projections are independent, so they read the same weight rows twice. A sorted tile can reuse the weight decode across both tokens. This tradeoff shows up sooner on concentrated routes.

</details>

[Compare the sorted worklist](../../../../../../../15-bf16-moe/expert-ownership/08-counted-decode/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Decode · Small · 06 · live palettes](../06-live-palettes/README.md) · [Parent · Small decode](../README.md) · [Next · Decode · Small · 08 · column strips](../08-column-strips/README.md)
