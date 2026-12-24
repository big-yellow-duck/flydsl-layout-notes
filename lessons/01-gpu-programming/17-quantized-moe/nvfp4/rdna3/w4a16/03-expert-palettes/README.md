# 03 · Share gate/up loads before the expert lookup

Lanes 3 and 19 need the same gate/up column. Let each fetch half of a K128 weight window and exchange packed words before the lookup. Both lanes read all eight scale keys. Once an expert's multiplier is known, all eight scaled magnitudes for that byte can be rounded to BF16 once and reused across output tiles.

Start from [02 · wide loads](../02-wide-loads/README.md). The [input contract](../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w1`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `s1`, `s2` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w1[2,3,81] = 0x20`, up uses `w1[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both global multipliers are 0.5. The two weights are 0.5 and 2.

## Turn a scale into a lookup row

`table[2E,256,4]` stores int32 words with strides `[1024,4,1]`. Each projection has E banks. A 16-byte record stores the eight low bytes followed by the eight high bytes of eight BF16 magnitudes. All lanes preparing a bank use its expert's FP32 multiplier.

![Two projections have three banks each, with the magnitudes for scale byte 56 shown below](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/03-expert-palettes/banks.svg)

Workgroup 2 prepares the gate/up bank of expert 2. Thread 56 decodes key `0x38` and combines 1.0 with 0.5. Its record starts at word `2 × 1024 + 56 × 4 = 2272`. Down needs bank 5, since the second projection can have a different multiplier.

```python
bank = _palette_bank(expert, fx.block_idx.x // E, E)
dest = fx.slice(rows, (0, 0, None, bank, key, 0))
fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)
```

## Read the scaled weight

For gate/up at block 1, the K128 window spans bytes 64–127. Lane 3 reads the first 32 bytes and lane 19 reads the last 32. Both read the same eight scale keys for groups 8–15.

```python
window = block * 2 + lane // MMA
partner = fx.shuffle_xor(words[i], MMA, WAVE)
joined[i] = (lane < MMA).select(words[i], partner)
joined[i + STEPS] = (lane < MMA).select(partner, words[i])
```

The XOR mask 16 pairs lanes 3 and 19. Each assembles the same 16 packed words. Group 10 is at step 2 of this window, so both lanes find byte 81 in the half supplied by lane 3. Down keeps its private K32 loads. When H is indivisible by 128 or I by 32, the affected projection falls back to a private K16 group.

Both lanes use the same key for group 10. In `_decode_word` the three low bits of each nibble index the low and high byte arrays with `_permute`. XOR the sign into the high byte, then interleave the two bytes. Code 2 selects 0.5, code 6 selects 2, and the negative down code `0xC` flips the sign of magnitude 1. Feed the decoded rows to WMMA and store the activation at `[3,3]`.

## Check the launch and result

A single workgroup of 256 threads sorts the four routes by expert. Three 16-row tiles and 16 output-column tiles give 48 one-wave workgroups per projection. The reducer uses a `(2,2)` grid of 128 threads. Palette preparation uses six groups of 256 threads.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

On `decode-m64-p50` (64 tokens), median latency fell from **4,391.5 to 3,423.1 µs** compared with lesson 02. Across the 12 inputs the speedup ranged from 1.058–1.345×. The closest case had 12/12 paired wins.

Compared with the [previous version of this lesson](../../../../../../../experiments/nvfp4-moe-rdna3/results/palette.csv), the median latency reduction across the 12 cases was **17.7%**. The 64-token case went from 3,999.4 to 3,423.1 µs. The previous version already used the palette. The difference here comes from how the kernel fetches packed weights.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../experiments/nvfp4-moe-rdna3/results/lessonsA.json) · [Reproduce](../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `bank_index`. Combine `plane`, `experts` and `expert` into one bank index. Check expert 2 at three experts, first in plane 0 and then in plane 1. The expected banks are 2 and 5.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/03-expert-palettes/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/03-expert-palettes/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why does the table store high bytes separately?</summary>

A byte permutation selects among eight bytes from two words. One lookup gathers low bytes, another gathers high bytes. The sign can then be applied to the high bytes before the BF16 pairs are assembled.

</details>

[NVFP4 dequantization lookup](../../../../../14-quantized-matmul/nvfp4/rdna3/format/07-dequant-lookup/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · 02 · wide loads](../02-wide-loads/README.md) · [Parent · W4A16](../README.md) · [Next · 04 · half wave loads](../04-half-wave-loads/README.md)
