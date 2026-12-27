# 02 · Expand four bytes together

[Lesson 01](../01-register-decode/README.md) widens one code at a time. Can we form BF16 pairs using integer operations on a packed 32-bit register? The exponent bias difference is 120 between E4M3FN and BF16. That lets the normal case use one addition across four bytes. An eight-entry lookup repairs zero and the subnormals.

## Read B in checkpoint order

Keep A at `(17, 64)` BF16, B at `(64, 64)` E4M3FN and the FP32 scale at 0.5. Both inputs have strides `(64, 1)` in their own elements. Use the same `(4, 2, 1)` grid and one wave per block. In block `(0, 0)`, lanes 1 and 17 read 16 bytes starting at B offset 64. The first four bytes occupy a little-endian word `0x4342C03C`.

![Four checkpoint bytes become two register pairs](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/02-packed-decode/pairs.svg)

Trace the first column from top to bottom. The high byte of BF16 1.5 is `0x3F`. Its low byte is `0xC0`. The first pair places the earlier K position in the low halfword, giving `0xC0003FC0`.

## Construct the bytes

For each normal code the low four bits shift left by four to become the high nibble of the low BF16 byte. The upper three magnitude bits move into the high byte. Adding `0x3C` there contributes `120 << 7` to the full BF16 word. Even the largest three-bit value, 7, gives only 67 after adding 60. No carry reaches the next byte. The sign already occupies the right bit of the source byte.

```python
normal_hi = ((word >> 4) & 0x07070707) + 0x3C3C3C3C
```

The normal rule would turn zero into a nonzero value. Look at the first eight magnitudes. Only these require corrections for a missing implicit leading bit.

| Magnitude | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Desired BF16 hex | 0000 | 3B00 | 3B80 | 3BC0 | 3C00 | 3C20 | 3C40 | 3C60 |
| High correction, complemented | C3 | F8 | F8 | F8 | FF | FF | FF | FF |
| Low correction, complemented | FF | EF | 5F | 0F | BF | 8F | DF | EF |

Each correction is the complement of the XOR between the normal rule and the desired byte. [AMD's byte permute instruction](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf) can pick one of eight table bytes in two registers. Selectors 8 through 12 have special meanings. Add the value of bit 3 to each magnitude so 8 through 15 become 16 through 23. All normal selectors are now at least 16 and yield `FF`, which becomes a zero correction after complementing. The largest sum is 135.

For magnitude 1 the normal rule gives `3C10`. The complemented table bytes `F8 EF` turn into `07 10`. XOR gives `3B00`, exactly 2⁻⁹. Magnitude 127 needs a further repair. Adding one sets bit 7 in precisely these bytes. Subtracting `0x04` from this marker gives `0x7C`, which forces the high magnitude byte to `0x7F`. The nonzero fraction makes the result a NaN.

## Feed WMMA

Two final permutations interleave the high and low bytes. Four words fill each 16-value B fragment. The kernel unrolls four K16 steps when K is divisible by 64 so the compiler can schedule independent loads and conversions together. The unroll changes the instruction schedule. The per-step fragment still spans K16. The FP32 sum for row 0, column 1 is 5 and the BF16 store is **2.5**.

## Measure the change

On the Radeon 8060S, the same QKV projection at M = 1, N = 14,336 and K = 5,120 fell from 1,165 µs to 635 µs. Across the 27 primary cases the paired median speedup ranged from 1.24× to 2.90×. The [ablation](../../../../../../../experiments/fp8-w8a16-rdna3/README.md) explains why both changes travel together. At M = 1 the packed QKV decoder with just one K16 step was slower than the scalar baseline in that screen. Four steps helped hide the extra dependencies. Eight increased the work in flight and lost on several shapes.

## Practice

Complete [practice.py](practice.py) and check [solution.py](solution.py). The scaffold supplies the lookup constants, final permutations, WMMA and store.

1. Set `idx` using `mag` and the packed bit-3 mask. Preserve selectors 0 through 7 and bypass selectors 8 through 12.
2. Set `normal_hi` using the three upper magnitude bits and the repeated bias adjustment.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/02-packed-decode
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

Run both commands from the repository root. Check the full matrix, both guard rows and all finite codes. The [timing report](../results/README.md) compares the combined optimization with the first kernel. The [isolated experiments](../../../../../../../experiments/fp8-w8a16-rdna3/README.md) include one-step and eight-step alternatives.

**Revision.** Why can the packed selector addition use one ordinary integer add?

<details><summary>Answer</summary>

The sign has already been cleared. Every byte can reach at most 127 + 8, so no byte can carry into its neighbor.

</details>

[Previous · Register decode](../01-register-decode/README.md) · [Next · Dispatch](../03-dispatch/README.md) · [FP8 W8A16](../README.md)
