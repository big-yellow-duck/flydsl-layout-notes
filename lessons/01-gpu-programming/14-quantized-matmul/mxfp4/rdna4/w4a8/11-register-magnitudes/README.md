# 11 · Build E5M2 magnitudes in registers

The folded decoder needs eight E5M2 magnitude bytes for each relative exponent. Lesson 10 loads them from a table. Here `magnitude_words` constructs the two words in registers. Adding one exponent step increments bit 2 of every normal E5M2 byte. For shift +1, the word for magnitudes 2, 3, 4 and 6 changes from `0x46444240` to `0x4a484644`.

The low word temporarily gives the zero magnitude a nonzero encoding so a negative shift cannot borrow into the next byte. The kernel clears that byte after addition. Shifts −14 and −15 use explicit subnormal encodings. Preparation records whether all shifts permit the normal-only arithmetic. The folding eligibility test, group scales, panel addresses and fallback are the same as in 10.

Across ten shapes on two R9700s, the earlier matched decoder sweep measured 0.93% lower geometric-mean latency with arithmetic. Hot down M=1 favored the table on GPU 0 (33.5 vs 37.1 µs). The decoders returned bit-identical BF16 outputs on the measured inputs. [Decoder measurements](../results/folded-decoder-r9700.json)

![Four E5M2 bytes before and after an exponent increment](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/11-register-magnitudes/layout.svg)

For shift +1, the high magnitude word can be checked with ordinary integer arithmetic.

```python
high = 0x46444240
assert high + 0x04040404 == 0x4a484644
```

With the original scalar staging loads at fixed lesson 06 geometry on the R9700, hot gate/up M=256 measured 581.1 → 606.6 µs from lesson 10 to 11. Down M=64 measured 108.1 → 110.4 µs. [Matched forward timings](../results/feed-steps.md)

## Practice

For TODO 1, fill `offset` to form the packed 32-bit adjustment for the supplied shift. The first checkpoint is `_magnitude_offset(2) == 0x08080808`. The GPU identity fixture also reaches the two subnormal shifts and the grouped fallback.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/11-register-magnitudes
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

Why does the low word need a final mask?

<details><summary>Answer</summary>

A true zero has no exponent to adjust. Clearing byte zero restores its exact encoding.

</details>

[Previous](../10-folded-scales/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../12-panel-waves/README.md)
