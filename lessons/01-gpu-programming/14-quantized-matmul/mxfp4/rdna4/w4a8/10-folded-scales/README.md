# 10 · Fold K32 scales into E5M2 operands

Lesson 09 scales each FP32 K32 partial separately. Here a preparation pass finds a common power of two for each output channel. With block scale bytes 117 and 125, the reference byte is `125 − 13 = 112`. The relative exponents are 5 and 13. For FP4 magnitude 0.5 the table returns exact E5M2 values 16 and 4096. The WMMA sums through K, and the epilogue multiplies by `2^(112−127)` before BF16 rounding. Each block retains its own scale.

The prepared table holds eight bytes for each relative shift from −15 through +13 (232 bytes). Each lane loads its two magnitude words and applies the split-nibble decode from 08. Preparation checks the whole weight tensor. If a relative exponent falls outside the exact range or a scale byte is 255, the same GEMM takes the grouped E4M3 path.

![Distinct block shifts and the common channel factor](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/10-folded-scales/layout.svg)

On the folded B-through-LDS path, adjacent channels also have adjacent scale bytes. Each lane uses the packed-word load width from lesson 07 to fetch one scale byte per word, preserving each channel’s K32 scale.

The host prepares the scale representation once. Each later call reuses it.

```python
weights = prepare_lane_weights(packed, scales)
assert weights.folded  # For the two-block example above
out = matmul_mxfp4_lanes(a, weights)
```

With the original scalar staging loads at fixed lesson 06 geometry on the R9700, hot gate/up M=256 measured 741.4 → 581.1 µs from lesson 09 to 10. Down M=64 measured 124.1 → 108.1 µs. [Matched forward timings](../results/feed-steps.md)

## Practice

For TODO 1, fill `base` to derive one reference byte per channel from its largest scale, clamping the minimum to 1. The identity fixture exercises normal and subnormal folded values, a wide exponent span, and a NaN scale.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/10-folded-scales
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

For scale byte 117, what value does the example restore for FP4 code 1?

<details><summary>Answer</summary>

16 × 2⁻¹⁵ = 2⁻¹¹, exactly 0.5 × 2⁻¹⁰.

</details>

[Previous](../09-fragment-lds/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../11-register-magnitudes/README.md)
