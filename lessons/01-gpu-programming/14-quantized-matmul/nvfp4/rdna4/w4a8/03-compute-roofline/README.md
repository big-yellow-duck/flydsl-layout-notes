# 03 · Measure the cost of K16 arithmetic

The [large-M sweep](../01-fused-matmul/results/large/README.md) reached about 145 TFLOP/s on down projection. How much arithmetic can a wave sustain when the inputs already live in registers? Keep the FP8 WMMA shape fixed and vary the two operations specific to NVFP4.

![Four matched K16 loops with and without lookup and scaling](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/03-compute-roofline/trace.svg)

## Follow output [0,0,0]

The exercise launches one block of 128 threads. Each of four waves writes its own FP32 [64,16] tile. Each wave loads the same contiguous FP8 A[64,16]. Row 0 is all ones. A lane loads four K8 activation fragments and one 16-byte seed from an int32 [32,4] tensor. Lane 0 supplies K0–7 and lane 16 supplies K8–15 of the first channel. The seed supplies a packed word, two already decoded FP8 words and the scale byte.

| K16 step | Packed word | FP8 B | Scale | Partial | Scaled contribution |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | `0x22222222` | 1 | 1 | 16 | 16 |
| 1 | `0x33333333` | 1.5 | 1.5 | 24 | 36 |

The loop toggles bits in registers using a runtime mask from the seed. The [LUT](../../format/08-dequant-lookup/README.md) and predecoded modes therefore supply identical B values. Without scaling, WMMA accumulates directly into the output fragment and produces 40. With scaling, start each partial at zero, then update the running sum.

```python
partial.fill(0)
fx.gemm(atom, partial, left, right, partial)
total[slot] = _update(total[slot], partial[slot], scale)
```

Each lane owns 32 FP32 outputs. The first output becomes 16 + 24 × 1.5 = **52**. The tensor multiplier is one.

## Read the probe

[measure.py](measure.py) repeats 512 steps on 8,192 waves. Run `pixi run --locked python lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/03-compute-roofline/measure.py`. The [R9700 results](results/compute.csv) use 25 HIP event samples after ten warmups. Count 2 × 64 × 16 × 16 useful FLOPs per step per wave. The timed launch includes seed and A loads and a final store. It excludes per-step global weight loads, LDS traffic and the production epilogue.

The assembly check requires two byte permutes per four WMMA instructions in decode modes and one FP8 scale conversion per four in scaled modes. Check these ratios because compiler unrolling can move constant work outside the loop. The combined loop used 90 VGPRs and no spills. Scaling had the larger measured cost. Different tile shapes and compiler schedules can exceed this empirical reference, so it does not impose a hardware limit.

## Practice

Complete TODO 1 in [practice.py](practice.py). Compute `updated` using the supplied `_fma` helper with the current partial, scale and prior total. The checker covers every element in all four modes. Compare your result with [solution.py](solution.py). Run both from the repository root.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/03-compute-roofline
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

What happens if only the second scale becomes 0.5?

<details><summary>Answer</summary>

The partials stay 16 and 24. The scaled total becomes 28 and the unscaled total stays 40.

</details>

[Previous](../02-packed-dot-gemv/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../04-column-scaling/README.md)
