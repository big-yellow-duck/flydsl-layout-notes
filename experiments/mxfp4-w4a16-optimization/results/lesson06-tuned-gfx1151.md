# Tuning lesson 06 with repacked weights on gfx1151

Each row times the same lesson 06 kernel with two schedules. **Inherited** uses the lesson 05 selection for that shape. **Selected** uses the schedule chosen on repacked weights. The forward columns reuse one prepared copy. The full-graph columns include both weight and scale repacking on every replay. Both full graphs start with the same checkpoint bytes and end with BF16 output.

| Projection | M | Selected tile M×N×K | LDS mode | Inherited forward (ms) | Selected forward (ms) | Forward speedup | Inherited full (ms) | Selected full (ms) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 16×64×32 | `padding` | 0.278 | 0.276 | 1.007× | 2.406 | 2.405 |
| Down | 16 | 16×128×64 | `padding_swizzle` | 0.669 | 0.313 | 2.133× | 2.713 | 2.385 |
| Down | 32 | 32×128×32 | `padding` | 0.367 | 0.356 | 1.034× | 2.515 | 2.521 |
| Down | 64 | 64×64×32 | `padding_swizzle` | 0.547 | 0.356 | 1.537× | 2.433 | 2.232 |
| Down | 128 | 128×128×32 | `padding_swizzle` | 1.167 | 0.648 | 1.803× | 3.045 | 2.511 |
| Down | 256 | 256×128×64 | `padding` | 1.187 | 1.119 | 1.060× | 3.061 | 3.044 |
| Down | 512 | 256×128×64 | `padding` | 2.469 | 2.443 | 1.011× | 4.251 | 4.249 |
| Down | 513 | 128×128×32 | `padding_swizzle` | 3.727 | 3.479 | 1.071× | 5.363 | 5.110 |
| Down | 768 | 256×128×32 | `padding_swizzle` | 3.849 | 3.842 | 1.002× | 5.535 | 5.532 |
| Down | 1,024 | 256×128×64 | `padding` | 5.036 | 5.059 | 0.995× | 6.739 | 6.733 |
| Down | 2,048 | 256×128×64 | `padding` | 10.485 | 10.461 | 1.002× | 12.075 | 11.932 |
| Gate/up | 1 | 16×256×16 | `padding` | 0.609 | 0.479 | 1.273× | 6.780 | 6.603 |
| Gate/up | 16 | 16×256×16 | `padding` | 0.528 | 0.427 | 1.237× | 6.713 | 6.626 |
| Gate/up | 32 | 32×64×64 | `padding` | 0.588 | 0.590 | 0.997× | 6.857 | 6.890 |
| Gate/up | 64 | 64×256×16 | `padding_swizzle` | 1.126 | 0.674 | 1.672× | 7.540 | 7.134 |
| Gate/up | 128 | 128×128×32 | `padding_swizzle` | 1.866 | 1.304 | 1.430× | 8.217 | 7.783 |
| Gate/up | 256 | 256×128×64 | `padding` | 2.562 | 2.520 | 1.017× | 8.783 | 8.791 |
| Gate/up | 512 | 256×128×64 | `padding` | 5.215 | 5.218 | 0.999× | 11.677 | 11.551 |
| Gate/up | 513 | 128×128×32 | `padding_swizzle` | 9.166 | 7.086 | 1.294× | 15.203 | 13.174 |
| Gate/up | 768 | 256×128×64 | `padding` | 7.760 | 7.805 | 0.994× | 14.428 | 14.429 |
| Gate/up | 1,024 | 256×128×64 | `padding_swizzle` | 10.615 | 10.356 | 1.025× | 17.244 | 17.001 |
| Gate/up | 2,048 | 256×128×64 | `padding_swizzle` | 21.941 | 21.778 | 1.008× | 27.236 | 27.234 |

The selected layout was `padding` on 12 shapes and `padding_swizzle` on 10. The tuner changed 13 of the 22 inherited schedules. Down at M=16 gained the most in held-out forward timing (2.13×).

## Method

The sweep timed 537 legal configurations on the 22 previously studied Quark layer-zero down and gate/up shapes. It reused the lesson 05 candidate geometries and also tried K stages 32, 64 and 128 at the inherited geometry with each of the three LDS modes. Down has `(N,K)=(5120,17408)` and gate/up has `(34816,5120)`. All timings came from the same Radeon 8060S, FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385.

The screen used five shuffled batches on activation seed 6101. A second activation (6102) compared the top three and the inherited schedule over nine batches. Selections within 1% of the inherited schedule kept that schedule. For each of three held-out activation seeds (6111–6113), seven shuffled batches compared both timing boundaries. Each batch averaged two warmed graph replays with one forward per replay and GPU events inside the graph. The table reports the median of the three seed medians. When both configurations are identical the two independently timed graphs can still have slightly different medians.

The capture checks compare against independently decoded weights and an FP32 matmul rounded to BF16, check the output guard, and repeat after changing weights or scales. For prepared forwards these perturbations target the prepared tensors. For full graphs they target the checkpoint bytes. The dispatch lookup matches the exact shape and tested device class. [Tuner](../tune_lesson06_repack.py) · [Raw selection and held-out samples](lesson06-tuned-gfx1151.json) · [Selected configurations](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/06-repacked-weights/tuned-gfx1151.json)

## Reproduce

```bash
exp=experiments/mxfp4-w4a16-optimization
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/06-repacked-weights
pixi run --locked python "$exp/tune_lesson06_repack.py" --weights "$weights" \
  --output "$exp/results/lesson06-tuned-gfx1151.json" --dispatch-output "$lesson/tuned-gfx1151.json"
```
