# Direct B registers versus B staged through LDS

On Radeon 8060S (`gfx1151`), lessons 06 and 07 benefit from direct B on the two small repacked cases. The largest case slightly favors LDS. Lessons 03–05 use checkpoint-native weights. With the tested geometry, each WMMA consumer reads and decodes its own B fragment, and the cost rises on the largest case. These matched-schedule comparisons use synthetic weights and scales with fixed launch settings for each pair.

The benchmark toggles only `right_in_registers` within each row. Both small shapes use one wave per group, a 16×32 output tile, and A in registers. The large shape uses a 128×128 tile, four waves, and A in LDS. All use K32 stages, a single K split, and one LDS buffer. Preparation for repacked weights runs before the measured forwards. Each row uses three activation seeds and seven shuffled batches of three single-GEMM graph replays per seed. Variants agree bit for bit at the same launch settings and pass reference, output guard, and changed-input replay checks. [Raw timing samples](right-in-registers-gfx1151.json.gz)

| Lesson | (M, N, K) | Shared bytes, LDS B → direct B | LDS B µs | Direct B µs | Paired Δ |
| --- | --- | ---: | ---: | ---: | ---: |
| 03 | (4, 128, 256) | 2,048 → 0 | 6.36 | 6.83 | +6.9% |
| 04 | (4, 128, 256) | 2,048 → 0 | 6.63 | 6.96 | +6.1% |
| 05 | (4, 128, 256) | 2,560 → 0 | 6.53 | 7.03 | +7.8% |
| 06 | (4, 128, 256) | 2,560 → 0 | 7.15 | 6.60 | -8.2% |
| 07 | (4, 128, 256) | 2,560 → 0 | 7.19 | 6.53 | -9.4% |
| 03 | (16, 256, 1024) | 2,048 → 0 | 12.92 | 14.45 | +11.9% |
| 04 | (16, 256, 1024) | 2,048 → 0 | 12.97 | 14.48 | +11.8% |
| 05 | (16, 256, 1024) | 2,560 → 0 | 12.77 | 14.16 | +11.1% |
| 06 | (16, 256, 1024) | 2,560 → 0 | 15.27 | 13.07 | -14.1% |
| 07 | (16, 256, 1024) | 2,560 → 0 | 14.85 | 12.51 | -15.7% |
| 03 | (128, 5120, 8192) | 18,432 → 10,240 | 805.79 | 1971.98 | +142.9% |
| 04 | (128, 5120, 8192) | 18,432 → 10,240 | 814.75 | 1971.63 | +143.4% |
| 05 | (128, 5120, 8192) | 20,480 → 10,240 | 697.29 | 1965.49 | +180.7% |
| 06 | (128, 5120, 8192) | 20,480 → 10,240 | 299.02 | 307.66 | +2.8% |
| 07 | (128, 5120, 8192) | 20,480 → 10,240 | 299.14 | 307.40 | +2.8% |

```bash
pixi run --locked python experiments/mxfp4-w4a16-optimization/benchmark_right_in_registers.py
```
