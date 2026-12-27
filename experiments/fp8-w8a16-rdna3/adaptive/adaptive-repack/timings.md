# Adaptive repack measurements

The cells give the median paired time of lesson 03 divided by the adaptive time. Bold values pass the [win rule](README.md#benchmark). Each column links to the raw timings in microseconds.

## Lesson cases

| M | [out](../results/once/out-test.json) | [qkv](../results/once/qkv-test.json) | [qkvz](../results/once/qkvz-test.json) |
| ---: | ---: | ---: | ---: |
| 1 | **1.059×** | 1.004× | 1.006× |
| 4 | **1.062×** | 1.023× | 1.021× |
| 8 | **1.157×** | 1.017× | 1.016× |
| 12 | **1.088×** | 1.005× | 1.003× |
| 16 | **1.085×** | 1.004× | 1.002× |
| 24 | **1.116×** | 1.047× | 1.047× |
| 32 | **1.117×** | 1.042× | 1.040× |
| 48 | **1.098×** | **1.078×** | **1.099×** |
| 64 | **1.098×** | **1.084×** | **1.093×** |
| 96 | 1.042× | 1.043× | 1.049× |
| 128 | 1.041× | 1.039× | 1.002× |
| 192 | 1.036× | 1.047× | 1.043× |
| 256 | 1.036× | 1.038× | 1.036× |
| 384 | 1.036× | 1.043× | 1.042× |
| 512 | 1.032× | 1.043× | 1.044× |
| 768 | 1.037× | 1.039× | 1.041× |
| 1024 | **1.070×** | 1.039× | 1.037× |
| 2048 | 1.044× | 1.031× | 1.032× |

14 of 54 cleared the win rule. 54 had a lower median paired latency. The geometric mean speedup was 1.047×.

## Additional shapes

| M | [k](../results/once/k-test.json) | [z](../results/once/z-test.json) | [k64](../results/once/k64-test.json) | [edge](../results/once/edge-test.json) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **1.197×** | 1.012× | 1.052× | 1.042× |
| 32 | **1.061×** | **1.090×** | 1.021× | 1.060× |
| 256 | 1.052× | 1.044× | 1.039× | **1.131×** |

4 of 12 cleared the win rule. 12 had a lower median paired latency. The geometric mean speedup was 1.066×.

## Initial panel selection

The offline screen ranks each pack by its lowest speedup over lesson 03 across the primary M values for that shape family. The screen uses ratios of median times. The later eight-row screen improved the N > K choice. The tables above use fresh samples from the final rule.

| Shape family | Highest minimum | Runner-up |
| --- | --- | --- |
| N ≤ K | `32x512` at 1.026× | `nested-16x128` at 1.018× |
| N > K | `16x512` at 0.992× | `32x512` at 0.989× |
