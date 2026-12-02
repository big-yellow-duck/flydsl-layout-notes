# Full-block NVFP4 dequantization timings on Radeon 8060S

The flat-launch sweep covers 22 decoder configurations and a Triton streaming control on `gfx1151` with FlyDSL 0.4.1. Every K is divisible by 16. Each row uses K/2 packed bytes and K/16 E4M3FN scale bytes. All five cases use synthetic inputs, including the two shapes with Qwen down and gate dimensions. The earlier checkpoint measurements with the reciprocal tensor scale are in the [archive](../results/README.md).

GPU events timed warmed graphs from GPU-resident packed weights and scales to complete BF16 output. Each median pools 36 batches across four processes, with six replays per batch. Trace and medium use eight decodes per replay and the remaining shapes use one. Every decoder passed the full BF16 reference, sign-flip replay, and output guard checks. [Raw samples and configurations](../results/gfx1151-dequant-full-blocks.json) · [Reproduction](../results/README.md#reproduce)

## Median latency in µs per decode

Decoder labels use `weights<N>_threads<T>_fp4-<decode>_scale-<decode>_mul-<mode>_store-<mode>`. `weights` counts FP4 weights per lane and `threads` counts threads per block. For example, benchmark ID `w8_t32` becomes `weights8_threads32_fp4-lut_scale-bits_mul-fp32_store-wide`. It decodes eight weights per lane with 32 threads per block, uses a lookup table for FP4 and bit operations for E4M3FN, multiplies by the block scale in FP32, and requests wide stores.

Columns show `(N, K)`. Bold marks the fastest NVFP4 decoder per shape. The `traffic_control` row measures matching logical traffic with simple arithmetic.

| Configuration | Weights per lane | Threads per block | Trace `(2, 32)` | Medium `(256, 3072)` | Large `(1025, 8208)` | Down dimensions `(5120, 17408)` | Gate dimensions `(17408, 5120)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `weights1_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 1 | 64 | 2.088 | 14.785 | 115.717 | 1,741.946 | 1,745.440 |
| `weights2_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 2 | 64 | 2.093 | 10.468 | 81.377 | 1,204.944 | 1,207.823 |
| `weights8_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 8 | 64 | 2.128 | 7.980 | 65.473 | 1,017.638 | 1,016.530 |
| `weights8_threads64_fp4-lut_scale-arithmetic_mul-fp32_store-default` | 8 | 64 | 2.119 | 6.146 | 44.105 | 1,014.973 | 1,014.255 |
| `weights8_threads64_fp4-lut_scale-arithmetic_mul-fp32_store-wide` | 8 | 64 | 2.120 | 5.977 | 42.252 | 1,015.805 | 1,014.853 |
| `weights8_threads64_fp4-lut_scale-bits_mul-fp32_store-wide` | 8 | 64 | 2.119 | 6.035 | 42.202 | 1,015.932 | 1,015.812 |
| `weights16_threads64_fp4-lut_scale-bits_mul-fp32_store-wide` | 16 | 64 | 2.152 | 5.725 | 36.147 | 1,051.030 | 1,052.646 |
| `weights16_threads64_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | 16 | 64 | 2.149 | 5.916 | 40.879 | 1,051.384 | 1,051.047 |
| `weights8_threads32_fp4-lut_scale-bits_mul-fp32_store-wide` | 8 | 32 | 2.117 | 6.032 | 43.271 | 1,043.929 | 1,043.649 |
| `weights8_threads128_fp4-lut_scale-bits_mul-fp32_store-wide` | 8 | 128 | 2.117 | 5.946 | 41.263 | 1,007.586 | 1,008.571 |
| `weights8_threads256_fp4-lut_scale-bits_mul-fp32_store-wide` | 8 | 256 | 2.112 | 6.239 | 41.063 | **1,005.351** | **1,005.926** |
| `weights16_threads32_fp4-lut_scale-bits_mul-fp32_store-wide` | 16 | 32 | 2.164 | **5.643** | 39.640 | 1,052.185 | 1,056.918 |
| `weights16_threads128_fp4-lut_scale-bits_mul-fp32_store-wide` | 16 | 128 | 2.159 | 5.858 | **36.036** | 1,058.317 | 1,054.420 |
| `weights16_threads256_fp4-lut_scale-bits_mul-fp32_store-wide` | 16 | 256 | 2.160 | 6.075 | 36.384 | 1,052.933 | 1,049.560 |
| `weights2_threads32_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 2 | 32 | **2.084** | 10.465 | 88.976 | 1,217.034 | 1,217.869 |
| `weights2_threads128_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 2 | 128 | 2.090 | 10.366 | 82.770 | 1,205.195 | 1,205.041 |
| `weights2_threads256_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 2 | 256 | 2.086 | 10.466 | 80.148 | 1,192.136 | 1,191.695 |
| `weights8_threads32_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 8 | 32 | 2.135 | 7.830 | 63.486 | 1,041.955 | 1,041.177 |
| `weights8_threads128_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 8 | 128 | 2.122 | 7.801 | 58.944 | 1,013.544 | 1,013.307 |
| `weights8_threads256_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 8 | 256 | 2.119 | 8.031 | 60.644 | 1,012.321 | 1,010.699 |
| `weights8_threads128_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | 8 | 128 | 2.104 | 6.247 | 44.847 | 1,009.519 | 1,010.568 |
| `weights16_threads128_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | 16 | 128 | 2.147 | 6.021 | 38.842 | 1,059.927 | 1,053.344 |
| `traffic_control` | — | — | 2.101 | 5.681 | 39.029 | 1,009.616 | 1,008.614 |

## Choose a configuration for production shapes

| Shape | Configuration to use | Median µs |
| --- | --- | ---: |
| Trace `(2, 32)` | `weights2_threads256_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 2.086 |
| Medium `(256, 3072)` | `weights16_threads32_fp4-lut_scale-bits_mul-fp32_store-wide` | 5.643 |
| Large `(1025, 8208)` | `weights16_threads64_fp4-lut_scale-bits_mul-fp32_store-wide` | 36.147 |
| Down dimensions `(5120, 17408)` | `weights8_threads256_fp4-lut_scale-bits_mul-fp32_store-wide` | 1,005.351 |
| Gate dimensions `(17408, 5120)` | `weights8_threads256_fp4-lut_scale-bits_mul-fp32_store-wide` | 1,005.926 |

The first three choices are installed in [`GFX1151_CONFIGS`](solution.py). Several trace variants finish within 0.01 µs of one another. At `(1025,8208)`, the 64- and 128-thread 16-weight LUT variants traded wins between runs and were within 0.4% in the pooled results. The 64-thread selection uses FP32 multiplication.

The 8-weight, 256-thread LUT led on both synthetic projection shapes, by about 0.8% compared with 128-thread arithmetic. The checkpoint defaults still use 128-thread arithmetic based on the earlier runs with actual Qwen weights. Verify the current flat launch on those checkpoint tensors before changing the projection defaults. [Checkpoint measurements](../results/README.md#choose-the-lane-layout-by-shape)

If one configuration needs to cover all four non-trace synthetic shapes, the 16-weight, 64-thread LUT has the lowest geometric mean slowdown at 2.72% above the per-shape minima. Its two projection times are about 4.5% above their minima, so the shape-specific choices are preferable when the projections dominate.

## Configuration flags


Use the benchmark ID to look up the corresponding row in the raw JSON. `store-default` means `wide_store=False`. Every decoder configuration requests `wide_load=True`. The launcher chooses transfer widths from the lane width, row stride, and alignment. The multiply column describes the block-scale multiply. Every path applies the tensor multiplier in FP32 before the BF16 cast.

| Configuration | Benchmark ID | FP4 decode | E4M3FN scale decode | Block-scale multiply | `wide_store` request |
| --- | --- | --- | --- | --- | --- |
| `weights1_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `scalar` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights2_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `one_byte` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights8_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `word_arithmetic` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights8_threads64_fp4-lut_scale-arithmetic_mul-fp32_store-default` | `word_lut` | LUT | Arithmetic | FP32 | `False` |
| `weights8_threads64_fp4-lut_scale-arithmetic_mul-fp32_store-wide` | `word_wide_store` | LUT | Arithmetic | FP32 | `True` |
| `weights8_threads64_fp4-lut_scale-bits_mul-fp32_store-wide` | `bit_scale` | LUT | Bits | FP32 | `True` |
| `weights16_threads64_fp4-lut_scale-bits_mul-fp32_store-wide` | `scale_reuse` | LUT | Bits | FP32 | `True` |
| `weights16_threads64_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | `packed_multiply` | LUT | Bits | Packed FP16 | `True` |
| `weights8_threads32_fp4-lut_scale-bits_mul-fp32_store-wide` | `w8_t32` | LUT | Bits | FP32 | `True` |
| `weights8_threads128_fp4-lut_scale-bits_mul-fp32_store-wide` | `w8_t128` | LUT | Bits | FP32 | `True` |
| `weights8_threads256_fp4-lut_scale-bits_mul-fp32_store-wide` | `w8_t256` | LUT | Bits | FP32 | `True` |
| `weights16_threads32_fp4-lut_scale-bits_mul-fp32_store-wide` | `w16_t32` | LUT | Bits | FP32 | `True` |
| `weights16_threads128_fp4-lut_scale-bits_mul-fp32_store-wide` | `w16_t128` | LUT | Bits | FP32 | `True` |
| `weights16_threads256_fp4-lut_scale-bits_mul-fp32_store-wide` | `w16_t256` | LUT | Bits | FP32 | `True` |
| `weights2_threads32_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `byte_t32` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights2_threads128_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `byte_t128` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights2_threads256_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `byte_t256` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights8_threads32_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `arithmetic_t32` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights8_threads128_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `arithmetic_t128` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights8_threads256_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | `arithmetic_t256` | Arithmetic | Arithmetic | FP32 | `False` |
| `weights8_threads128_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | `packed_w8_t128` | LUT | Bits | Packed FP16 | `True` |
| `weights16_threads128_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | `packed_w16_t128` | LUT | Bits | Packed FP16 | `True` |

<details>
<summary>Effective bandwidth in GB/s</summary>

Effective bandwidth uses `41 × N × (K/16) + 4` logical bytes per decode for the packed weights, E4M3FN scales, FP32 tensor scale, and BF16 output.

| Configuration | Trace `(2, 32)` | Medium `(256, 3072)` | Large `(1025, 8208)` | Down dimensions `(5120, 17408)` | Gate dimensions `(17408, 5120)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `weights1_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 136.3 | 186.3 | 131.1 | 130.9 |
| `weights2_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 192.5 | 264.9 | 189.5 | 189.1 |
| `weights8_threads64_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 252.5 | 329.3 | 224.4 | 224.7 |
| `weights8_threads64_fp4-lut_scale-arithmetic_mul-fp32_store-default` | 0.1 | 327.9 | 488.8 | 225.0 | 225.2 |
| `weights8_threads64_fp4-lut_scale-arithmetic_mul-fp32_store-wide` | 0.1 | 337.1 | 510.2 | 224.8 | 225.1 |
| `weights8_threads64_fp4-lut_scale-bits_mul-fp32_store-wide` | 0.1 | 333.9 | 510.9 | 224.8 | 224.8 |
| `weights16_threads64_fp4-lut_scale-bits_mul-fp32_store-wide` | 0.1 | 352.0 | 596.4 | 217.3 | 217.0 |
| `weights16_threads64_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | 0.1 | 340.6 | 527.4 | 217.2 | 217.3 |
| `weights8_threads32_fp4-lut_scale-bits_mul-fp32_store-wide` | 0.1 | 334.1 | 498.2 | 218.8 | 218.8 |
| `weights8_threads128_fp4-lut_scale-bits_mul-fp32_store-wide` | 0.1 | 338.9 | 522.5 | 226.7 | 226.5 |
| `weights8_threads256_fp4-lut_scale-bits_mul-fp32_store-wide` | 0.1 | 323.0 | 525.0 | 227.2 | 227.0 |
| `weights16_threads32_fp4-lut_scale-bits_mul-fp32_store-wide` | 0.1 | 357.1 | 543.9 | 217.1 | 216.1 |
| `weights16_threads128_fp4-lut_scale-bits_mul-fp32_store-wide` | 0.1 | 344.0 | 598.3 | 215.8 | 216.6 |
| `weights16_threads256_fp4-lut_scale-bits_mul-fp32_store-wide` | 0.1 | 331.7 | 592.5 | 216.9 | 217.6 |
| `weights2_threads32_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 192.6 | 242.3 | 187.7 | 187.5 |
| `weights2_threads128_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 194.4 | 260.5 | 189.5 | 189.5 |
| `weights2_threads256_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 192.6 | 269.0 | 191.6 | 191.7 |
| `weights8_threads32_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 257.4 | 339.6 | 219.2 | 219.4 |
| `weights8_threads128_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 258.3 | 365.8 | 225.3 | 225.4 |
| `weights8_threads256_fp4-arithmetic_scale-arithmetic_mul-fp32_store-default` | 0.1 | 250.9 | 355.5 | 225.6 | 226.0 |
| `weights8_threads128_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | 0.1 | 322.6 | 480.7 | 226.2 | 226.0 |
| `weights16_threads128_fp4-lut_scale-bits_mul-packed-fp16_store-wide` | 0.1 | 334.7 | 555.0 | 215.5 | 216.8 |
| `traffic_control` | 0.1 | 354.8 | 552.4 | 226.2 | 226.4 |

</details>

[Back to lesson 06](README.md)
