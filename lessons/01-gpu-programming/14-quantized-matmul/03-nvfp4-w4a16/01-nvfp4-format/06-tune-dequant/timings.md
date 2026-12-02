# NVFP4 dequantization timings on Radeon 8060S

The archived sweep covers 22 decoder configurations and a Triton streaming control on `gfx1151` with FlyDSL 0.4.1. It uses the earlier two-dimensional launch grid. The Qwen cases load layer 0 projections from the Qwen3.8-27B NVFP4 checkpoint and take the reciprocal of the stored tensor scale inside each decode.

GPU events timed warmed graphs from the original GPU-resident weights and scales to the complete BF16 output. Each median pools 18 batches across two processes, with six replays per batch. The trace and medium shapes use eight decodes per replay. The other shapes use one. [Raw samples, configurations, and ISA](../results/gfx1151-dequant.json) · [Reproduction](../results/README.md)

## Median latency in µs per decode

Columns show `(N, K)`. Bold marks the fastest NVFP4 decoder per shape. The `traffic_control` row measures matching logical traffic with simple arithmetic.

| Configuration | Weights per lane | Threads per block | Trace `(2, 17)` | Medium `(256, 3072)` | Odd `(1025, 8193)` | Qwen down `(5120, 17408)` | Qwen gate `(17408, 5120)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scalar` | 1 | 64 | **2.090** | 10.464 | 102.997 | 1,709.454 | 1,707.691 |
| `one_byte` | 2 | 64 | 2.137 | 7.026 | 63.302 | 1,193.991 | 1,196.781 |
| `word_arithmetic` | 8 | 64 | 2.387 | 5.792 | 60.408 | 1,011.616 | 1,008.796 |
| `word_lut` | 8 | 64 | 2.387 | 4.639 | 55.562 | 1,023.146 | 1,021.423 |
| `word_wide_store` | 8 | 64 | 2.378 | 4.668 | 55.618 | 1,023.149 | 1,021.039 |
| `bit_scale` | 8 | 64 | 2.377 | 4.648 | 54.635 | 1,023.216 | 1,020.043 |
| `scale_reuse` | 16 | 64 | 2.354 | 4.397 | 53.405 | 1,067.318 | 1,061.545 |
| `packed_multiply` | 16 | 64 | 2.355 | 4.596 | 52.915 | 1,066.091 | 1,065.231 |
| `w8_t32` | 8 | 32 | 2.378 | 4.597 | 54.702 | 1,054.735 | 1,051.152 |
| `w8_t128` | 8 | 128 | 2.372 | 4.673 | 54.105 | 1,017.016 | 1,016.019 |
| `w8_t256` | 8 | 256 | 2.382 | 4.916 | 55.465 | 1,013.979 | 1,013.723 |
| `w16_t32` | 16 | 32 | 2.368 | **4.335** | 53.369 | 1,065.275 | 1,066.288 |
| `w16_t128` | 16 | 128 | 2.359 | 4.997 | 53.299 | 1,078.781 | 1,069.205 |
| `w16_t256` | 16 | 256 | 2.363 | 4.718 | 55.092 | 1,072.088 | 1,061.851 |
| `byte_t32` | 2 | 32 | 2.142 | 6.836 | 60.978 | 1,199.998 | 1,201.261 |
| `byte_t128` | 2 | 128 | 2.135 | 6.941 | 63.385 | 1,188.425 | 1,189.575 |
| `byte_t256` | 2 | 256 | 2.140 | 7.106 | 72.538 | 1,179.232 | 1,181.012 |
| `arithmetic_t32` | 8 | 32 | 2.385 | 5.524 | 61.598 | 1,020.539 | 1,017.273 |
| `arithmetic_t128` | 8 | 128 | 2.379 | 5.588 | 60.645 | **1,008.956** | 1,008.886 |
| `arithmetic_t256` | 8 | 256 | 2.372 | 6.023 | 62.188 | 1,010.103 | **1,007.330** |
| `packed_w8_t128` | 8 | 128 | 2.354 | 4.721 | 54.169 | 1,017.489 | 1,016.533 |
| `packed_w16_t128` | 16 | 128 | 2.356 | 5.103 | **52.838** | 1,080.348 | 1,068.935 |
| `traffic_control` | — | — | 2.126 | 4.892 | 33.639 | 1,019.063 | 1,018.523 |

For Qwen gate, the lesson selects `arithmetic_t128` at 1,008.886 µs. The lowest pooled median was 1,007.330 µs with `arithmetic_t256`.

## Configuration flags

Every decoder configuration requests `wide_load=True`. The launcher chooses transfer widths from the lane width, row stride, and alignment. The multiply column describes the block-scale multiply. Every path applies the tensor multiplier in FP32 before the BF16 cast.

| Configuration | FP4 decode | E4M3FN scale decode | Block-scale multiply | `wide_store` request |
| --- | --- | --- | --- | --- |
| `scalar` | Arithmetic | Arithmetic | FP32 | `False` |
| `one_byte` | Arithmetic | Arithmetic | FP32 | `False` |
| `word_arithmetic` | Arithmetic | Arithmetic | FP32 | `False` |
| `word_lut` | LUT | Arithmetic | FP32 | `False` |
| `word_wide_store` | LUT | Arithmetic | FP32 | `True` |
| `bit_scale` | LUT | Bits | FP32 | `True` |
| `scale_reuse` | LUT | Bits | FP32 | `True` |
| `packed_multiply` | LUT | Bits | Packed FP16 | `True` |
| `w8_t32` | LUT | Bits | FP32 | `True` |
| `w8_t128` | LUT | Bits | FP32 | `True` |
| `w8_t256` | LUT | Bits | FP32 | `True` |
| `w16_t32` | LUT | Bits | FP32 | `True` |
| `w16_t128` | LUT | Bits | FP32 | `True` |
| `w16_t256` | LUT | Bits | FP32 | `True` |
| `byte_t32` | Arithmetic | Arithmetic | FP32 | `False` |
| `byte_t128` | Arithmetic | Arithmetic | FP32 | `False` |
| `byte_t256` | Arithmetic | Arithmetic | FP32 | `False` |
| `arithmetic_t32` | Arithmetic | Arithmetic | FP32 | `False` |
| `arithmetic_t128` | Arithmetic | Arithmetic | FP32 | `False` |
| `arithmetic_t256` | Arithmetic | Arithmetic | FP32 | `False` |
| `packed_w8_t128` | LUT | Bits | Packed FP16 | `True` |
| `packed_w16_t128` | LUT | Bits | Packed FP16 | `True` |

<details>
<summary>Effective bandwidth in GB/s</summary>

Effective bandwidth counts logical bytes for the packed weights, E4M3FN scales, one FP32 tensor scale, and the dense BF16 output.

| Configuration | Trace `(2, 17)` | Medium `(256, 3072)` | Odd `(1025, 8193)` | Qwen down `(5120, 17408)` | Qwen gate `(17408, 5120)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scalar` | 0.0 | 192.6 | 208.9 | 133.6 | 133.7 |
| `one_byte` | 0.0 | 286.8 | 340.0 | 191.3 | 190.8 |
| `word_arithmetic` | 0.0 | 347.9 | 356.3 | 225.8 | 226.4 |
| `word_lut` | 0.0 | 434.4 | 387.3 | 223.2 | 223.6 |
| `word_wide_store` | 0.0 | 431.7 | 386.9 | 223.2 | 223.7 |
| `bit_scale` | 0.0 | 433.6 | 393.9 | 223.2 | 223.9 |
| `scale_reuse` | 0.0 | 458.3 | 403.0 | 214.0 | 215.2 |
| `packed_multiply` | 0.0 | 438.5 | 406.7 | 214.2 | 214.4 |
| `w8_t32` | 0.0 | 438.4 | 393.4 | 216.5 | 217.3 |
| `w8_t128` | 0.0 | 431.3 | 397.8 | 224.6 | 224.8 |
| `w8_t256` | 0.0 | 410.0 | 388.0 | 225.2 | 225.3 |
| `w16_t32` | 0.0 | 464.8 | 403.2 | 214.4 | 214.2 |
| `w16_t128` | 0.0 | 403.3 | 403.8 | 211.7 | 213.6 |
| `w16_t256` | 0.0 | 427.1 | 390.6 | 213.0 | 215.1 |
| `byte_t32` | 0.0 | 294.8 | 352.9 | 190.3 | 190.1 |
| `byte_t128` | 0.0 | 290.3 | 339.5 | 192.2 | 192.0 |
| `byte_t256` | 0.0 | 283.6 | 296.7 | 193.7 | 193.4 |
| `arithmetic_t32` | 0.0 | 364.8 | 349.4 | 223.8 | 224.5 |
| `arithmetic_t128` | 0.0 | 360.6 | 354.9 | 226.4 | 226.4 |
| `arithmetic_t256` | 0.0 | 334.6 | 346.1 | 226.1 | 226.7 |
| `packed_w8_t128` | 0.0 | 426.9 | 397.3 | 224.5 | 224.7 |
| `packed_w16_t128` | 0.0 | 394.9 | 407.3 | 211.4 | 213.7 |
| `traffic_control` | 0.0 | 412.0 | 639.8 | 224.1 | 224.2 |

</details>

[Back to lesson 06](README.md)
