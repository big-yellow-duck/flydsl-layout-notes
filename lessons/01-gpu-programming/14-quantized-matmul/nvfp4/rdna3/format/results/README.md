# Standalone NVFP4 decoder results

The current LUT-only sweep uses complete K16 groups and shape-specific presets. The archival rows below include synthetic K=17 and K=8193 stress tests from the earlier decoder. The format launchers now require complete groups. [Current full-block sweep](timings.md)

The split-nibble follow-up compares decoding from prepared weights with a graph that includes preparation on every replay. [Archived split-nibble BF16 timing report](../../../../../../../experiments/nvfp4-staging/standalone-scaled-bf16-lut/timings.md)

Radeon 8060S (`gfx1151`) ran FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. Each decoder starts with the same GPU-resident packed weight rows, E4M3FN scale rows, and FP32 tensor scale, and writes every BF16 weight. For the Qwen projections, the tensor scale is the original compressed-tensors divisor and the decoder takes its reciprocal during each replay. [Qwen3.8-27B NVFP4 checkpoint](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/tree/main) · [Compressed-tensors scale convention](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py)

GPU events timed warmed graphs with preallocated output. Two fresh processes used different synthetic seeds and reversed the checkpoint projection order. Each process measured nine shuffled batches of six replays per path. The two smallest shapes used eight decodes per replay, and the others used one. The historical tables pool the 18 batch samples per path. Every candidate passed a bitwise check of the full output, a packed-sign-change replay, and an output guard check. The public defaults also passed on the complete measured shapes. [Samples, configurations, source hashes, and ISA](gfx1151-dequant.json)

## Choose the lane layout by shape

| Workload `(N,K)` | Scalar µs | Selected µs | Streaming control µs | Selected GB/s | Weights per lane, threads, decode |
| --- | ---: | ---: | ---: | ---: | --- |
| Trace `(2,17)` | 2.09 | 2.09 | 2.13 | — | 1, 64, arithmetic |
| Medium `(256,3072)` | 10.46 | 4.34 | 4.89 | 464.8 | 16, 32, LUT and scale reuse |
| Odd `(1025,8193)` | 103.00 | 52.84 | 33.64 | 407.3 | 16, 128, LUT and packed FP16 |
| Qwen down `(5120,17408)` | 1709.45 | 1008.96 | 1019.06 | 226.4 | 8, 128, arithmetic |
| Qwen gate `(17408,5120)` | 1707.69 | 1008.89 | 1018.52 | 226.4 | 8, 128, arithmetic |

The selected large-projection decoders take about 59% of the scalar time and run near the streaming control. The 128- and 256-thread arithmetic variants are close across runs. The odd shape has more headroom compared with the control. At 128 threads, packed FP16 saves about 0.46 µs in the pooled odd-shape samples. The selected configuration is specific to that shape.

Effective bandwidth divides packed bytes, scale bytes, the four-byte tensor scale, and the dense BF16 write by elapsed time. The Triton streaming control performs simple arithmetic on the same inputs and writes the same output byte count. Cache residency and access patterns affect both measurements.

## Compare adjacent changes

These are the matched 64-thread paths in µs, timed through the configurable capstone launcher. Word arithmetic and word LUT both request scalar stores. The wide-store and bit-scale columns each change one option from the preceding column. Scale reuse changes lane ownership from eight to 16 weights, which changes the available packed load width and block count.

| Workload `(N,K)` | Word arithmetic | Word LUT | Wide-store request | E4M3FN bit conversion | Scale reuse | Packed FP16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(256,3072)` | 5.79 | 4.64 | 4.67 | 4.65 | 4.40 | 4.60 |
| `(1025,8193)` | 60.41 | 55.56 | 55.62 | 54.64 | 53.41 | 52.92 |
| Qwen down | 1011.62 | 1023.15 | 1023.15 | 1023.22 | 1067.32 | 1066.09 |

At `(256,3072)`, the compiler formed a `global_store_b128` for both store requests. Switching from arithmetic to the LUT introduces two `v_perm_b32` sites and reduces VGPRs from 35 to 26. The 16-weight route uses a 64-bit packed load and two 128-bit stores per lane, and raises VGPRs to 50. Its packed multiply variant emits eight `v_pk_mul_f16` sites. These kernels use zero private scratch. The archive reports static instruction sites per compiled kernel.

## Reproduce

Run the current full-block synthetic cases with the pinned ROCm environment. Pass a fresh `--isa-dir` to retain the final ISA and include static counts in the report.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format
pixi run python "$format/benchmark.py" \
  --shape 2 32 --shape 256 3072 --shape 1025 8208 \
  --shape 5120 17408 --shape 17408 5120 \
  --output /tmp/nvfp4-dequant.json
```

For the checkpoint cases, add `safetensors` to the benchmark Python environment and set `checkpoint` to the local `model.safetensors` file. The archived checkpoint report records the checkpoint revision. Native dequantization and GPU graph timing use the repository’s pinned ROCm environment.

```bash
prefix=model.language_model.layers.0.mlp
pixi run python "$format/benchmark.py" \
  --shape 2 32 --shape 256 3072 --shape 1025 8208 \
  --checkpoint "$checkpoint" \
  --projection "$prefix.down_proj" --projection "$prefix.gate_proj" \
  --output /tmp/nvfp4-dequant.json --isa-dir /tmp/nvfp4-dequant-isa
```

[Back · Tune the decoder](../../../format/05-scale-reuse/README.md) · [NVFP4 format](../../../format/README.md)
