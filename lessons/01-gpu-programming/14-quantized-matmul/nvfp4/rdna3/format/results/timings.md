# Tune NVFP4 LUT ownership on Radeon 8060S

Lesson 05 uses a register FP4 LUT, bitwise E4M3FN decoding, and the widest aligned copies. The sweep varies only eight versus 16 weights per lane and 32, 64, 128 or 256 threads per block. All workloads have complete K16 groups.

## gfx1151 presets

| Workload (N, K) | Weights per lane | Threads per block | Sweep median µs | Held-out default µs |
| --- | ---: | ---: | ---: | ---: |
| Synthetic (2, 32) | 8 | 32 | 2.29 | 2.28 |
| Synthetic (256, 3072) | 16 | 64 | 5.81 | 5.74 |
| Synthetic (1025, 8208) | 16 | 32 | 42.56 | 42.90 |
| Qwen down (5120, 17408) | 8 | 256 | 1005.82 | 1008.47 |
| Qwen gate (17408, 5120) | 8 | 256 | 1008.50 | 1007.25 |

The 32-thread and 256-thread trace configurations were within 0.003 µs on the sweep medians. The preset uses one wave32 for that trace. Both medium cases favor the 16-weight lane, with different block sizes. Both Qwen projections favored the eight-weight, 256-thread configuration in all three tuning runs. [Installed presets](../../../format/05-scale-reuse/solution.py) · [Raw configurations, samples and hashes](gfx1151-dequant-lut-only.json.gz)

With 16 weights per lane, the launcher requests 128-, 16-, 32- and 64-bit copy atoms for output offsets of 0, 1, 2 and 4 BF16 elements. On gfx1151, the compiler combined adjacent stores into two `global_store_b128` sites in each of those four specializations. Offset-buffer checks verified every BF16 value and the output guards.

## Measurement and reproduction

Radeon 8060S (`gfx1151`) ran FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. Each route starts from the original GPU-resident packed weights, E4M3FN scale bytes and FP32 tensor scale. Each output is checked bitwise against the BF16 reference and after a packed-sign change on graph replay. An output guard checks the end of the BF16 buffer.

The sweep median is the median of three run medians from seeds 36201, 36203 and 36207. Each uses nine shuffled batches of six replays timed with events inside the graph. The two smallest shapes use eight decodes per replay. Held-out seed 36209 verifies the installed choices through the lesson 05 launcher after consolidation. The checkpoint runs use the layer-0 projection weights and original FP32 divisors. [Checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615af3548b88e2d8e382457bc705b00479cf/model.safetensors)

From the repository root, use the original safetensors file or the six layer-0 down and gate tensors. The Python environment needs `safetensors` for the checkpoint cases. Omit the checkpoint and projection flags for a synthetic-only sweep.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format
prefix=model.language_model.layers.0.mlp
pixi run --locked python "$format/benchmark.py" \
  --shape 2 32 --shape 256 3072 --shape 1025 8208 \
  --checkpoint "$checkpoint" \
  --projection "$prefix.down_proj" --projection "$prefix.gate_proj" \
  --seed 36209 --output /tmp/nvfp4-dequant.json
```

The previous multi-path sweep is available for arithmetic, packed FP16 and earlier store comparisons. [Historical full-block samples](gfx1151-dequant-full-blocks.json) · [Back to lesson 05](../../../format/05-scale-reuse/README.md)
