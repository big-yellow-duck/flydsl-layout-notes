# Standalone NVFP4 split-nibble timings on Radeon 8060S

## Row-tiled decoder versus lesson 05

Both kernels use channel-first views and one channel/K tile per block. The table shows the fastest configuration per path in each of two runs, with the individual run medians shown in seed order (95101 and 95107). All timings are in microseconds. The paired change is for prepared-only decode relative to lesson 05.

| Workload (N, K) | Lesson 05 µs | Prepared decode µs | Prepare + decode µs | Paired prepared change |
| --- | ---: | ---: | ---: | ---: |
| Synthetic (2, 32) | 2.29 / 2.29 | 2.34 / 2.34 | 4.26 / 4.27 | +2.3% / +2.2% |
| Synthetic (256, 3072) | 5.81 / 5.85 | 4.30 / 4.28 | 7.43 / 7.40 | -26.3% / -26.9% |
| Synthetic (1025, 8208) | 42.34 / 41.57 | 27.12 / 26.60 | 39.04 / 37.95 | -35.9% / -36.2% |
| Qwen down (5120, 17408) | 1001.79 / 1006.64 | 1034.52 / 1034.75 | 1411.07 / 1411.74 | +3.3% / +2.8% |
| Qwen gate (17408, 5120) | 1002.36 / 1002.52 | 1028.11 / 1032.02 | 1411.02 / 1411.70 | +2.7% / +2.9% |

At (1025, 8208), preparation plus decode was 6.7–7.8% faster by paired comparison. Full Qwen still favored lesson 05 in both runs. The archive stores these runs under `row_tiled_followup`. [Raw results](scaled-bf16-lut-gfx1151.json.gz)

## Earlier flattened launch

The following measurements and ISA counts use an earlier experimental launch, which placed a single flat sequence of K16 groups across the matrix. The checkpoint-native comparison then also included arithmetic and packed FP16 configurations.

Prepared decode reduced paired latency by 20–28% on the two medium synthetic matrices. The fastest checkpoint-native configuration was about 3% faster on the two Qwen projections. When each graph starts from original packed checkpoint weights and includes preparation, checkpoint-native decode led on every measured shape.

### Forward timings

Results are in microseconds, shown for seeds 141701 and 141703. Each time is the fastest measured configuration from its family in that seed. The archived checkpoint-native sweep includes its public preset, arithmetic, and packed FP16 variants. The split-nibble decoder tries 32, 64, 128 and 256 threads. Every lane in the split-nibble decoder owns one K16 group. The paired change is the median of the prepared-to-baseline ratio across shuffled batches. A negative percentage means lower latency.

| Workload (N, K) | Fastest checkpoint-native µs | Prepared decode µs | Prepare + decode µs | Paired prepared change |
| --- | ---: | ---: | ---: | ---: |
| Synthetic (2, 32) | 2.26 / 2.29 | 2.36 / 2.39 | 4.27 / 4.33 | +4.7% / +4.8% |
| Synthetic (256, 3072) | 5.92 / 5.82 | 4.51 / 4.52 | 7.64 / 7.67 | -23.3% / -20.3% |
| Synthetic (1025, 8208) | 37.52 / 36.46 | 27.15 / 27.19 | 38.42 / 38.40 | -28.1% / -22.5% |
| Qwen down (5120, 17408) | 1003.06 / 1001.34 | 1032.99 / 1036.64 | 1411.50 / 1410.89 | +2.8% / +3.2% |
| Qwen gate (17408, 5120) | 1004.29 / 1004.97 | 1032.55 / 1036.44 | 1411.09 / 1416.20 | +2.6% / +3.0% |

At matched ownership and 128 threads on (1025, 8208), the checkpoint-native scale-reuse LUT took 37.79 / 36.46 µs and prepared split-nibble decode took 27.56 / 27.63 µs. The compiled decoder traded 4 static byte-permute sites for 16 and removed the FP32 multiplies from the decode kernel. The next-free VGPR index fell from 50 to 17. Both kernels emitted two 128-bit output stores and used zero private bytes per thread. The prepared kernel adds one 128-bit palette load per K16 group. These inputs still require a full BF16 write. Each Qwen matrix writes 170 MiB of BF16 output per decode, and the fastest checkpoint-native path already processes about 228 GB/s of logical checkpoint and output traffic.

Using the measured prepare-plus-first-decode time and prepared time for later decodes, the split-nibble path breaks even at about three complete decodes for (256, 3072) and two for (1025, 8208). Both projections would have to pay extra on every decode even after preparation.

## Larger working sets

An additional sweep used the flattened decoder with real Qwen tensor-parallel slices and layer-6 Inkling 2 Mini experts. Prepared decode sped up repeated use of a single TP8 shard or expert by 32–43%. With eight distinct matrices in one graph, prepared Qwen shards were about 2% slower and Inkling experts were within 1.5% of the baseline. The original samples, configurations, checkpoint revisions, and synthetic attention proxies are stored under `flattened_model_shape_sweep`. [Raw results](scaled-bf16-lut-gfx1151.json.gz)

## Method and reproduction

The GPU events sit inside each graph. The benchmark times nine randomized batches with five replays per batch. The two smallest cases use eight decodes per replay and the other cases use one. Every route writes the same preallocated BF16 output. Each checks the full output against an independent FP32 calculation rounded to BF16, changes the packed weight signs before graph replay, and checks an output guard. The prepared-only graph starts with the repacked bytes and palette. The prepare-plus-decode graph captures both GPU kernels and rebuilds those tensors on every replay.

Radeon 8060S (gfx1151) ran FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. The gate and down cases use the original layer-0 weights, E4M3FN scale bytes and tensor divisors at checkpoint revision `16b6615af3548b88e2d8e382457bc705b00479cf`. The archive records source and tensor hashes, configurations, batch order, raw event samples and the matched ISA counts. [Raw results](scaled-bf16-lut-gfx1151.json.gz) · [Checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615af3548b88e2d8e382457bc705b00479cf/model.safetensors)

A fresh run compares against the [lesson 05 scale-reuse decoder](../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format/05-scale-reuse/README.md). Omit `--checkpoint` to time the synthetic cases alone. The checkpoint cases require `safetensors` and accept either the original file or the six layer-0 gate and down tensors.

```bash
experiment=experiments/nvfp4-staging/standalone-scaled-bf16-lut
pixi run --locked python "$experiment/benchmark.py" \
    --checkpoint "$checkpoint" > /tmp/nvfp4-scaled-bf16.json
```
