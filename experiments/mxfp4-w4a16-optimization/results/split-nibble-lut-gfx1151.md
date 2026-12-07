# Split-nibble repack with a scaled BF16 LUT

This report measures the original normal-scale prototype. The benchmark pins the lesson source used for that comparison. The current RDNA 3 lessons use the same prepared nibble order and check the scale byte in the fused decoder so they can also accept subnormal, overflow, and NaN scales.

The split-nibble repack alone changes median paired forward latency by less than 0.7% in every measured shape and buffer configuration. The scaled BF16 LUT lowers latency in all three seeds for 13 of 14 configurations. On gate/up at M=32 the reduction is 10.6% with either one or two LDS slots. At M=128 with one slot, gate/up is 1.3% slower.

The three variants use lesson 07's word-major global order and stage eight BF16 values per packed word into the same LDS tile. The baseline uses checkpoint nibble order, an integer magnitude LUT, and per-value FP32 scaling. The split variant arranges K0–3 in the low nibbles and K4–7 in the high nibbles while retaining that arithmetic. The BF16 LUT forms two byte tables in registers from the E8M0 byte, gathers the BF16 bytes, and interleaves them for the 128-bit LDS store. The table is formed per word in this prototype. Its preparation accepts E8M0 bytes 2 through 252, where every nonzero E2M1 magnitude scales to a normal BF16 value. [Benchmark and decoder](../benchmark_split_nibble_lut.py)

## Forward timings

Layer-0 Quark Qwen3.8-27B down uses (N, K) = (5120, 17408) and gate/up uses (34816, 5120). The cached checkpoint bytes match the recorded SHA-256 hashes at revision `93245f7c00f1a8964b66a97c6e02e2fd09080be4`. Scales range from 117 to 125 for down and 117 to 124 for gate/up. The Radeon 8060S has 20 CUs and ran FlyDSL 0.4.1 and PyTorch 2.13.0+rocm10.1.0.

GPU events time warmed graph replays with weight preparation outside the graph. Variants share the launch schedule and buffer count within each row. Each seed runs nine shuffled batches of three single-GEMM replays. The time columns show medians of three seed medians. Paired changes use the median of the seed-wise medians of within-batch ratios. [Raw samples, configs, and instruction counts](split-nibble-lut-gfx1151.json.gz)

| Projection | M | LDS slots | Baseline ms | Split ms | BF16 LUT ms | Split Δ | BF16 LUT Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 16 | 1 | 0.2666 | 0.2656 | 0.2613 | −0.4% | −2.1% |
| Down | 32 | 1 | 0.2958 | 0.2939 | 0.2833 | −0.2% | −4.2% |
| Down | 128 | 1 | 0.6327 | 0.6326 | 0.6180 | +0.1% | −2.2% |
| Down | 512 | 1 | 2.2154 | 2.2051 | 2.1983 | 0.0% | −0.5% |
| Gate/up | 16 | 1 | 0.4147 | 0.4157 | 0.4089 | +0.1% | −1.3% |
| Gate/up | 32 | 1 | 0.6679 | 0.6665 | 0.5969 | 0.0% | −10.6% |
| Gate/up | 128 | 1 | 1.2360 | 1.2381 | 1.2529 | +0.1% | +1.3% |
| Gate/up | 512 | 1 | 4.5187 | 4.5135 | 4.4986 | 0.0% | −0.4% |
| Down | 16 | 2 | 0.3389 | 0.3373 | 0.3238 | −0.3% | −4.2% |
| Down | 32 | 2 | 0.3276 | 0.3362 | 0.3082 | −0.1% | −6.3% |
| Down | 128 | 2 | 1.5035 | 1.4971 | 0.7011 | +0.2% | −53.4% |
| Gate/up | 16 | 2 | 0.5169 | 0.5173 | 0.4856 | −0.6% | −6.1% |
| Gate/up | 32 | 2 | 0.6668 | 0.6675 | 0.5960 | +0.1% | −10.6% |
| Gate/up | 128 | 2 | 1.3026 | 1.3017 | 1.1850 | −0.1% | −9.2% |

Three fresh seeds confirm the two-slot down M=128 result. The baseline took 1.506 ms and the BF16 LUT took 0.697 ms, a 53.7% paired reduction. The fastest measured down M=128 configuration remains the one-slot BF16 LUT at 0.618 ms.

## Generated instructions

At M=32 with one slot, the baseline and split variant emit the same number of `v_ldexp_f32`, byte-to-FP32 conversions, and permutes on both projections. The BF16 LUT trades those FP32 operations for more permutes, including four per packed word to interleave the output bytes. The number of 128-bit LDS loads and stores is the same for all variants on each inspected schedule.

| Projection and schedule | `v_ldexp_f32` sites, baseline → BF16 LUT | Byte-to-FP32 sites | `v_perm_b32` sites | Next free VGPR | Private bytes/thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down M=32, 1 slot | 128 → 0 | 128 → 0 | 32 → 128 | 169 → 147 | 0 → 0 |
| Gate/up M=32, 1 slot | 64 → 0 | 64 → 0 | 16 → 64 | 189 → 172 | 0 → 0 |
| Down M=128, 1 slot | 256 → 0 | 256 → 0 | 64 → 256 | 256 → 256 | 56 → 32 |
| Down M=128, 2 slots | 256 → 0 | 256 → 0 | 64 → 256 | 256 → 256 | 24 → 196 |

The two-slot down M=128 candidate is faster despite reserving more private memory. These static counts show the codegen changes. The timing comparison measures their combined effect.

## Correctness and reproduction

On the GPU, baseline and split match an independent CPU reference across all 4,096 E2M1/E8M0 pairs, including subnormals, signed zero, overflow, and NaN scale positions. The BF16 LUT is bit-exact for all 4,016 pairs in its supported range. All variants pass lesson 07's one- and two-slot LDS checks, including split-K tails. Timed GEMMs match the baseline bit for bit and pass the independent reference, modified-input graph replays, and output guards.

```bash
experiment=experiments/mxfp4-w4a16-optimization/benchmark_split_nibble_lut.py
pixi run --locked python "$experiment" --check-only
pixi run --locked python "$experiment" --weights "$weights"
pixi run --locked python "$experiment" --weights "$weights" --buffers 2 \
    --rows 16 32 128 --seeds 8321 8322 8323
pixi run --locked python "$experiment" --weights "$weights" --projections mlp_down \
    --buffers 2 --rows 128 --seeds 8331 8332 8333
```

Set `weights` to the Quark byte-dump directory containing the MLP projection weights and scales. For the ISA, set `FLYDSL_DUMP_IR=1` and `FLYDSL_DUMP_DIR` to a fresh output directory, then run a single projection, M and buffer count using the benchmark.

## Follow-up with the range check in the fused decoder

A matched check of the lesson 07 integration used the same checkpoint weights and launch settings, with seven shuffled batches of three graph replays for each of two seeds. Weight preparation was outside these forward timings. Full BF16 outputs agreed bit for bit with the original decoder, and graph replay checked modified signs and scales.

| Projection | M | LDS slots | Original ms | Range-checked LUT ms | Paired Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 32 | 1 | 0.265 | 0.260 | −1.9% |
| Down | 32 | 2 | 0.317 | 0.329 | +3.2% |
| Down | 128 | 1 | 0.633 | 0.647 | +2.2% |
| Down | 128 | 2 | 1.498 | 1.006 | −32.9% |
| Gate/up | 32 | 1 | 0.666 | 0.619 | −7.7% |
| Gate/up | 32 | 2 | 0.662 | 0.609 | −7.3% |
| Gate/up | 128 | 1 | 1.205 | 1.413 | +16.7% |
| Gate/up | 128 | 2 | 1.273 | 1.605 | +25.8% |

The per-word range check and arithmetic fallback change the instruction stream relative to the original prototype. The integration reuses the existing launch presets. These results compare those fixed schedules. [Lesson 07](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/07-double-buffered-lds/README.md)
