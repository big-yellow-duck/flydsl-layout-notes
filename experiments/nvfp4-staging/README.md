# NVFP4 lesson 04 on Radeon 8060S

The tuned fused kernel has measurable LDS bank conflicts. Compact weight repacking gave the clearest repeatable win at M=64, reducing forward latency by 24.6% on down and 26.4% on gate. It also won at M=32 on both projections. For M=1, M=16 and M=128, padding B in LDS while reading the original checkpoint was fastest on both projections in both runs. These results support tuning the layout by shape.

The follow-up measures the standalone fused lessons, all three B staging modes, and the checkpoint-to-output cost of repeating the repack. [Original fused lesson comparison](fused-lessons.md) · [Retuned lesson 05 against fused lesson 04](lesson05-retune.md) · [Retuned fixed-scale lesson 06 against lesson 05](lesson06-retune.md)

The [split-nibble BF16 lookup experiment](split-nibble-bf16-gfx1151.md) measures the MXFP4-style nibble reorder in the fixed-scale NVFP4 lesson 06 kernel.

The standalone dequantization experiment also tried split-nibble weights and a 4 KiB BF16 palette. The checkpoint-native decoder led on full Qwen projections even when preparation was outside the timed graph. [Standalone decode experiment](standalone-scaled-bf16-lut/README.md)

The [unfused NVFP4 layout comparison](unfused-layout-gfx1151.md) tested both dense weight orientations before BF16 and FP16 matmul. On gfx1151, keep row-major `W[N,K]` and pass `W.t()` to PyTorch.

## Timed forward paths

Each cell gives full GPU graph time in milliseconds for two independent runs. The rows use the full layer 0 down (N=5120, K=17408) and gate (N=17408, K=5120) weights. Fused variants use the exact tile, waves, K unroll and split-K settings selected by lesson 04. The comparison holds those settings fixed. [Lesson 04 dispatch](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/04-tune-matmul/solution.py) · [Checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615/model.safetensors)

| Projection | M | Lesson 04 (ms) | B padded (ms) | Compact repack (ms) | Cached BF16 (ms) |
|---|---:|---:|---:|---:|---:|
| down | 1 | 0.483 / 0.509 | 0.448 / 0.449 | 0.627 / 0.514 | — |
| down | 16 | 0.482 / 0.529 | 0.450 / 0.451 | 0.576 / 0.493 | — |
| down | 32 | 0.724 / 0.820 | 0.757 / 0.814 | 0.604 / 0.638 | — |
| down | 64 | 0.837 / 0.858 | 0.836 / 0.855 | 0.631 / 0.647 | — |
| down | 128 | 0.971 / 1.059 | 0.803 / 0.855 | 1.074 / 1.099 | — |
| down | 256 | 1.760 / 1.879 | 1.367 / 1.456 | 1.542 / 1.655 | — |
| down | 512 | 3.270 / 3.499 | 3.156 / 3.268 | 3.619 / 3.769 | — |
| down | 1024 | 5.779 / 5.926 | — | — | 4.795 / 5.065 |
| gate | 1 | 0.514 / 0.541 | 0.428 / 0.440 | 0.586 / 0.599 | — |
| gate | 16 | 0.535 / 0.556 | 0.435 / 0.468 | 0.602 / 0.584 | — |
| gate | 32 | 0.735 / 0.832 | 0.735 / 0.781 | 0.629 / 0.669 | — |
| gate | 64 | 0.893 / 0.902 | 0.867 / 0.905 | 0.657 / 0.664 | — |
| gate | 128 | 0.958 / 1.036 | 0.830 / 0.872 | 0.889 / 0.940 | — |
| gate | 256 | 1.957 / 1.926 | 1.821 / 1.802 | 1.806 / 1.778 | — |
| gate | 512 | 3.748 / 3.539 | — | — | 2.836 / 2.585 |
| gate | 1024 | 6.246 / 5.976 | — | — | 5.396 / 5.101 |

**B padded** adds eight BF16 values (16 bytes) to each output channel's B row in LDS. The kernel still reads checkpoint rows, and the WMMA reads use the same padded pitch as the staging writes. This changes only B staging and requires no weight preparation. [Experimental patch](padding.patch)

**Compact repack** pairs two adjacent output channels into a byte at each K and transposes the E4M3 scales to `[K/16, N]`. The existing flat-input fused path decodes these bytes into an LDS tile with N contiguous. Global reads, lane ownership and LDS access all change together. Each projection still uses 47.8125 MiB of weights and block scales, plus the FP32 tensor divisor. The implementation here uses PyTorch tensor operations for preparation. [Repack and benchmark](benchmark.py)

At M=64, the one-time compact repack took 5.81–5.97 ms for down and 7.36–7.62 ms for gate. Dividing each run’s preparation time by its own per-call savings gives about 29 down calls or 31–33 gate calls to recover that cost against lesson 04. At gate M=256 the compact layout edged padding by only 0.8–1.3% in the two runs. Workloads spanning several M buckets also have to account for weight residency. Keeping both compact layouts adds another 47.8125 MiB per projection.

**Cached BF16** applies only to the rows where lesson 04 selects decode followed by BF16 GEMM. The lesson 04 column includes both kernels. Caching the decoded matrix at load time costs 1.06–1.14 ms of GPU work into an allocated buffer and makes the 170 MiB BF16 matrix persistent per projection. It saves 14–27% of forward time across these rows. The current unfused decoder consumes checkpoint rows.

## Hardware counters

The table reports `100 × SQC_LDS_BANK_CONFLICT_sum / SQC_LDS_IDX_ACTIVE_sum` for each fused kernel. The denominator counts indexed LDS activity. A ratio of 83% therefore describes activity inside LDS, and cannot be read as 83% of total forward time. Each entry had positive indexed activity and agreed across three separately marked launches. All profiled dispatches reported zero scratch bytes. [Counter samples](counters.csv)

| Projection and M | Lesson 04 | B padded | Compact repack |
|---|---:|---:|---:|
| down 1, down 16, gate 1, gate 16 | 83.3% | 0.0% | 0.0% |
| down 32, down 64, gate 32, gate 64 | 72.2% | 16.7% | 0.0% |
| down 128, gate 128 | 55.6% | 0.0% | 0.0% |
| down 256 | 55.8% | 0.0% | 0.0% |
| down 512, gate 256 | 39.5% | 11.5% | 6.9% |

With the original layout, adjacent output channels start 64 or 128 bytes apart in LDS for stage K=32 or 64. Padding changes which banks those channels hit. M=1 and M=16 show why measuring forward time matters even after fixing a conflict. Both alternatives registered zero conflicts at those shapes, yet padding consistently ran faster than compact repacking. For the three unfused rows the decoder recorded no indexed LDS activity, and the BF16 GEMM recorded positive indexed activity and zero conflicts.

## Reproduce

The compact and padded variants load the fused source from the pinned revision in `benchmark.py`. The benchmark applies `padding.patch` to a temporary copy.

Run from the repository root with `safetensors` available and a checkpoint containing the six layer 0 projection tensors. The benchmark uses the checkpoint's original FP32 divisor. Each timing run uses seven shuffled batches of three graph replays with GPU events inside the graph. Eager and replay outputs are checked against a BF16 GEMM on independently decoded weights, including a sign-flipped replay and an output guard. Preparation has a separate median over nine warmed eager GPU-event measurements. Data transfer, compilation and weight preparation are outside the forward timings. [First timing samples](timings.json) · [Repeat samples](repeat.json)

```bash
exp=experiments/nvfp4-staging
pixi run --locked python "$exp/benchmark.py" "$checkpoint" --output /tmp/nvfp4-first.json
pixi run --locked python "$exp/benchmark.py" "$checkpoint" --seed 20261204 --output /tmp/nvfp4-repeat.json
pixi run --locked rocprofv3 --selected-regions --kernel-rename --marker-trace \
  --output-format csv --output-directory /tmp/nvfp4-counters --output-file lesson04 \
  --pmc 'SQC_LDS_BANK_CONFLICT_sum SQC_LDS_IDX_ACTIVE_sum SQ_INSTS_LDS_sum LDSBankConflict' \
  -- python "$exp/benchmark.py" "$checkpoint" --profile
```
