# R9700 · Five WMMA row fragments at M=65–80

[Paired layer times](gfx1201-vllm-panel.csv) · [Samples and ISA metadata](gfx1201-vllm-panel.json.gz) · [Search](gfx1201-vllm-panel-search.json.gz) · [Previous selector](pipeline.md)

## How the tile works

At M=65 the previous selector rounded up to 96 rows. Its four waves formed a 2 × 2 grid, each computing 48 rows and 32 columns. The new tile covers 80 × 64 outputs. Each wave owns all 80 rows and 16 columns, so the work per wave goes from six WMMA fragments to five. The workgroup still has 128 threads.

This path uses K128 stages, keeps both operands in swizzled LDS and loads two neighboring groups of 16 packed weights per copy. It skips the barrier after consuming the final stage because no later stage overwrites the buffer. Intermediate stages keep their barriers. The compiler was sensitive to that last barrier. Keeping it caused five of the 17 model builds to spill on FlyDSL 0.5.5. Skipping it kept all tested variants of the selected schedule spill-free.

The selector applies this to the BF16 conversion path at M=65–80 when N is a multiple of 64, K is a multiple of 256, both are at least 2048 and each existing split has complete K128 stages. It preserves the unmerged gate exception. At N=2048, four K partitions require K divisible by 512. The selector uses weight hint 1 through N=8192 and K=8192, and hint 5 if either dimension is larger. Conversion, packed weight format, K partitions, accumulation order and launch count stay the same. Prepared FP8 input keeps its previous schedule.

## Complete layer measurements

Each R9700 captured both selectors in opposite order to the other card. Each graph includes BF16 conversion, projection and any split-K reduction. It alternates two BF16 inputs and rotates at least 128 MiB of packed weights and scales. After three warmups we shuffled the order in 13 rounds, giving each graph one untimed replay before three timed replays. We take the median time ratio per card, the median across cards and the geometric mean across shapes. Negative changes mean lower latency.

The hardware reference uses 640 GB/s and 383 TFLOP/s. The fused reference uses the measured bandwidth and register-only throughput of FP8 WMMA with NVFP4 decode and scaling on each card. Both use the larger of the bandwidth and compute times. Percentages below are medians of per-shape efficiencies.

The model rows cover 17 projections at six additional batch sizes. Boundary rows vary width, K depth and partitioning. Controls include M=64, M=81, N below 2048 and a K depth that does not divide evenly into four K128 partitions.

| FlyDSL | Cases | Faster on both cards | Layer time | Median hardware | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Model | 102/102 | -14.24% | 59.1% → 69.7% | 64.5% → 74.4% | 0 → 11 |
| 0.4.1 | Boundary | 69/69 | -14.24% | 54.5% → 62.6% | 58.0% → 67.7% | 0 → 4 |
| 0.4.1 | Control | 12/40 | -0.03% | 61.8% → 61.8% | 72.6% → 72.4% | 4 → 4 |
| 0.5.5 | Model | 102/102 | -13.13% | 60.8% → 71.1% | 66.2% → 76.3% | 0 → 14 |
| 0.5.5 | Boundary | 69/69 | -12.71% | 54.8% → 62.4% | 58.3% → 67.2% | 0 → 3 |
| 0.5.5 | Control | 9/40 | +0.02% | 62.1% → 62.0% | 72.8% → 72.9% | 3 → 4 |

### By batch size for the model projections

| FlyDSL | M | Faster on both cards | Layer time | Median hardware | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 65 | 17/17 | -14.52% | 58.9% → 69.2% | 59.6% → 70.0% | 0 → 0 |
| 0.4.1 | 68 | 17/17 | -14.37% | 60.2% → 70.2% | 60.9% → 71.9% | 0 → 0 |
| 0.4.1 | 72 | 17/17 | -14.09% | 61.1% → 72.1% | 65.3% → 77.2% | 0 → 2 |
| 0.4.1 | 76 | 17/17 | -13.95% | 60.9% → 71.4% | 68.9% → 80.1% | 0 → 2 |
| 0.4.1 | 79 | 17/17 | -14.20% | 58.5% → 68.9% | 69.4% → 80.5% | 0 → 3 |
| 0.4.1 | 80 | 17/17 | -14.30% | 58.3% → 68.5% | 68.3% → 80.3% | 0 → 4 |
| 0.5.5 | 65 | 17/17 | -13.44% | 59.3% → 70.5% | 60.0% → 71.3% | 0 → 0 |
| 0.5.5 | 68 | 17/17 | -13.30% | 60.8% → 71.8% | 62.4% → 73.6% | 0 → 0 |
| 0.5.5 | 72 | 17/17 | -12.91% | 63.3% → 73.9% | 67.9% → 78.4% | 0 → 2 |
| 0.5.5 | 76 | 17/17 | -12.81% | 61.3% → 71.7% | 70.8% → 81.1% | 0 → 3 |
| 0.5.5 | 79 | 17/17 | -13.06% | 59.7% → 70.1% | 69.5% → 81.8% | 0 → 4 |
| 0.5.5 | 80 | 17/17 | -13.26% | 59.2% → 69.8% | 70.2% → 82.5% | 0 → 5 |

### Selected model projections at M=80

Each time is the median across the two per-card medians, in microseconds.

| Projection | N × K | FlyDSL 0.4.1 | FlyDSL 0.5.5 | Hardware after, 0.5.5 | Fused after, 0.5.5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 22.76 → 20.22 | 21.99 → 20.26 | 54.3% | 57.8% |
| Qwen3.8-27B full attention QKV | 14336 × 5120 | 114.73 → 98.19 | 113.85 → 97.00 | 71.5% | 84.5% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 144.17 → 120.99 | 141.82 → 120.45 | 69.7% | 82.6% |
| Qwen3.8-27B merged gate/up | 34816 × 5120 | 262.93 → 224.18 | 261.34 → 221.92 | 75.1% | 89.7% |
| Qwen3 32B merged gate/up | 51200 × 5120 | 382.98 → 324.94 | 379.74 → 320.87 | 76.2% | 91.2% |

**The gap to 85% of hardware peak remains.** None of the 102 model cases reached it. The fused reference is more attainable on wide grids. At M=80 the 0.5.5 measurements reach 91.2% on Qwen3 32B merged gate/up and 57.8% on the much smaller Qwen3 30B-A3B QKV. The [original 399 cases](gfx1201-vllm-pipeline-catalog.csv) jump from M=64 to M=128. The extra batch sizes are reported separately so the new measurements cannot change that denominator.

The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md#five-wmma-row-fragments-in-vllm) includes other tile sizes, cache policies, LDS layouts and register budgets.

## Correctness and compiled kernels

We checked 98 selected WMMA builds per compiler across 287 combinations of M, N and K. FlyDSL 0.4.1 used 241 VGPRs. FlyDSL 0.5.5 used 240–250. All reported zero VGPR and SGPR spills, zero private segment bytes and no scratch loads or stores. Signed inputs produced exact expected outputs, intact output and counter guards, and the expected split-K counter values. The ISA contained the selected load hints.

Each graph comparison checked the last layer's output for finiteness and bitwise equality with the previous selector. An independent reference decoded sampled columns and used FP32 matrix multiplication with the same quantized inputs. The maximum relative L2 error across 844 comparisons was below 0.00181.

The targeted vLLM suite passed 114 cases. Dynamic full-graph capture with the eager backend matched exact expected outputs for 253 calls, including all M from 64 through 81 on two additional grids and a prefill check at M=8196. The Qwen3-4B smoke test reproduced the previous FlyDSL result of 1.577625 negative log-likelihood and 68.16% top-1 accuracy. Its 256-token sequences exercise the existing prefill path.

The [next comparison](band.md) evaluates wider grids at M=49–64. To reproduce the five-fragment selector from that checkout, apply its [control patch](band-control.patch) first.

## Verification and reproduction

Run `python panel_results.py` in this directory to check the archived trials and regenerate the comparison CSV. For live measurements use a separate absolute `run` directory per FlyDSL version. Set `vllm` to this version of the checkout and `weights` to the [checkpoint directory](README.md#reproduce). The [control patch](panel-control.patch) restores the previous code in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/panel-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --panel
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_panel.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Use `python panel_results.py --backend "$backend" --data "$run041" "$run055"` to import new samples and replace the archive. The graph runs use two R9700s and Python 3.13.
