# R9700 · Streaming weight reads in fused WMMA

[Paired graph times](gfx1201-vllm-short-reads.csv) · [Updated 399 cases](gfx1201-vllm-short-reads-catalog.csv) · [Time budgets](gfx1201-vllm-short-reads-budgets.csv) · [Samples and ISA metadata](gfx1201-vllm-short-reads.json.gz) · [Previous selector](peaks.md)

In a short batch, a fused WMMA workgroup converts BF16 activations and projects a tile of output columns. Each 32-bit scale read supplies four FP8 scales, one per K16 step. Each lane consumes four 32-bit weight words in those steps. That makes the scale buffer one eighth the size of the weight buffer.

On a subset of these tiles the selector now uses a different non-temporal hint for packed weights. Scale reads retain their previous hint. Both still use 32-bit buffer loads. The generated ISA changes the weight instructions from `TH_LOAD_NT_HT` to `TH_LOAD_NT`. The kernel keeps the existing WMMA fragments, input conversion, group scaling order, launch count and tile choices.

## Selection rule

On the existing fused BF16 path, use non-temporal weight reads for K from 3840 through 6144 when N is divisible by 1024 and the packed weight matrix occupies at least 12 MiB and less than 18 MiB, excluding scales. For a 32-column tile that alignment fills groups of 32 workgroups. For a 16-column tile it fills groups of 64. The [boundary experiments](../../../../../../../experiments/nvfp4-rdna4/README.md#weight-reads-in-fused-short-wmma) explain the size limits.

| K | Selected output widths N | Model example |
| ---: | --- | --- |
| 3840 | 7168, 8192, 9216 | Gemma 3 12B text QKV |
| 4096 | 6144, 7168, 8192 | Llama 3.1 8B QKV |
| 5120 | 5120, 6144, 7168 | Qwen3 14B QKV |
| 6144 | 4096, 5120 | Qwen3.8-27B attention output |

These tiles are active for M=3–16. The final test uses every one of the 154 combinations and 68 controls, including adjacent widths, M=1, 2 and 17, and other K depths. A prequantized FP8 input still uses the same core as before.

## Two working sets

We tested both policies at two rotation sizes. The [original benchmark](README.md) rotates at least 128 MiB of packed weights and scales. About 14 MiB of that is scale data. A second rotation uses at least 1 GiB, of which about 114 MiB is scale data. The larger rotation tests whether the gain depends on scale reuse. We measured graph time and checked assembly. We did not measure cache hit rates.

Each R9700 runs every case on both selectors, alternating two BF16 inputs. The GPUs reverse graph capture order. Switching rotations also reverses capture order. We use 12 warmup rounds for 128 MiB and six for 1 GiB, followed by 13 paired rounds. Each round shuffles the order, settles each graph with one replay, then times three replays. We take the median of the paired ratios per GPU and then across GPUs. Group changes are geometric means. Negative values mean shorter layer time.

| FlyDSL | Cases | Faster at 128 MiB | Both GPUs | Time | Faster at 1 GiB | Both GPUs | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Eight rows | 66/66 | 66/66 | -7.41% | 66/66 | 64/66 | -1.00% |
| 0.4.1 | 16 rows | 88/88 | 88/88 | -3.96% | 88/88 | 83/88 | -0.70% |
| 0.4.1 | All changed | 154/154 | 154/154 | -5.46% | 154/154 | 147/154 | -0.83% |
| 0.4.1 | Changed catalog | 40/40 | 40/40 | -6.07% | 40/40 | 40/40 | -0.92% |
| 0.4.1 | Controls | 35/68 | 21/68 | -0.01% | 32/68 | 14/68 | 0.00% |
| 0.5.5 | Eight rows | 66/66 | 66/66 | -7.61% | 66/66 | 59/66 | -1.00% |
| 0.5.5 | 16 rows | 88/88 | 88/88 | -4.13% | 87/88 | 81/88 | -0.65% |
| 0.5.5 | All changed | 154/154 | 154/154 | -5.64% | 153/154 | 140/154 | -0.80% |
| 0.5.5 | Changed catalog | 40/40 | 40/40 | -6.18% | 40/40 | 39/40 | -0.94% |
| 0.5.5 | Controls | 28/68 | 19/68 | 0.00% | 26/68 | 12/68 | +0.02% |

With the 128 MiB rotation both GPUs were faster on all 154 changed shapes, for both compilers. With 1 GiB, the only slowdown across the two cards was 0.09% on 0.5.5 at M=16, N=9216, K=3840. The GPUs disagreed on this shape. The 90th percentile of absolute changes for the 68 controls was 0.19% in the same run. No shape slowed down on both cards.

The extra gain at 128 MiB is consistent with the smaller scale working set staying in cache. For a stream of many distinct layers, the 1 GiB results are a more conservative estimate. Across the 40 affected catalog cases the change saved about 0.9% there. All 40 reached at least 85% of the hardware roof at 128 MiB, up from 25 on 0.4.1 and 28 on 0.5.5 in the paired control. At 1 GiB the count rose from 37 to 39 with each compiler.

## Model projections

The hardware percentages below use 640 GB/s and 383 TFLOP/s. They include BF16 input conversion. Each projection contributes ten token counts from M=3 through M=16. Each percentage is the median across those counts. The two time columns give paired changes. Qwen3.8-27B uses checkpoint weights. The other three projections use seeded synthetic NVFP4 weights at the model dimensions.

| FlyDSL | Projection | 128 MiB | 1 GiB | Hardware at 128 MiB | Hardware at 1 GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | Gemma 3 12B text QKV | -6.42% | -1.06% | 86.2% → 94.3% | 87.6% → 88.7% |
| 0.4.1 | Llama 3.1 8B QKV | -6.37% | -0.84% | 84.7% → 90.7% | 86.0% → 86.7% |
| 0.4.1 | Qwen3 14B QKV | -5.64% | -0.65% | 88.4% → 94.8% | 89.1% → 89.7% |
| 0.4.1 | Qwen3.8-27B Attention output | -5.84% | -1.12% | 85.4% → 90.2% | 86.2% → 87.1% |
| 0.4.1 | All changed | -6.07% | -0.92% | 85.6% → 91.0% | 86.5% → 87.3% |
| 0.5.5 | Gemma 3 12B text QKV | -6.84% | -1.25% | 87.0% → 94.7% | 88.3% → 89.4% |
| 0.5.5 | Llama 3.1 8B QKV | -6.52% | -0.77% | 84.8% → 91.0% | 85.9% → 86.6% |
| 0.5.5 | Qwen3 14B QKV | -5.78% | -0.60% | 88.3% → 96.1% | 89.6% → 90.0% |
| 0.5.5 | Qwen3.8-27B Attention output | -5.58% | -1.15% | 85.5% → 89.9% | 86.7% → 87.8% |
| 0.5.5 | All changed | -6.18% | -0.94% | 86.1% → 91.4% | 87.3% → 88.2% |

At M=16 on FlyDSL 0.5.5, Llama 3.1 8B QKV fell from 27.08 to 25.80 µs with the smaller rotation and from 26.72 to 26.51 µs with the larger rotation. The latter corresponds to 84.7% → 85.4% of the hardware roof. The Qwen3 14B QKV projection on 0.5.5 and Gemma 3 12B QKV on 0.4.1 remained below 85% at 1 GiB, reaching 84.4% and 84.8% respectively at M=16.

SmolLM2 down (N=2048, K=8192) retains the previous kernel. The weight hint slowed its eight-row tile in [screening](../../../../../../../experiments/nvfp4-rdna4/README.md#separating-cache-effects).

## Catalog coverage

The table uses the original 128 MiB minimum rotation. It replaces the 40 affected cases per compiler and carries 359 forward from the [full sweep](gfx1201-vllm-peaks-full.csv). The `source` and `gpu` fields identify each measurement. The new cases combine measurements from both GPUs. The earlier sweep used one GPU per shape. Comparisons with the original draft include run-to-run variation and all earlier optimizations.

The fused reference uses measured streaming bandwidth and a register-only loop that includes lookup and scaling. See the [roofline definitions](README.md#roofline-definitions) and the [limits of the hardware comparison](peaks.md#distance-to-85).

| FlyDSL | M | Cases | Median hardware | ≥85% hardware | Median fused | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1–16 | 228 | 91.6% | 179 | 92.6% | 180 | -22.63% |
| 0.4.1 | 32 | 19 | 89.7% | 11 | 90.7% | 13 | -31.24% |
| 0.4.1 | 64 | 19 | 84.5% | 7 | 85.5% | 10 | -35.32% |
| 0.4.1 | 128 | 19 | 49.7% | 0 | 90.3% | 13 | -34.07% |
| 0.4.1 | 256–8192 | 114 | 36.4% | 1 | 95.8% | 101 | -16.13% |
| 0.4.1 | All | 399 | 84.8% | 198 | 93.0% | 317 | -22.53% |
| 0.5.5 | 1–16 | 228 | 91.6% | 179 | 92.7% | 180 | -22.86% |
| 0.5.5 | 32 | 19 | 90.0% | 12 | 91.0% | 13 | -31.36% |
| 0.5.5 | 64 | 19 | 84.4% | 6 | 85.4% | 10 | -35.83% |
| 0.5.5 | 128 | 19 | 51.3% | 0 | 93.6% | 14 | -29.80% |
| 0.5.5 | 256–8192 | 114 | 36.6% | 1 | 96.8% | 102 | -14.97% |
| 0.5.5 | All | 399 | 84.5% | 198 | 93.2% | 319 | -22.16% |

The previous full run had 193 cases at or above 85% of the hardware roof on 0.4.1 and 191 on 0.5.5. The refreshed catalog has 198 on both. This difference is smaller than the change in the paired comparison because the control timings differ between runs.

Of the 201 cases still below the target on each compiler, 125 would need the whole layer to finish faster than the measured register-only loop and 14 have less time than the measured graph dispatch. These are empirical comparisons. The remaining 62 include narrow projections and M=64 shapes. For M=256–8192, median throughput exceeds 95% of the measured fused reference while reaching about 36% of the hardware roof.

## Checks

* On each FlyDSL version we compared 24 pairs of compiled kernels across the 11 matrix sizes. At K=6144 the eight-row kernel has two input widths. The new kernels used four `TH_LOAD_NT` weight loads per `TH_LOAD_NT_HT` scale load. VGPR counts and LDS sizes were unchanged. VGPR usage ranged from 110 to 211 on 0.4.1 and 81 to 209 on 0.5.5. No compiler reported VGPR or SGPR spills, private segment bytes or scratch instructions.
* All 213 dynamic calls through `torch.compile` with `fullgraph=True` and the eager backend produced the expected output. We also checked automatic backend selection, strict quantization and explicit FlyDSL dispatch.
* The Qwen3-4B smoke test with 252 converted linear layers reproduced the previous negative log likelihood of 1.577625 and top-1 accuracy of 68.16% across 16 samples. This checks the wider backend. The paired tests exercise the specific tiles changed here.
* All 1,776 paired output checks matched the previous selector bit for bit across 222 cases, two GPUs, two rotations and two compilers. Maximum sampled relative L2 error against FP32 accumulation was below 0.00223.
* All 114 selected vLLM tests passed on the local checkout.

The [next comparison](fragment-scale.md) changes two standalone WMMA tiles. To reproduce this version from the next selector, apply the [reverse patch](fragment-scale-control.patch) in a separate copy of the backend’s `rdna4` directory first.

## Reproduce the measurements

Run `python fence_results.py --reads` to check the archived samples and rebuild the three CSVs. For live measurements, use the matching vLLM checkout and a new absolute `run` directory for each FlyDSL version. Set `weights` to the [checkpoint directory](README.md#reproduce). The control patch restores the previous activation kernel in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/short-reads-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --reads
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_reads.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Import the two output directories with `python fence_results.py --reads --backend "$backend" --data "$run041" "$run055"`. This replaces the archived comparison. The measured environment used Python 3.13 and two R9700s.
