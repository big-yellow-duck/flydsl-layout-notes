# R9700 · Cache hints for packed weights and scales

[Paired timings](gfx1201-vllm-cache.csv) · [399-case catalog](gfx1201-vllm-cache-catalog.csv) · [Time budgets](gfx1201-vllm-cache-budgets.csv) · [Trials and ISA metadata](gfx1201-vllm-cache.json.gz) · [Search](gfx1201-vllm-cache-search.json.gz) · [Previous selector](arrivals.md)

## Complete BF16 layer on two R9700s

Both GPUs ran both selectors on every case, including the 19 model projections at 21 batch sizes, eight extra batch sizes for the 17 wider projections and five more around M=1024–1280 on six of them. Each GPU captured the two variants in the opposite order to the other GPU. Every graph includes dynamic FP8 conversion. Each replay alternates two inputs and cycles through at least 128 MiB of logical weights and scales. After three warmup rounds, 13 rounds randomly order the pair. Each variant runs one untimed replay immediately before its own event pair, followed by three measured replays through M=128 or one for larger batches. This limits cache effects from the preceding variant.

The table takes the median of the paired latency ratios within each GPU, the median across GPUs and the geometric mean across shapes. Negative changes mean less time. The control rows use the same kernels on both sides and show run-to-run variation.

| FlyDSL | Cases | Faster | Faster on both GPUs | Time change | Worst change at M × N × K |
| --- | --- | ---: | ---: | ---: | --- |
| 0.4.1 | Catalog | 275/399 | 195 | −0.49% | +0.87% at 256 × 34816 × 5120 |
| 0.4.1 | Catalog changes | 140/144 | 137 | −1.34% | +0.49% at 128 × 8192 × 3840 |
| 0.4.1 | Catalog controls | 135/255 | 58 | +0.00% | +0.87% at 256 × 34816 × 5120 |
| 0.4.1 | M=17–64 incl. extra sizes | 118/119 | 116 | −1.49% | +0.16% at 64 × 8192 × 3840 |
| 0.4.1 | All changed sizes | 290/298 | 280 | −1.44% | +0.49% at 128 × 8192 × 3840 |
| 0.5.5 | Catalog | 264/399 | 203 | −0.49% | +1.40% at 256 × 16384 × 3072 |
| 0.5.5 | Catalog changes | 143/144 | 141 | −1.33% | +0.06% at 128 × 5120 × 6144 |
| 0.5.5 | Catalog controls | 121/255 | 62 | −0.02% | +1.40% at 256 × 16384 × 3072 |
| 0.5.5 | M=17–64 incl. extra sizes | 118/119 | 114 | −1.43% | +0.22% at 48 × 51200 × 5120 |
| 0.5.5 | All changed sizes | 291/298 | 279 | −1.43% | +0.22% at 48 × 51200 × 5120 |

For the actual effect of this change, compare the two selectors within this run. Previous reports combined timings from several sessions and sometimes used a single GPU per projection. The additional warmup before each timing also changes the comparison with older measurements.

| FlyDSL | Changed shapes | Count | Faster | Time change |
| --- | --- | ---: | ---: | ---: |
| 0.4.1 | Fused WMMA | 17 | 17 | −2.24% |
| 0.4.1 | Register WMMA, M≤16 | 64 | 64 | −0.54% |
| 0.4.1 | M=17–32 | 34 | 34 | −1.82% |
| 0.4.1 | M=33–64 | 85 | 84 | −1.36% |
| 0.4.1 | M=65–128 | 68 | 61 | −1.18% |
| 0.4.1 | M=129–512 | 6 | 6 | −3.62% |
| 0.4.1 | M=1024–1280 | 24 | 24 | −3.15% |
| 0.5.5 | Fused WMMA | 17 | 17 | −2.31% |
| 0.5.5 | Register WMMA, M≤16 | 64 | 64 | −0.56% |
| 0.5.5 | M=17–32 | 34 | 34 | −1.78% |
| 0.5.5 | M=33–64 | 85 | 84 | −1.28% |
| 0.5.5 | M=65–128 | 68 | 62 | −1.22% |
| 0.5.5 | M=129–512 | 6 | 6 | −3.20% |
| 0.5.5 | M=1024–1280 | 24 | 24 | −3.19% |

## Checking the small regressions

The [repeat trials](gfx1201-vllm-cache-repeat.json.gz) cover M=64, 97 and 128 for the two N × K pairs with the worst changed catalog case on each compiler. Each GPU ran four fresh seeds and alternated capture order. At M=128, N=8192, K=3840 on 0.4.1, the first comparison showed a 0.49% slowdown. The median of the eight repeats showed a 0.60% gain, with all eight faster. At M=128, N=5120, K=6144 on 0.5.5, the initial 0.06% slowdown became a 0.19% gain, with five of eight faster. Neither slowdown reproduced consistently, so both shapes keep the shared rule. The catalog retains the original measurements.

## What the selector changes

The separate WMMA kernel already uses one `right_cache_modifier` for packed weights and group scales. The selector reuses it on aligned BF16 conversions where N is a multiple of 64 and at least 2048. It preserves the separate unmerged gate schedule. Modifier 1 emits `TH_LOAD_NT` and modifier 5 emits `TH_LOAD_RT_NT`. Neither changes the vector width. The tests measure elapsed time and check the emitted instructions. They do not measure cache hit rates.

| M | Policy for separate WMMA |
| --- | --- |
| 1–16 | Use 5 with register staging. |
| 17–32 | Use 1 below 30,720 outputs and 5 from there. |
| 33–64 | Use 1 below 20,480 outputs and 5 from there. |
| 65–96 | Use 1 on the existing streaming split-K tiles and 5 elsewhere. |
| 97–128 | Use 5. |
| 129–512 | Use 5 for K from 12,288 through 17,408. |
| 1024–1280 | Use 5 when N and K are both at most 8192. |

For **fused conversion and WMMA**, four-row K=8192 tiles with N≥1024 and eight-row K=2048 tiles use buffer loads with hint 1. The 32-column K=7168 tiles through N=1024 use hint 5. The selector still chooses dot or WMMA at the same batch sizes.

The remaining routes keep the previous policy. Workgroup dimensions, K splitting, weight layout, FP8 conversion, accumulation order and graph node count stay the same. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md#weight-cache-hints-in-vllm) covers the crossover tests, alternate split-K partitions and output stores.

## Roofline coverage

The [ideal reference](README.md#roofline-definitions) uses 640 GB/s and 383 TFLOP/s. The fused reference uses each card's measured streaming bandwidth and throughput with lookup and group scaling. Both use the same logical bytes and work. Percentages below are medians of per-shape efficiencies. Each count shows how many shapes reach at least 85% of the respective roof. Independent time medians need not give the same change as the paired ratios.

| FlyDSL | M | Cases | Ideal | Fused | ≥85% ideal | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1–8 | 152 | 89.9% → 90.2% | 90.9% → 91.3% | 118 → 118 | 120 → 120 | −22.53% |
| 0.4.1 | 9–16 | 76 | 89.3% → 90.0% | 90.3% → 91.0% | 52 → 52 | 57 → 56 | −20.63% |
| 0.4.1 | 32 | 19 | 86.4% → 89.0% | 87.3% → 90.1% | 10 → 11 | 11 → 11 | −30.68% |
| 0.4.1 | 64 | 19 | 78.5% → 79.6% | 79.4% → 80.5% | 1 → 2 | 2 → 3 | −32.84% |
| 0.4.1 | 128 | 19 | 48.0% → 49.0% | 87.6% → 88.5% | 0 → 0 | 11 → 12 | −32.88% |
| 0.4.1 | 256–8192 | 114 | 36.0% → 36.1% | 96.0% → 96.1% | 0 → 0 | 99 → 100 | −14.98% |
| 0.4.1 | All | 399 | 81.0% → 82.5% | 91.2% → 92.2% | 181 → 183 | 300 → 302 | −21.58% |
| 0.5.5 | 1–8 | 152 | 90.0% → 90.3% | 91.0% → 91.4% | 118 → 118 | 120 → 120 | −22.66% |
| 0.5.5 | 9–16 | 76 | 89.3% → 90.1% | 90.3% → 91.1% | 53 → 53 | 56 → 56 | −20.68% |
| 0.5.5 | 32 | 19 | 86.4% → 89.2% | 87.4% → 90.2% | 10 → 11 | 11 → 11 | −30.91% |
| 0.5.5 | 64 | 19 | 77.6% → 78.6% | 78.4% → 79.5% | 2 → 2 | 2 → 2 | −32.59% |
| 0.5.5 | 128 | 19 | 47.8% → 49.4% | 87.1% → 89.7% | 0 → 0 | 10 → 11 | −27.00% |
| 0.5.5 | 256–8192 | 114 | 35.7% → 35.8% | 94.9% → 95.3% | 0 → 0 | 100 → 101 | −12.62% |
| 0.5.5 | All | 399 | 80.6% → 82.1% | 90.9% → 91.4% | 183 → 184 | 299 → 301 | −20.70% |

On 0.4.1, 183 cases reached 85% of ideal. For 14 others the target time was below the measured graph control. Another 125 would require more throughput than the register-only lookup and scaling loop sustained. The remaining 77 missed despite passing both checks.

On 0.5.5, 184 cases reached 85% of ideal. For 14 others the target time was below the measured graph control. Another 125 would require more throughput than the register-only lookup and scaling loop sustained. The remaining 76 missed despite passing both checks.

The most frequent misses against 85% of the fused reference on 0.4.1 were Qwen3.8-27B Linear attention BA (21/21), DeepSeek-V3 standalone KV-A (21/21), SmolLM2-1.7B MLP down (16/21), Qwen3 30B-A3B QKV (16/21).

The most frequent misses against 85% of the fused reference on 0.5.5 were DeepSeek-V3 standalone KV-A (21/21), Qwen3.8-27B Linear attention BA (20/21), SmolLM2-1.7B MLP down (16/21), Qwen3 30B-A3B QKV (16/21).

The dispatch and compute checks estimate the cost of the current path. The graph control and the compute probe are measurements, so neither establishes a hard limit on other implementations. The draft comparison uses archived timings from the initial run.

## M=64 by projection

| Projection | N × K | FlyDSL | Time in µs | Paired change | Ideal | Fused |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 0.4.1 | 24.08 → 23.81 | −1.11% | 69.8% → 70.6% | 70.6% → 71.4% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 0.5.5 | 24.02 → 23.79 | −0.82% | 69.9% → 70.6% | 70.7% → 71.4% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 0.4.1 | 68.29 → 67.90 | −0.84% | 81.0% → 81.5% | 81.9% → 82.4% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 0.5.5 | 70.42 → 70.08 | −0.69% | 78.6% → 78.9% | 79.4% → 79.8% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 0.4.1 | 17.20 → 16.88 | −1.85% | 61.9% → 63.1% | 62.6% → 63.8% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 0.5.5 | 17.58 → 17.22 | −2.26% | 60.6% → 61.9% | 61.3% → 62.6% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 0.4.1 | 40.01 → 39.71 | −0.84% | 74.7% → 75.3% | 75.6% → 76.2% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 0.5.5 | 40.39 → 40.19 | −0.72% | 74.0% → 74.4% | 74.9% → 75.3% |
| Mistral NeMo MLP down | 5120 × 14336 | 0.4.1 | 84.76 → 82.88 | −2.23% | 80.7% → 82.5% | 81.6% → 83.5% |
| Mistral NeMo MLP down | 5120 × 14336 | 0.5.5 | 84.94 → 84.37 | −0.72% | 80.6% → 81.1% | 81.5% → 82.0% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 0.4.1 | 102.33 → 99.64 | −2.60% | 81.0% → 83.2% | 81.9% → 84.1% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 0.5.5 | 104.63 → 102.06 | −2.28% | 79.2% → 81.2% | 80.1% → 82.1% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 0.4.1 | 192.11 → 181.58 | −5.27% | 80.7% → 85.4% | 81.6% → 86.4% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 0.5.5 | 196.03 → 187.28 | −4.13% | 79.1% → 82.8% | 80.0% → 83.8% |
| Llama 3.1 8B QKV | 6144 × 4096 | 0.4.1 | 33.54 → 33.09 | −1.12% | 72.1% → 73.1% | 72.9% → 73.9% |
| Llama 3.1 8B QKV | 6144 × 4096 | 0.5.5 | 34.22 → 33.93 | −0.84% | 70.7% → 71.3% | 71.5% → 72.1% |
| Qwen3 14B QKV | 7168 × 5120 | 0.4.1 | 46.21 → 45.63 | −1.13% | 75.2% → 76.1% | 76.0% → 77.0% |
| Qwen3 14B QKV | 7168 × 5120 | 0.5.5 | 46.35 → 45.95 | −0.87% | 74.9% → 75.6% | 75.8% → 76.5% |
| Gemma 3 12B text QKV | 8192 × 3840 | 0.4.1 | 41.24 → 41.22 | +0.16% | 72.9% → 72.9% | 73.7% → 73.8% |
| Gemma 3 12B text QKV | 8192 × 3840 | 0.5.5 | 42.19 → 41.85 | −0.77% | 71.3% → 71.8% | 72.1% → 72.7% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 0.4.1 | 265.82 → 260.82 | −2.52% | 80.5% → 82.1% | 81.4% → 83.0% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 0.5.5 | 273.57 → 268.04 | −1.63% | 78.2% → 79.8% | 79.1% → 80.7% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 0.4.1 | 87.59 → 86.34 | −1.48% | 78.1% → 79.3% | 79.0% → 80.2% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 0.5.5 | 88.22 → 87.36 | −1.10% | 77.6% → 78.3% | 78.4% → 79.2% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 0.4.1 | 60.97 → 60.44 | −0.53% | 78.9% → 79.6% | 79.8% → 80.5% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 0.5.5 | 60.88 → 60.44 | −0.97% | 79.1% → 79.7% | 80.0% → 80.6% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 0.4.1 | 99.40 → 98.10 | −1.14% | 78.5% → 79.6% | 79.4% → 80.5% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 0.5.5 | 101.06 → 99.25 | −1.43% | 77.2% → 78.6% | 78.1% → 79.5% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 0.4.1 | 133.22 → 132.38 | −0.62% | 82.4% → 82.9% | 83.3% → 83.9% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 0.5.5 | 133.04 → 132.39 | −0.58% | 82.5% → 82.9% | 83.5% → 83.9% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 0.4.1 | 191.28 → 189.92 | −0.69% | 86.1% → 86.7% | 87.1% → 87.7% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 0.5.5 | 192.47 → 190.62 | −0.82% | 85.6% → 86.4% | 86.5% → 87.4% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 0.4.1 | 284.49 → 284.62 | −0.13% | 85.0% → 84.9% | 85.9% → 85.9% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 0.5.5 | 282.63 → 280.60 | −0.71% | 85.5% → 86.1% | 86.5% → 87.1% |

## Correctness and register use

FlyDSL 0.4.1 emitted 100 changed kernels for 298 shapes. Peak register counts were 226 VGPRs and 46 SGPRs. Maximum sampled relative L2 error was 0.002270.

FlyDSL 0.5.5 emitted 100 changed kernels for 298 shapes. Peak register counts were 253 VGPRs and 46 SGPRs. Maximum sampled relative L2 error was 0.002270.

Every audited kernel emitted the requested load hint and reported zero VGPR and SGPR spills, zero private segment bytes and zero scratch operations. Signed inputs produced exact expected outputs with intact guards. Global split-K counters reached the selected split count. Each timed comparison checked the final graph output bit for bit against the previous selector and sampled an independent FP32 reference. The archives include all timing samples, schedules and source hashes.

The selected vLLM tests passed 114 cases. A dynamic full-graph check with the eager backend matched exact expected outputs on 807 calls through M=8196. The Qwen3-4B smoke test used 16 sequences of 256 tokens. The previous and current FlyDSL runs both produced a negative log-likelihood of 1.577625 and 68.16% top-1 accuracy.

The [next comparison](pipeline.md) measures BF16 conversion and KV-A reads with two input buffers and with rotating inputs. To reproduce this version from that checkout, apply its [control patch](pipeline-control.patch) first.

## Verification and reproduction

Run `python cache_results.py` in this directory to check the archived trials and regenerate the three CSV files. For live measurements use a separate absolute `run` directory per FlyDSL version. Set `vllm` to this version of the checkout and `weights` to the [checkpoint directory](README.md#reproduce). The [control patch](cache-control.patch) restores the previous code in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/cache-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_cache.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Use `python cache_results.py --backend "$backend" --data "$run041" "$run055"` to import new samples and replace the archive. The graph runs use two R9700s and Python 3.13.
