# R9700 · Eight-row WMMA and the final workgroup barrier

[Per-shape comparison](gfx1201-vllm-waves.csv) · [Updated catalog](gfx1201-vllm-waves-catalog.csv) · [Graphs and assembly metadata](gfx1201-vllm-waves.json.gz) · [Screening archive](gfx1201-vllm-waves-search.json.gz) · [Previous selector](qkv-pairs.md)

## Changes in vLLM

For M=5–8, the 32-column kernel keeps the original mapping at K=7168 with N > 640. On the other eight-row grids it puts input rows 0–3 in WMMA rows 0–3 and input rows 4–7 in WMMA rows 8–11. Lanes four apart exchange adjacent K16 groups. The other half-wave supplies the second K8 portion of each group. Each lane scales and accumulates **four useful slots instead of eight** per 16-column output fragment. Both halves write their four slots in logical row order. Keeping a stride of 16 rows between waves was more reliable across compilers than reducing it to eight.

For one 64-row tile with four column waves and an unsplit K128 loop, the kernel omits the workgroup barrier after its last read of staged operands when 5120 < N ≤ 12288, K ≥ 4096 and K is divisible by 512. No later stage writes to this storage. The barriers protecting earlier stages and the synchronization for split-K reductions stay in place. On other geometries, removing this last barrier could make scheduling worse. Both decisions use the current tile parameters and add no selector fields. The [boundary trials](gfx1201-vllm-waves-boundaries.json.gz) include the wider rules we rejected.

## Paired HIP graph latency

| FlyDSL | Path | Trials | Faster shapes | Time change | Worst time change |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | Eight-row WMMA | 288 | 106/108 | −2.13% | +0.12% at 8 × 1792 × 2048 |
| 0.4.1 | Final barrier | 380 | 142/142 | −1.17% | −0.49% at 64 × 12288 × 8192 |
| 0.5.5 | Eight-row WMMA | 288 | 101/108 | −1.68% | +0.55% at 8 × 4096 × 2048 |
| 0.5.5 | Final barrier | 380 | 142/142 | −0.76% | −0.21% at 49 × 12288 × 4096 |

The table covers the changed shapes. The CSV also includes 44 control cases per compiler that kept the original code. Shapes are listed as M × N × K. Each trial alternates two BF16 inputs and rotates at least 128 MiB of packed weights and scales. Both R9700s timed every shape with opposite capture orders. The four model projections in the table below use four input seeds per GPU. The other projections use one. Each trial takes 13 randomized pairs of three replays after three warmup rounds. We use the median of the paired latency ratios within and across trials, then a geometric mean across shapes.

## Changes to the 399-case catalog

Only 13 cases per compiler changed. The other 386 keep the measurements from the [previous full run](gfx1201-vllm-qkv-pairs-full.csv). The paired trials below compare fresh timings of both selectors. The catalog’s two `us_to_85` columns show the median time saving each case still needs to reach 85% of the corresponding reference. The µs columns are independent medians. Small changes near 85% can move individual cases across that threshold between runs.

| FlyDSL | Projection | M | Previous µs | New µs | Paired change | Fused before → after | Ideal after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | SmolLM2-1.7B MLP down | 5 | 18.83 | 18.74 | −0.49% | 80.1% → 80.5% | 79.5% |
| 0.4.1 | SmolLM2-1.7B MLP down | 6 | 18.87 | 18.78 | −0.51% | 80.0% → 80.4% | 79.5% |
| 0.4.1 | SmolLM2-1.7B MLP down | 7 | 18.93 | 18.82 | −0.60% | 80.0% → 80.4% | 79.5% |
| 0.4.1 | SmolLM2-1.7B MLP down | 8 | 19.00 | 18.92 | −0.47% | 79.9% → 80.2% | 79.3% |
| 0.4.1 | Qwen3 30B-A3B QKV | 5 | 12.53 | 12.41 | −0.84% | 75.3% → 76.0% | 75.2% |
| 0.4.1 | Qwen3 30B-A3B QKV | 6 | 12.49 | 12.36 | −0.95% | 75.7% → 76.5% | 75.6% |
| 0.4.1 | Qwen3 30B-A3B QKV | 7 | 12.50 | 12.40 | −0.88% | 75.8% → 76.5% | 75.6% |
| 0.4.1 | Qwen3 30B-A3B QKV | 8 | 12.50 | 12.40 | −0.74% | 76.0% → 76.7% | 75.8% |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 5 | 6.94 | 6.84 | −1.44% | 54.7% → 55.4% | 54.8% |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 6 | 6.97 | 6.87 | −1.36% | 54.8% → 55.5% | 54.9% |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 7 | 7.01 | 6.90 | −1.46% | 54.8% → 55.6% | 55.0% |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 8 | 7.06 | 6.94 | −1.73% | 54.7% → 55.7% | 55.1% |
| 0.4.1 | Llama 3.1 8B QKV | 64 | 33.45 | 33.15 | −1.01% | 73.1% → 73.8% | 72.9% |
| 0.5.5 | SmolLM2-1.7B MLP down | 5 | 18.83 | 18.78 | −0.38% | 80.0% → 80.3% | 79.4% |
| 0.5.5 | SmolLM2-1.7B MLP down | 6 | 18.85 | 18.78 | −0.37% | 80.1% → 80.4% | 79.5% |
| 0.5.5 | SmolLM2-1.7B MLP down | 7 | 18.92 | 18.81 | −0.56% | 80.0% → 80.5% | 79.6% |
| 0.5.5 | SmolLM2-1.7B MLP down | 8 | 18.99 | 18.91 | −0.40% | 79.9% → 80.2% | 79.3% |
| 0.5.5 | Qwen3 30B-A3B QKV | 5 | 12.47 | 12.45 | −0.16% | 75.7% → 75.7% | 74.9% |
| 0.5.5 | Qwen3 30B-A3B QKV | 6 | 12.41 | 12.36 | −0.33% | 76.2% → 76.5% | 75.6% |
| 0.5.5 | Qwen3 30B-A3B QKV | 7 | 12.43 | 12.38 | −0.37% | 76.3% → 76.6% | 75.7% |
| 0.5.5 | Qwen3 30B-A3B QKV | 8 | 12.40 | 12.37 | −0.22% | 76.6% → 76.8% | 75.9% |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 5 | 6.89 | 6.83 | −1.48% | 55.0% → 55.6% | 54.9% |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 6 | 6.96 | 6.86 | −1.32% | 54.9% → 55.6% | 55.0% |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 7 | 7.00 | 6.92 | −1.17% | 54.9% → 55.5% | 54.9% |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 8 | 7.04 | 6.94 | −1.46% | 54.9% → 55.7% | 55.0% |
| 0.5.5 | Llama 3.1 8B QKV | 64 | 33.58 | 33.36 | −0.64% | 72.8% → 73.2% | 72.5% |

| FlyDSL | Time across 13 cases | Faster cases | Median fused | Median ideal | ≥85% fused | ≥85% ideal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | −0.96% | 13/13 | 91.2% | 82.6% | 305 → 305 | 186 → 186 |
| 0.5.5 | −0.68% | 13/13 | 91.9% | 82.6% | 304 → 304 | 182 → 182 |

The latest catalog shows 21.34% lower geometric mean layer latency than the [draft](gfx1201-vllm-mixed.csv) on FlyDSL 0.4.1 and 20.72% lower on 0.5.5. Those figures include all prior tuning. The draft timings were taken in a separate run.

**What still misses 85%?** On 0.5.5, four projections account for 73 of the 95 cases below 85% of the fused reference. DeepSeek KV-A accounts for 21, Qwen BA for 20, SmolLM2 down for 16 and Qwen3 30B-A3B QKV for 16. At M=64 only 3 of 19 projections reach the target. Llama 3.1 8B QKV still needs to save 4.62 µs at that batch size. The narrowest shapes also have tight time budgets. At M=1 the hardware ideal gives Qwen BA just 0.53 µs to reach 85%, compared with about 2.18 µs for the earlier [single-wave graph control](launch.json).

The Qwen3 30B-A3B results on FlyDSL 0.5.5 were close to even in the [independent repeats](../../../../../../../experiments/nvfp4-rdna4/README.md#wmma-barrier-placement-and-eight-row-projections-in-vllm).

The [measured fused reference](README.md#roofline-definitions) includes the LUT decode and K16 scaling in its compute probe. The hardware ideal uses 383 FP8 TFLOP/s and 640 GB/s. Neither reference includes graph dispatch overhead.

## Verification

* Both compilers generated three barrier pairs in each of 43 selected kernels, down from four. The other 12 kernels kept four. Every before/after build passed exact output checks on the selected row sizes. The 95 eight-row widths per compiler all passed at M=5, 6, 7 and 8. The 410 audited builds recorded no VGPR or SGPR spills, private bytes or scratch instructions.
* All paired runs required exact BF16 agreement with the previous implementation. Maximum sampled relative L2 error versus the independently decoded FP32 reference was 0.001928. The diagonal projection check covered every K position on the three eight-row catalog projections, including the FP8 scaling floor and four locations for the peak in the last wave. All 288 checks per compiler matched exactly.
* The targeted vLLM test suite passed 114 cases. A further 235 dynamic full-graph calls with the eager backend matched the expected BF16 output, including M=8196. A separate Qwen3-4B smoke test covered 16 sequences of 256 tokens and reproduced the previous FlyDSL negative log-likelihood of 1.577625.
* The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) records rejected scale layouts, barrier placements and tile widths.

The [next comparison](arrivals.md) changes the narrow dot loads and the split-K workspace. To reproduce this version from that checkout, apply its [control patch](arrivals-control.patch) first.

## Reproduce

Run `python wave_results.py` here to verify the archive and regenerate both CSVs. For live tests set `vllm` to the selected checkout, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a new absolute path for each compiler. Apply the [control patch](waves-control.patch) to a copy of the RDNA 4 backend.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/waves-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_drain.py "$run" 0 1
HIP_VISIBLE_DEVICES=0 python audit_spread.py "$run" 0 1
HIP_VISIBLE_DEVICES=0 python check_wave_rows.py
for mode in spread drain; do
    flags=()
    if [ "$mode" = spread ]; then flags=(--spread); fi
    for i in 0 1; do
        HIP_VISIBLE_DEVICES=$i python repeat_waves.py "$weights" "$run" --index "$i" "${flags[@]}" &
        workers[$i]=$!
    done
    wait "${workers[0]}"
    wait "${workers[1]}"
done
```

Use `python wave_results.py --backend "$backend" --data "$run041" "$run055"` to import the two run directories and replace the archive. K=4864 exercises vLLM’s standard FP8 converter on both sides of the comparison.
