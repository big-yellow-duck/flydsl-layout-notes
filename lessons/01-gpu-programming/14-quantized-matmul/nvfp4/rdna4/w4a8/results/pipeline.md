# R9700 · BF16 reads and KV-A prefill

[Paired measurements](gfx1201-vllm-pipeline.csv) · [399-case catalog](gfx1201-vllm-pipeline-catalog.csv) · [Time budgets](gfx1201-vllm-pipeline-budgets.csv) · [Trials and ISA](gfx1201-vllm-pipeline.json.gz) · [Search](gfx1201-vllm-pipeline-search.json.gz) · [Previous selector](cache.md)

## What changed

The selector uses the existing load policies. Weight layout, vector widths, WMMA tiles, chunk sizes, K partitioning, arithmetic and launch counts stay the same. These changes apply to vLLM's BF16 input path. The prepared FP8 schedules are unchanged.

| Projection | Where | Change |
| --- | --- | --- |
| DeepSeek-V3 KV-A, N=576 and K=7168 | M=17–128 | Use `TH_LOAD_RT_NT` for the packed weights and scales. Use it for FP8 rows too through M=47. |
| DeepSeek-V3 KV-A | M>1792 | In the kernel that projects one chunk and converts the next, use `TH_LOAD_LU` for the next chunk’s BF16 reads. Keep the first conversion as before. |
| Qwen3.8-27B BA, N=96 and K=5120 | M=448–455, 513–1280 and 2049–2687 | Use `TH_LOAD_NT_HT` when the BF16 conversion runs separately. The fused BA grids keep their existing loads. |
| Six other catalog projections | M=512–2048, N=2048–8192 and K≤8192 | Use the same streaming hint when the standalone converter supports K. |

**The weight rotation changed the decision for BA.** The [first full run](gfx1201-vllm-pipeline-ba.json.gz) covered the entire interval from 448 to 2687 for separate conversion. With 24 weight buffers, streaming looked favorable at M=2048. With 486 and two alternating inputs, it cost 2.4% on FlyDSL 0.4.1 and 4.6% on 0.5.5. Rotating the inputs gave a small gain instead. Keep the original reads from 1281 through 2048. We reran all BA measurements with the narrower rule, including 1281, 1344, 2049 and 2112. Other projections reuse their original paired runs after checking the schedules and read policies against the final selector.

The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md#bf16-reads-and-kv-a-prefill-in-vllm) covers the alternate hints, rejected chunk partitions and fused BA variants.

## Complete BF16 layer

Both R9700s ran both selectors on each case. The two-input pattern alternates buffers as in the original catalog. The rotating pattern cycles through `min(layers, max(4, ceil(128 MiB / (2 M K))))` independent BF16 inputs. It tests sensitivity to reuse without assuming that a serving workload has one particular cache state. Both patterns rotate at least 128 MiB of logical packed weights and scales, including 58 copies for KV-A and 486 for BA.

Each card captures the graphs in the opposite order to the other card. HIP events measure the full vLLM layer, including FP8 conversion. After three warmup rounds, each of 13 paired rounds randomly orders the graphs. Each graph gets an untimed replay immediately before its own timed replays, three through M=128 and one above. We take the median of paired time ratios per GPU, the median across GPUs and the geometric mean over cases. Negative changes mean lower latency. Controls use the same policy on both sides.

| FlyDSL | Projection and route | Faster, two | Time, two | Faster, rotating | Time, rotating |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | KV-A, M=17–128 | 14/14 | −2.85% | 13/14 | −7.37% |
| 0.4.1 | KV-A, M>1792 | 32/32 | −3.59% | 31/32 | −0.33% |
| 0.4.1 | BA, separate conversion | 18/18 | −5.26% | 18/18 | −7.44% |
| 0.4.1 | Six other projections | 44/54 | −0.51% | 48/54 | −0.65% |
| 0.4.1 | All changed sizes | 108/118 | −2.37% | 110/118 | −2.45% |
| 0.4.1 | Changed catalog sizes | 21/25 | −1.45% | 22/25 | −1.57% |
| 0.4.1 | Unchanged controls | 18/49 | +0.11% | 21/49 | 0.00% |
| 0.5.5 | KV-A, M=17–128 | 14/14 | −2.08% | 13/14 | −5.87% |
| 0.5.5 | KV-A, M>1792 | 32/32 | −3.66% | 30/32 | −0.40% |
| 0.5.5 | BA, separate conversion | 18/18 | −6.12% | 18/18 | −7.21% |
| 0.5.5 | Six other projections | 49/54 | −0.58% | 48/54 | −0.64% |
| 0.5.5 | All changed sizes | 113/118 | −2.46% | 109/118 | −2.24% |
| 0.5.5 | Changed catalog sizes | 23/25 | −1.50% | 23/25 | −1.39% |
| 0.5.5 | Unchanged controls | 28/49 | −0.02% | 26/49 | −0.02% |

## Selected layer timings

Times are medians in microseconds. Paired ratios can differ slightly from ratios of independently computed medians. The M=2048 BA row is an unchanged control in this run.

| FlyDSL | M × N × K | Two inputs, µs | Time | Rotating inputs, µs | Time |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 1024 × 96 × 5120 | 24.44 → 22.00 | −10.00% | 39.13 → 36.00 | −7.98% |
| 0.4.1 | 2048 × 96 × 5120 | 41.24 → 41.29 | +0.12% | 70.11 → 70.13 | +0.03% |
| 0.4.1 | 32 × 576 × 7168 | 10.66 → 10.08 | −5.51% | 11.04 → 10.06 | −8.81% |
| 0.4.1 | 64 × 576 × 7168 | 12.81 → 12.54 | −2.30% | 13.80 → 12.60 | −8.94% |
| 0.4.1 | 2048 × 576 × 7168 | 183.95 → 171.62 | −6.58% | 186.33 → 184.98 | −0.73% |
| 0.4.1 | 4096 × 576 × 7168 | 341.82 → 329.08 | −3.77% | 342.04 → 340.90 | −0.39% |
| 0.4.1 | 8192 × 576 × 7168 | 628.30 → 626.61 | −0.21% | 628.98 → 627.26 | −0.29% |
| 0.5.5 | 1024 × 96 × 5120 | 24.12 → 21.61 | −10.41% | 39.25 → 35.96 | −8.37% |
| 0.5.5 | 2048 × 96 × 5120 | 39.94 → 40.07 | +0.31% | 70.00 → 70.01 | +0.02% |
| 0.5.5 | 32 × 576 × 7168 | 10.13 → 9.90 | −2.24% | 10.61 → 9.90 | −6.68% |
| 0.5.5 | 64 × 576 × 7168 | 12.68 → 12.40 | −2.25% | 13.44 → 12.46 | −7.78% |
| 0.5.5 | 2048 × 576 × 7168 | 180.66 → 168.76 | −6.64% | 183.28 → 181.67 | −0.85% |
| 0.5.5 | 4096 × 576 × 7168 | 335.44 → 322.08 | −3.96% | 336.28 → 334.54 | −0.49% |
| 0.5.5 | 8192 × 576 × 7168 | 619.54 → 615.46 | −0.82% | 619.69 → 616.73 | −0.03% |

## Regression checks

The worst changes below are the largest paired slowdowns in each group before any repeats. The [additional trials](gfx1201-vllm-pipeline-repeat.json.gz) use four new seeds per card with alternating capture order. They cover the six-projection group wherever either compiler or input pattern showed a slowdown above 0.4%, plus the neighboring M=640 and 896 cases at N=5120 and K=2048. We also repeated M=512, 1024 and 2048 at N=2048 and K=8192 to check the change in roofline coverage. We kept the original results in the catalog.

| FlyDSL | Input pattern | Worst changed case | Worst control |
| --- | --- | --- | --- |
| 0.4.1 | two | +0.78% at 512 × 6144 × 4096 | +1.11% at 511 × 8192 × 3840 |
| 0.4.1 | rotating | +0.63% at 513 × 5120 × 6144 | +0.60% at 1280 × 576 × 7168 |
| 0.5.5 | two | +2.89% at 768 × 5120 × 2048 | +1.01% at 511 × 5120 × 6144 |
| 0.5.5 | rotating | +0.87% at 513 × 8192 × 3840 | +0.35% at 511 × 5120 × 2048 |

At M=768, N=5120 and K=2048 on 0.5.5, the initial 2.89% loss with two inputs became a median 0.26% gain over eight repeats. Four were faster. At M=512, N=6144 and K=4096 on 0.4.1, six repeats won with a median 0.49% gain. Small losses remain on some batches. For example, at M=513, N=6144 and K=4096 on 0.5.5, seven of eight two-input repeats lost, with median time up 0.54%. On 0.4.1 that case improved 0.21%. We kept the common rule across compilers.

## Roofline coverage

The [roofline definitions](README.md#roofline-definitions) use the same logical bytes and work. Ideal assumes 640 GB/s and 383 TFLOP/s. Fused uses each GPU's measured bandwidth and its throughput for FP8 WMMA with LUT decode and K16 scales, 146.73 and 139.93 TFLOP/s. A fused result above 100% means the kernel exceeded this particular probe. The 85% cutoff is a minimum, so a case faster than 95% still counts.

The catalog refreshes only the 25 changed cases per version using the two-input run. The 374 remaining rows retain their [previous measurements](gfx1201-vllm-cache-catalog.csv). The `source` field distinguishes them. Efficiencies below are medians over cases. Time versus the draft uses a geometric mean and spans different sessions. Use the paired results above to isolate this change.

| FlyDSL | M | Cases | Median ideal | Median fused | ≥85% ideal | ≥85% fused | Time vs draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1–16 | 228 | 90.1% | 91.2% | 170 | 176 | −21.90% |
| 0.4.1 | 32 | 19 | 89.0% | 90.1% | 11 | 11 | −30.84% |
| 0.4.1 | 64 | 19 | 79.6% | 80.5% | 2 | 3 | −33.01% |
| 0.4.1 | 128 | 19 | 49.0% | 88.5% | 0 | 12 | −32.92% |
| 0.4.1 | 256–8192 | 114 | 35.9% | 95.8% | 0 | 98 | −14.54% |
| 0.4.1 | All | 399 | 82.5% | 91.3% | 183 | 300 | −21.48% |
| 0.5.5 | 1–16 | 228 | 90.3% | 91.3% | 171 | 176 | −22.00% |
| 0.5.5 | 32 | 19 | 89.2% | 90.2% | 11 | 11 | −30.98% |
| 0.5.5 | 64 | 19 | 78.6% | 79.5% | 2 | 2 | −32.66% |
| 0.5.5 | 128 | 19 | 49.4% | 89.7% | 0 | 11 | −27.06% |
| 0.5.5 | 256–8192 | 114 | 35.8% | 95.1% | 0 | 101 | −12.56% |
| 0.5.5 | All | 399 | 82.1% | 91.4% | 184 | 301 | −20.69% |

**The selector falls short of 85% of ideal on many shapes.** The [time budgets](gfx1201-vllm-pipeline-budgets.csv) show 14 targets below the measured graph dispatch control. Another 125 would require faster arithmetic than the register-only decode and scale loop sustained. Those probes give a practical reference for the existing implementation. Of the remaining cases, 77 on 0.4.1 and 76 on 0.5.5 still miss 85%. M=64 stands out, with only two of 19 projections reaching the ideal target on each compiler.

**Session variation matters.** In the earlier catalog, 302 and 301 cases reached 85% of the fused reference. In this refresh, 300 and 301 did. The paired measurements on the 25 changed shapes show 16 → 16 on 0.4.1 and 17 → 18 on 0.5.5. On 0.4.1 the two cases that dropped below 85% across sessions were both SmolLM2 down, N=2048 and K=8192. At M=512 the previous selector itself measured 79.87% this time versus 88.5% earlier. The new one reached 79.95%. At M=2048 the same comparison was 84.6% versus 87.2% earlier, with 84.8% for the new policy. Repeating those two shapes with new seeds found median gains of 0.65% and 0.31%, respectively.

## Correctness and compiled kernels

Each compiler ran 167 shapes with two input patterns on both GPUs. All 1,336 paired checks returned bitwise-identical finite last outputs. The largest sampled relative L2 error against independently decoded weights was 0.001771 or less. A separate KV-A replay check covered 114 inputs per compiler through M=32768 with changed data, zeros, small values and outliers at chunk boundaries. The worst relative L2 was below 0.001664.

The ISA audit for each version covers four WMMA schedules, 18 BF16 conversion variants and three mixed grids. These used 24–207 VGPRs on 0.4.1 and 24–205 on 0.5.5. Neither compiler emitted register spills, private segment bytes or scratch loads or stores in those builds.

The targeted vLLM tests passed 114 cases. A dynamic full-graph test with the eager backend matched the exact expected outputs on 182 calls through M=12288. The Qwen3-4B smoke test gave the same negative log-likelihood of 1.577625 and top-1 accuracy of 68.16% as the previous FlyDSL selector.

The [next comparison](panel.md) tests five WMMA row fragments at M=65–80. To reproduce this selector from that checkout, apply its [control patch](panel-control.patch) first.

## Verification and reproduction

Run `python pipeline_results.py` in this directory to check the archived trials and regenerate the three CSV files. For live measurements use a separate absolute `run` directory per FlyDSL version. Set `vllm` to this version of the checkout and `weights` to the [checkpoint directory](README.md#reproduce). The [control patch](pipeline-control.patch) restores the previous code in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/pipeline-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
# KV-A uses generated weights. The paired tests also read checkpoint data.
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run" --kv-reads --pipeline
HIP_VISIBLE_DEVICES=0 python audit_pipeline.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_pipeline.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Use `python pipeline_results.py --backend "$backend" --data "$run041" "$run055"` to import new samples and replace the archive. The graph runs use two R9700s and Python 3.13.
