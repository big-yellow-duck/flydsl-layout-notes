# R9700 · Narrow dot reads and 48-row split-K

[Paired timings](gfx1201-vllm-arrivals.csv) · [399-case catalog](gfx1201-vllm-arrivals-catalog.csv) · [Time budgets](gfx1201-vllm-arrivals-budgets.csv) · [Samples and ISA metadata](gfx1201-vllm-arrivals.json.gz) · [Previous selector](waves.md)

## Which shapes benefit?

The vLLM selector keeps the existing workgroup shapes. It changes when narrow dot tiles read their weights and where a 48-row WMMA tile places global split-K partials. Only the Qwen3.8-27B linear attention BA projection at M=1 and M=9 changes in the 399-case catalog. The larger test grid also covers intermediate row counts and neighboring projections.

| FlyDSL | Kernel | Paired trials | Faster shapes | Time change | Worst change at M × N × K |
| --- | --- | ---: | ---: | ---: | --- |
| 0.4.1 | One-column dot | 168 | 78/81 | −3.18% | +1.14% at 1 × 80 × 5632 |
| 0.4.1 | 16-column dot | 236 | 111/112 | −4.74% | +0.11% at 8 × 160 × 4096 |
| 0.4.1 | 48-row split-K | 694 | 213/235 | −0.22% | +0.27% at 33 × 2048 × 7168 |
| 0.5.5 | One-column dot | 168 | 81/81 | −5.83% | −1.08% at 1 × 80 × 5632 |
| 0.5.5 | 16-column dot | 236 | 110/112 | −4.87% | +0.32% at 5 × 160 × 5632 |
| 0.5.5 | 48-row split-K | 694 | 234/235 | −1.72% | +0.03% at 35 × 5120 × 2048 |

Across the 428 shapes, 402 improved on FlyDSL 0.4.1 and 425 on 0.5.5. Geometric mean latency fell 1.99% and 3.34% respectively. The largest regression was 1.14% at M=1, N=80, K=5632 on 0.4.1. Both cards reproduced it. The same shape improved 1.08% on 0.5.5. We kept a single rule across both compilers.

All times cover the complete BF16 layer under HIP graph replay, including dynamic FP8 conversion. Each R9700 ran both implementations in opposite capture orders. A trial alternates two inputs and rotates at least 128 MiB of logical weights and group scales. Qwen BA uses 486 copies. Each trial measures 13 randomized pairs of three graph replays after three warmups. We take the median ratio within each trial, then the median across trials and the geometric mean across shapes. Small changes close to zero can vary between runs.

### Qwen BA at N=96, K=5120

| FlyDSL | M | Previous µs | New µs | Paired change | Ideal before → after | Fused before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1 | 3.174 | 3.131 | −1.38% | 14.1% → 14.3% | 14.3% → 14.5% |
| 0.4.1 | 9 | 4.008 | 3.868 | −3.52% | 14.4% → 15.0% | 14.6% → 15.1% |
| 0.4.1 | 10 | 4.014 | 3.865 | −3.71% | 14.8% → 15.4% | 15.0% → 15.6% |
| 0.5.5 | 1 | 3.190 | 3.102 | −2.77% | 14.1% → 14.5% | 14.2% → 14.6% |
| 0.5.5 | 9 | 4.018 | 3.835 | −4.31% | 14.4% → 15.1% | 14.6% → 15.3% |
| 0.5.5 | 10 | 4.019 | 3.829 | −4.75% | 14.8% → 15.5% | 15.0% → 15.7% |

M=10 is an extra check. All three sizes use four input seeds per GPU. Independent latency medians can differ slightly from the paired ratio. M=11 still switches to WMMA. M=64 keeps the previous split-K layout, which was faster on both compilers.

## What changed?

For **one-column dot tiles**, a lane starts reading a K16 group's two weight words and its scale byte before the workgroup reduces the BF16 maximum. This runs through K=6144 for M≤2 and K=4096 for larger M. The selector already limits one-column tiles to M × N ≤ 96.

For **16-column dot tiles**, a lane works on four columns. It reads each column's K64 panel as eight contiguous weight words and four scale bytes after conversion, before starting the dot products. The selector limits this to N≤160, K≤6144 and M × N × K ≤ 5,242,880. Each workgroup handles 16 columns with K/16 threads, so that cap is 20,480 threads across the grid. The cutoff avoids slowdowns on larger grids where 32 weight words stay live in each lane. At N=128 and K=4096 it enables the reads at M=7 and keeps the previous path at M=16.

Both paths require K divisible by 512. They reuse the packed BF16 maximum and split reciprocal conversion. The weight format, K16 order, per-group scaling, output rounding and graph node count stay the same. The cache key includes the read strategy so a change in M can reuse the correct compiled variant.

For **global split-K** on 48-row WMMA tiles, each lane writes six vectors of four FP32 values. The stride between its vectors drops from 128 lanes to 32. Each wave now has a contiguous region inside each partition. The workspace size, atomic counters, synchronization and order of FP32 addition stay the same. These schedules serve M=33–48, between the M=32 and M=64 catalog entries.

The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md#narrow-dot-reads-and-split-k-partials-in-vllm) explains the [search](gfx1201-vllm-arrivals-search.json.gz) and [boundary trials](gfx1201-vllm-arrivals-boundaries.json.gz).

## How far is the catalog from 85%?

The other 397 cases per compiler carry forward their [previous measurements](gfx1201-vllm-waves-catalog.csv). Changes from the [original draft](README.md) include all earlier tuning passes and compare separate runs.

| FlyDSL | Median ideal | ≥85% ideal | Median fused | ≥85% fused | ≥95% fused | Time vs draft |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 82.6% | 186/399 | 91.2% | 305/399 | 101/399 | −21.35% |
| 0.5.5 | 82.6% | 182/399 | 91.9% | 304/399 | 102/399 | −20.74% |

The [hardware ideal](README.md#roofline-definitions) uses 640 GB/s and 383 dense FP8 TFLOP/s. The fused reference uses the card's measured bandwidth and its register loop with LUT decoding and K16 scaling. The [budget CSV](gfx1201-vllm-arrivals-budgets.csv) uses ideal time divided by 0.85 as each shape's time limit.

| FlyDSL | Already at 85% ideal | Below graph control | Below compute control | Other misses |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 186 | 14 | 125 | 74 |
| 0.5.5 | 182 | 14 | 125 | 78 |

For the **dispatch** cases the entire layer would have to finish faster than the 2.18 µs [single-wave graph control](launch.json). For the **compute** cases the layer would need more than the faster card's 146.73 TFLOP/s register-only loop even before memory overhead. These are diagnostic comparisons. A different kernel or dispatch path can change both measured rates.

On FlyDSL 0.5.5, **22 cases** need less than 5% lower latency to reach 85% of the fused reference. Eight are at M=64. Five of those need under 2%, including Llama 3.1 8B MLP gate/up and Llama 3.3 70B MLP down. On 0.4.1 the same 5% window contains 21 cases, six at M=64. These counts indicate the size of the gap. Timing variation alone can move the closest cases over the threshold.

## Correctness and register use

* One-column builds used 48 VGPRs per lane and 16-column builds used 83–84. Split-K builds used 197 on 0.5.5 or 214 on 0.4.1. All 324 final builds recorded zero VGPR and SGPR spills, scratch instructions and private bytes. The audit checked 633 row and projection combinations per compiler, including output guards, signed columns and final split-K counter values.
* All 2,196 paired trials required bitwise equality with the previous BF16 output. Maximum sampled relative L2 error versus independently decoded FP32 projections was 0.002196.
* The diagonal projections checked every K position, including zero rows, the FP8 scaling floor and rounding midpoints. All 2,624 comparisons per compiler matched exactly.
* The selected vLLM tests passed 114 cases. Another 609 dynamic full-graph calls using the eager backend matched through M=8196. A Qwen3-4B smoke test over 16 sequences of 256 tokens reproduced the previous FlyDSL negative log-likelihood of 1.577625.

The [next comparison](cache.md) measures weight and scale cache hints on both cards. To reproduce this version from that checkout, apply its [control patch](cache-control.patch) first.

## Verification and reproduction

Run `python arrival_results.py` in this directory to check the archived trials and regenerate the three CSV files. For live measurements use a separate absolute `run` directory per FlyDSL version. Set `vllm` to this version of the checkout and `weights` to the [checkpoint directory](README.md#reproduce). The [control patch](arrivals-control.patch) restores the previous code in the comparison package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/arrivals-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_arrivals.py "$run" 0 1
HIP_VISIBLE_DEVICES=0 python check_dot_rows.py
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_arrivals.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Use `python arrival_results.py --backend "$backend" --data "$run041" "$run055"` to import new samples and replace the archive. The graph runs use two R9700s and Python 3.13.
