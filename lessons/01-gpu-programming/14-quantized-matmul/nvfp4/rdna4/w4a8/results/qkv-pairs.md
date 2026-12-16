# R9700 · Packed BF16 maxima for QKV and gate/up

[Per-shape comparison](gfx1201-vllm-qkv-pairs.csv) · [Incremental catalog](gfx1201-vllm-qkv-pairs-catalog.csv) · [Graph samples and ISA metadata](gfx1201-vllm-qkv-pairs.json.gz) · [Search archive](gfx1201-vllm-qkv-pairs-search.json.gz) · [Previous selector](kv-reads.md)

At M=9–16 the fused 32-column kernel can find the activation scale by comparing two BF16 magnitudes per instruction. Masking off the sign bits preserves the ordering of finite absolute values as unsigned integers. Four independent reductions feed a final FP32 maximum. The kernel keeps the original FP8 conversion, weight loads, WMMA, group scales and epilogue.

**Where to use it.** For K=3840 we start at N=6144. For K=4096 we start at N=4352. Between 5120 and 8192 outputs, the last batch of 32 workgroups must cover at least 768 of its 1024 columns. Both require N divisible by 32. The width sweep found a 4–13% penalty at K=4096 with N=3840, 4064 or 4096. At K=3840 the smaller grids gave mixed results across compilers. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) also covers two-tile fusion, partial sums and prefetching scales.

## Fresh run across all 19 projections

[798 layer measurements](gfx1201-vllm-qkv-pairs-full.csv) · [Schedules, raw graph times and source hashes](gfx1201-vllm-qkv-pairs-full.json.gz)

We remeasured every shape with the final selector, using one R9700 per shape and splitting projections between GPUs. The [draft measurements](gfx1201-vllm-mixed.csv) use the same shapes, input seeds and compilers. Time vs draft is the geometric mean of per-shape latency ratios over all selector changes, measured in separate runs. Each case has the same weight. These results describe individual layers.

| FlyDSL | M | Cases | Time vs draft | Median ideal | Median fused | ≥85% ideal | ≥85% fused | ≥95% fused |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 1–8 | 152 | −22.13% | 89.8% | 90.9% | 118 | 120 | 36 |
| 0.4.1 | 9–16 | 76 | −20.10% | 89.1% | 90.1% | 53 | 58 | 8 |
| 0.4.1 | 32 | 19 | −29.35% | 86.5% | 87.4% | 10 | 11 | 0 |
| 0.4.1 | 64 | 19 | −33.42% | 81.7% | 82.6% | 4 | 5 | 0 |
| 0.4.1 | 128 | 19 | −33.39% | 49.0% | 88.1% | 0 | 13 | 4 |
| 0.4.1 | 256–8192 | 114 | −14.90% | 35.9% | 94.5% | 1 | 98 | 53 |
| 0.4.1 | All | 399 | −21.29% | 82.6% | 91.2% | 186 | 305 | 101 |
| 0.5.5 | 1–8 | 152 | −22.20% | 89.8% | 90.8% | 115 | 120 | 38 |
| 0.5.5 | 9–16 | 76 | −20.13% | 89.2% | 90.2% | 54 | 55 | 8 |
| 0.5.5 | 32 | 19 | −29.51% | 86.6% | 87.6% | 10 | 11 | 0 |
| 0.5.5 | 64 | 19 | −33.96% | 82.1% | 83.0% | 2 | 3 | 0 |
| 0.5.5 | 128 | 19 | −28.08% | 49.8% | 91.7% | 0 | 14 | 2 |
| 0.5.5 | 256–8192 | 114 | −13.40% | 36.0% | 94.8% | 1 | 101 | 54 |
| 0.5.5 | All | 399 | −20.67% | 82.6% | 91.9% | 182 | 304 | 102 |

On FlyDSL 0.5.5, 16 of 19 projections at M=64 fall below 85% of the measured fused roofline. Across all batch sizes, four projections account for 73 of 95 misses. They are DeepSeek-V3 standalone KV-A (21), Qwen3.8-27B Linear attention BA (20), SmolLM2-1.7B MLP down (16), Qwen3 30B-A3B QKV (16). At M=1, BA would need roughly 0.53 µs for 85% of ideal. An earlier [single-wave control](launch.json) took about 2.18 µs per graph node on one card. This illustrates the size of the overhead without establishing a hardware limit.

Each graph uses two alternating inputs and rotates at least 128 MiB of packed weights and scales. Each median covers 13 HIP event samples after three warmups, with three graph replays per sample through M=128 and one above it. All outputs were finite. Against a decoded FP32 reference sampled at up to 32 rows and 32 columns, the largest relative L2 error was 0.002040. The full run uses one sample series per shape. The comparison below uses both cards and both capture orders to isolate the new change.

## Paired measurements for the selector change

| FlyDSL | Faster shapes | Time across 150 shapes | Time across 12 catalog cases | Catalog ≥85% fused | Catalog ≥85% ideal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 144/150 | −1.20% | −1.23% | 297 → 299 | 181 → 182 |
| 0.5.5 | 141/150 | −1.27% | −1.38% | 299 → 301 | 182 → 185 |

This incremental catalog replaces only M=9, 12, 13 and 16 on the three projections below and carries forward the other 387 cases from the [previous catalog](gfx1201-vllm-kv-reads-catalog.csv). Small changes near 85% can move a case across the threshold between runs. The [measured fused roofline](README.md#roofline-definitions) uses each card’s streaming bandwidth and decode-plus-WMMA throughput. The ideal roofline uses 640 GB/s and 383 dense FP8 TFLOP/s.

| FlyDSL | Projection | M | Previous µs | New µs | Paired change | Fused before → after | Ideal after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | Llama 3.1 8B QKV | 9 | 27.04 | 26.52 | −1.97% | 83.8% → 85.5% | 84.5% |
| 0.4.1 | Llama 3.1 8B QKV | 12 | 27.33 | 26.76 | −2.05% | 83.3% → 85.1% | 84.1% |
| 0.4.1 | Llama 3.1 8B QKV | 13 | 27.41 | 26.93 | −1.84% | 83.1% → 84.7% | 83.7% |
| 0.4.1 | Llama 3.1 8B QKV | 16 | 27.77 | 27.34 | −1.55% | 82.4% → 83.7% | 82.8% |
| 0.4.1 | Gemma 3 12B text QKV | 9 | 32.63 | 32.58 | −0.25% | 86.8% → 86.9% | 85.9% |
| 0.4.1 | Gemma 3 12B text QKV | 12 | 33.39 | 33.04 | −1.15% | 85.1% → 86.0% | 85.0% |
| 0.4.1 | Gemma 3 12B text QKV | 13 | 33.59 | 33.10 | −1.37% | 84.7% → 86.0% | 85.0% |
| 0.4.1 | Gemma 3 12B text QKV | 16 | 34.14 | 33.25 | −2.62% | 83.7% → 85.9% | 85.0% |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 9 | 109.83 | 109.26 | −0.56% | 95.9% → 96.4% | 95.3% |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 12 | 110.62 | 110.08 | −0.50% | 95.5% → 95.9% | 94.9% |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 13 | 110.76 | 110.23 | −0.47% | 95.5% → 95.9% | 94.8% |
| 0.4.1 | Llama 3.1 8B MLP gate/up | 16 | 111.21 | 110.80 | −0.36% | 95.4% → 95.7% | 94.6% |
| 0.5.5 | Llama 3.1 8B QKV | 9 | 27.00 | 26.63 | −1.51% | 84.0% → 85.2% | 84.2% |
| 0.5.5 | Llama 3.1 8B QKV | 12 | 27.25 | 26.84 | −1.45% | 83.5% → 84.8% | 83.8% |
| 0.5.5 | Llama 3.1 8B QKV | 13 | 27.34 | 27.02 | −1.17% | 83.4% → 84.4% | 83.4% |
| 0.5.5 | Llama 3.1 8B QKV | 16 | 27.70 | 27.46 | −0.87% | 82.6% → 83.4% | 82.4% |
| 0.5.5 | Gemma 3 12B text QKV | 9 | 32.65 | 32.13 | −1.49% | 86.7% → 88.1% | 87.1% |
| 0.5.5 | Gemma 3 12B text QKV | 12 | 33.36 | 32.40 | −2.78% | 85.2% → 87.7% | 86.7% |
| 0.5.5 | Gemma 3 12B text QKV | 13 | 33.51 | 32.54 | −2.88% | 84.9% → 87.4% | 86.5% |
| 0.5.5 | Gemma 3 12B text QKV | 16 | 34.06 | 32.97 | −3.22% | 83.9% → 86.6% | 85.7% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 9 | 109.78 | 109.66 | −0.13% | 95.9% → 96.1% | 95.0% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 12 | 110.80 | 110.14 | −0.61% | 95.3% → 95.9% | 94.8% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 13 | 110.84 | 110.43 | −0.37% | 95.4% → 95.8% | 94.7% |
| 0.5.5 | Llama 3.1 8B MLP gate/up | 16 | 111.24 | 111.36 | −0.02% | 95.3% → 95.3% | 94.2% |

On 0.4.1, 6 of 150 shapes took longer. The largest increase was +0.13% at M=9, N=7680, K=3840.
On 0.5.5, 9 of 150 shapes took longer. The largest increase was +0.88% at M=16, N=7136, K=4096.

## Why the guard matters

The [first screen](gfx1201-vllm-qkv-pairs-screen.csv) started immediately above 4096 outputs at K=4096. At M=16 the two narrowest widths, 4128 and 4160, took 1.44–2.16% longer on the two compilers. In a [repeat with fresh seeds](gfx1201-vllm-qkv-pairs-confirm.csv), the loss shrank or reversed. At N=4352, 4608 and 5120 both screens improved on both compilers when averaged over M=9, 12 and 16.

At N=5632, M=16 both screens lost on both compilers. N=6176 and 6400 were sensitive to compiler version. The final selector uses the same last-batch test as the K=5120 fusion decision in this region. It leaves those projections on the previous path. Neither exploratory run contributes to the final timings above.

## Verification

On each compiler the two R9700s ran 696 paired trials. The three catalog projections cover all eight M values with four seeds per GPU. The other 42 widths and depths cover M=9, 12 and 16 with two seeds per GPU. Both capture orders are represented. Each graph alternates two BF16 inputs and rotates through at least 128 MiB of weights and scales. Each trial uses three warmup rounds followed by 13 randomized rounds of three graph replays. We take the median paired latency ratio within each trial and across trials per shape, then the geometric mean across shapes. The time columns are independent medians.

Every paired trial matched the control’s BF16 output exactly. Maximum sampled relative L2 error against the decoded FP32 reference was 0.001900. For each compiler, 271 builds through N=65536 used `v_pk_max_u16` and passed exact checks for M=9–16 with alternating positive and negative weights. K=3840 used 120 VGPRs per thread on FlyDSL 0.4.1 and 81 on 0.5.5. K=4096 used 101 on both. Another 157 control builds per compiler checked the original reduction at excluded widths. All 856 builds had zero VGPR and SGPR spills, zero private bytes and no scratch instructions.

The targeted vLLM suite passed 114 tests. All 1,447 dynamic full-graph calls with the eager backend matched exact BF16 expectations. A separate Qwen3-4B smoke test over 16 sequences of 256 tokens reproduced the prior FlyDSL NLL of 1.577625. This checks the wider backend and does not exercise the three catalog projections directly.

The [next comparison](waves.md) tests eight-row accumulation and synchronization on 64-row tiles. To reconstruct the backend measured here, apply the [control patch](waves-control.patch) to a copy of the next version’s RDNA 4 directory.

## Reproduce

Run `python qkv_pairs.py` here to validate the archived results and regenerate the four CSVs. For live measurements, set `vllm` to the checkout, `run` to a new absolute directory per compiler and `weights` to the [benchmark input directory](README.md#reproduce). Apply the [control patch](qkv-pairs-control.patch) only to the copy.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{activation,config,wmma,__init__}.py "$run/previous/"
control="$PWD/qkv-pairs-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_pairs.py "$run" 0 1
HIP_VISIBLE_DEVICES=0 python audit_pairs.py "$run" 0 1 --controls
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_pairs.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

To replace the archive and regenerate the four CSVs after both runs, use `python qkv_pairs.py --backend "$backend" --data "$run041" "$run055"` with the two run directories in compiler order.

For the independent 399-case run, start with a new output directory per compiler. The runner resumes completed rows in an existing directory. Use the same input weights and backend as above.

```bash
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python sweep_layer.py "$weights" "$fresh" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Run `python sweep_report.py` to verify the full archive, recreate its CSV and print the coverage table. To replace the full archive with new runs, use `python sweep_report.py --backend "$backend" --data "$fresh041" "$fresh055"`. The source hashes must match the paired run.
