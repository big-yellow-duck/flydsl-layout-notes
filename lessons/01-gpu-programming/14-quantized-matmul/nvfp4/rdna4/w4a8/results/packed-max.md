# R9700 · Packed BF16 maxima for fused WMMA

[Performance tables](packed-max-tables.md) · [Per-shape results](gfx1201-vllm-packed-max.csv) · [Catalog](gfx1201-vllm-packed-max-catalog.csv) · [Graph trials and ISA metadata](gfx1201-vllm-packed-max.json.gz) · [Previous selector](short.md)

The new selector reduced BF16 layer time on **all 32 affected catalog cases**. The geometric mean fell 3.94% on FlyDSL 0.4.1 and 4.03% on 0.5.5. The remaining 367 cases retain their [previous measurements](gfx1201-vllm-short-catalog.csv). The estimated number reaching 85% of the measured fused reference rose from 296 to **297/399 on 0.4.1** and **299/399 on 0.5.5**.

The largest gains were on small batches of DeepSeek KV-A and SmolLM2 down. Their latency improved while both remained below 85%. The Qwen3.8-27B attention output projection was close enough to the threshold to cross it on both compilers at M=9. At M=12 and 16 the main 0.5.5 measurements were just above 85%. In [twelve extra trials per shape](packed-max-tables.md#repeated-captures-near-85), the M=9 case reached 85% in every trial on both compilers. The M=12 and 16 cases reached it in 8 and 6 of 12 trials on 0.5.5. The second GPU sometimes regressed at M=12–13, so treat these borderline cases as variable. The extra trials remain separate from the catalog estimates. A [follow-up wave count comparison](../../../../../../../experiments/nvfp4-rdna4/README.md#alternative-wave-counts-near-85) found a 2.42% gain with 256 values per thread near N=5120 on 0.4.1 at M=9–13. It was inconsistent on 0.5.5, so the selector retains 128 for this range.

| Projection | M in catalog | Median layer µs on 0.4.1 | Median layer µs on 0.5.5 | Median fused after on 0.4.1 / 0.5.5 |
| --- | --- | ---: | ---: | ---: |
| DeepSeek-V3 KV-A | 5–8 | 7.55 → 6.96 | 7.57 → 7.02 | 55.0% / 54.9% |
| SmolLM2 down | 5–9, 12, 13, 16 | 20.36 → 19.21 | 20.38 → 19.20 | 79.3% / 79.3% |
| Qwen3 30B-A3B QKV | 5–8 | 12.72 → 12.55 | 12.72 → 12.45 | 75.5% / 76.1% |
| Qwen3.8-27B attention output | 9, 12, 13, 16 | 34.01 → 33.64 | 33.92 → 33.44 | 84.6% / 85.1% |
| Qwen3 14B QKV | 9, 12, 13, 16 | 38.63 → 37.83 | 38.56 → 37.98 | 87.7% / 87.4% |
| Qwen3.8-27B full attention QKV | 9, 12, 13, 16 | 74.01 → 70.88 | 73.91 → 70.75 | 93.3% / 93.5% |
| Qwen3.8-27B linear attention QKVZ | 9, 12, 13, 16 | 82.84 → 79.90 | 83.38 → 79.99 | 94.6% / 94.5% |

The [ideal reference](README.md#roofline-definitions) uses the hardware bandwidth and dense FP8 peak. The measured fused reference uses measured bandwidth and the decode, WMMA and scaling loop. The 399-case catalog gives each shape equal weight. A ratio of medians can differ from the paired changes in the [detailed table](packed-max-tables.md).

## Finding two maxima per instruction

A fused projection computes a per-token FP8 scale, converts BF16 input to FP8 and multiplies it by decoded NVFP4 weights in one workgroup. The previous reduction expanded every BF16 value to FP32 to find its absolute maximum. On long K partitions, keeping these values available for conversion after the reduction consumed enough registers to limit the viable workgroup shapes.

The positive bit patterns of finite BF16 values sort in increasing order as unsigned integers. A lane reads two adjacent values as one 32-bit word. A mask of `0x7FFF7FFF` clears both sign bits. A two-element unsigned vector maximum compiles to `v_pk_max_u16` and compares the two low halves and the two high halves independently. Four independent running maxima shorten the dependency chain. Once the lane has just two maxima left, shifting the low half up and clearing the low bits of the high half gives two positive FP32 bit patterns. The larger one becomes the lane maximum.

The wave and LDS reductions, minimum scale, E4M3 quantization and weight packing remain the same. The K=8192 tile with 256 BF16 values per lane uses the existing split reciprocal for conversion. At K=2048, a 32-column tile reads packed scales separately for each 16-column fragment. A single scale shared by the two fragments failed the independent FP32 calculation in the [candidate search](../../../../../../../experiments/nvfp4-rdna4/README.md#packed-bf16-maxima-for-fused-wmma-in-vllm).

## Choosing the tile

All changed workgroups handle 32 output columns. For M=5–8 the kernel uses eight rows, and for M=9–16 it uses sixteen. Every width below is a multiple of 32 unless the table gives a larger step. Each row uses two lanes per wave on the 16-row tile and four on the eight-row tile.

| M | K | N | BF16 per lane | Waves |
| --- | --- | --- | ---: | ---: |
| 5–8 | 2048 | 1024–3072 or 3840–5120, step 64 | 64 | 8 |
| 5–8 | 7168 | 544–768 | 112 | 16 |
| 5–8 | 8192 | 1024–2048 | 128 | 16 |
| 9–16 | 5120 | 1024–24576, at most 256 columns short of a multiple of 1024 | 128 below N=4096, otherwise 160 | 20 or 16 |
| 9–16 | 6144 | 1024–24576, at most 128 columns short of a multiple of 1024 | 128 | 24 |
| 9–16 | 7168 | 1536–2048 | 256 | 14 |
| 9–16 | 8192 | 1024 or 1536–2048 | 256 | 16 |

Every 32 workgroups cover another 1,024 output columns. Just above this boundary a partial group of workgroups can extend the critical path. At K=6144 and M=16, for example, the search found a 1.8% gain at N=5120 and a 5.5% loss at N=5152. A similar cutoff appears at N=2048 for K=8192. The selector checks how many columns remain to the next multiple of 1,024 before choosing fusion. It keeps the previous schedule outside the measured ranges.

## Benchmark and checks

The [search archive](../../../../../../../experiments/nvfp4-rdna4/results/packed_max.json.gz) contains 2,461 paired comparisons. We excluded builds with register spills, scratch instructions or private memory before timing. The final comparison uses fresh inputs, two R9700s and both graph capture orders on each GPU. Graphs alternate two BF16 activations and rotate at least 128 MiB of packed weights and scales. After three warmups, we time 13 randomized pairs of three HIP graph replays, including activation conversion, projection and output rounding.

The final output on every row and 32 sampled columns must agree with an independent FP32 calculation to within 0.005 relative L2 error. The same limit applies to differences between the full outputs of the previous and current selectors. Different K partitions can change FP32 summation order. Unchanged schedules must give identical BF16 outputs. The separate assembly audit verifies the packed maximum instruction and tests all eligible M, N and K combinations with exactly representable outputs, alternating weight signs, different row magnitudes and zero rows.

The confirmation covered 242 cases per compiler, including 194 that changed and 48 controls. All 454 builds per compiler passed the assembly checks, with 78–187 VGPRs per thread on 0.4.1 and 79–165 on 0.5.5. All 3,252 eligible shapes per compiler produced exact BF16 outputs. Median time fell by 5.61% and 5.71% across the 194 changed shapes, including widths outside the catalog. The smallest improvements were 0.15% and 0.54%, close to measurement noise. All 48 unchanged controls matched bit for bit. The maximum full-output relative difference was 0.000066 and the maximum sampled FP32 error was 0.001968. Of 968 primary trials per compiler, 540 matched bit for bit.

Three projections use Qwen3.8 checkpoint weights, covering attention output, full attention QKV and linear attention QKVZ. The other four model projections use generated NVFP4 weights with the catalog dimensions.

The selected vLLM suite passed 114 tests and 993 dynamic full-graph calls matched exact BF16 expectations. A Qwen3-4B smoke test on 16 sequences of 256 tokens reproduced the previous FlyDSL negative log-likelihood of 1.577625. This sequence length exercises an unchanged schedule.

The [next comparison](kv-reads.md) tunes KV-A conversion and prefill. To recover this version from the next checkout, apply [the control patch](kv-reads-control.patch) to a copy of the backend.

## Reproduce

Run `python short.py --packed-max` here to validate the archive and regenerate the CSVs and report. Run without the flag for the preceding [short-batch results](short-tables.md). For a live comparison, follow the [checkpoint preparation](README.md#reproduce). Use an empty absolute directory for `run` per compiler and set `vllm` and `weights` to the tuned checkout and checkpoint directory. The [control patch](packed-max-control.patch) restores the previous backend in a separate directory.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{activation,config,wmma,__init__}.py "$run/previous/"
control="$PWD/packed-max-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_short.py "$run" 0 1 --packed-max
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_short.py "$weights" "$run" --index "$i" --packed-max &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_threshold.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Run `python short.py --packed-max --data "$run041" "$run055" --backend "$backend"` to archive both runs.
