# R9700 · DeepSeek KV-A input reads and prefill

[Paired comparison](gfx1201-vllm-kv-reads.csv) · [399-case catalog](gfx1201-vllm-kv-reads-catalog.csv) · [Graph samples and ISA metadata](gfx1201-vllm-kv-reads.json.gz) · [Search archive](gfx1201-vllm-kv-reads-search.json.gz) · [Previous selector](packed-max.md)

DeepSeek-V3 standalone KV-A converts 7168 BF16 inputs per token and projects them to 576 outputs. Streaming reads improved standalone conversion enough to delay the first overlapping grid from **1696 to 1793 tokens**. The largest time savings are near that boundary. Gains at the three affected catalog sizes, M=1024, 4096 and 8192, are smaller. All three remain below 85% of the measured fused roofline.

| FlyDSL | Paired trials | Faster sizes | Time change across 113 sizes | Time change across 3 catalog sizes | Catalog ≥85% fused | Catalog ≥85% ideal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 197 | 111/113 | −1.60% | −0.58% | 297/399 | 181/399 |
| 0.5.5 | 197 | 111/113 | −1.72% | −0.53% | 299/399 | 182/399 |

These are complete BF16 layer timings. The [measured fused roofline and ideal hardware roofline](README.md#roofline-definitions) use the same logical operation and byte counts. The measured rate uses the local bandwidth probe and the FP8 WMMA loop with NVFP4 decode and scaling. The other 396 catalog cases retain their [prior timings](gfx1201-vllm-packed-max-catalog.csv).

| FlyDSL | M | Previous µs | New µs | Paired change | Ideal | Fused before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 384 | 39.26 | 38.40 | −2.41% | 33.7% | 57.7% → 59.0% |
| 0.4.1 | 960 | 88.45 | 86.63 | −2.41% | 31.0% | 62.5% → 63.8% |
| 0.4.1 | 1024 | 89.79 | 89.46 | −0.46% | 31.8% | 65.8% → 66.0% |
| 0.4.1 | 1536 | 136.57 | 134.57 | −1.59% | 30.3% | 64.6% → 65.8% |
| 0.4.1 | 1695 | 147.97 | 139.10 | −5.96% | 32.1% | 66.1% → 70.3% |
| 0.4.1 | 1696 | 145.52 | 137.92 | −5.30% | 32.4% | 67.2% → 71.1% |
| 0.4.1 | 1792 | 153.90 | 147.54 | −3.96% | 31.9% | 67.3% → 70.0% |
| 0.4.1 | 2304 | 216.38 | 213.10 | −1.53% | 27.9% | 61.4% → 62.4% |
| 0.4.1 | 2944 | 259.39 | 258.24 | −0.32% | 29.0% | 65.4% → 65.7% |
| 0.4.1 | 4096 | 343.42 | 341.23 | −0.66% | 30.1% | 68.7% → 69.2% |
| 0.4.1 | 8192 | 629.93 | 627.16 | −0.61% | 32.2% | 74.9% → 75.2% |
| 0.4.1 | 8196 | 638.58 | 635.81 | −0.47% | 31.8% | 73.9% → 74.3% |
| 0.5.5 | 384 | 37.88 | 36.85 | −2.84% | 35.1% | 59.8% → 61.5% |
| 0.5.5 | 960 | 83.80 | 81.20 | −3.15% | 33.1% | 66.1% → 68.2% |
| 0.5.5 | 1024 | 86.43 | 86.15 | −0.46% | 33.0% | 68.2% → 68.5% |
| 0.5.5 | 1536 | 128.38 | 125.83 | −1.46% | 32.4% | 68.8% → 70.6% |
| 0.5.5 | 1695 | 144.78 | 135.05 | −6.91% | 33.1% | 67.5% → 72.4% |
| 0.5.5 | 1696 | 143.74 | 135.31 | −5.63% | 33.0% | 68.3% → 72.1% |
| 0.5.5 | 1792 | 148.41 | 143.26 | −3.60% | 32.8% | 69.6% → 72.1% |
| 0.5.5 | 2304 | 211.92 | 209.43 | −1.27% | 28.4% | 62.6% → 63.5% |
| 0.5.5 | 2944 | 255.83 | 253.35 | −0.87% | 29.6% | 66.5% → 67.0% |
| 0.5.5 | 4096 | 333.93 | 331.22 | −0.68% | 31.0% | 70.7% → 71.2% |
| 0.5.5 | 8192 | 615.34 | 610.96 | −0.45% | 33.0% | 76.6% → 77.1% |
| 0.5.5 | 8196 | 627.02 | 625.99 | −0.04% | 32.3% | 75.4% → 75.6% |

The primary screen recorded two slowdowns per compiler. On 0.4.1 they occurred at M=1023 (+0.28%) and 1408 (+1.26%). On 0.5.5 they occurred at 984 (+0.36%) and 1000 (+0.41%). Each had one trial. In a [separate repeat](gfx1201-vllm-kv-reads-confirm.csv), all 13 retested sizes improved on both compilers across eight fresh trials per size. The four original slowdowns became median improvements of 0.66%, 1.43%, 0.24% and 0.20%, respectively. We kept those repeats out of the primary estimates.

## What changed

* For a standalone conversion the selector streams BF16 reads at M=320–448, 577–960 and 1025–1792. It uses the existing buffer loads with cache modifier 6. At M=961–1024 the converter takes 32 values per lane with ordinary reads, reducing the group from 448 to 224 threads.
* The overlapping path uses a separate decision for the first conversion. It streams chunks of 1024 rows or at least 1280 rows. At M=2048 the first 768 rows keep ordinary reads. At M=4096 the first 1024 rows use streaming. The subsequent mixed kernel still converts one row per group while other groups project the preceding chunk.
* In the four-wave mixed grid, M=2177–2304 starts with 1152 rows and M=2817–2944 with 1280. The same two FP8 buffers alternate throughout prefill. The arithmetic, packed weights, group scaling and tensor multiplier are unchanged. Peak allocated bytes matched the control in every paired run.

## Measurement and checks

Each HIP graph rotates through 58 prepared weight tensors with two alternating activation buffers. Each trial randomizes replay order, warms up for three rounds and measures eleven. The table uses medians of paired latency ratios within a trial and then across trials. The aggregate is the geometric mean of per-size ratios. The three catalog cases each have eight trials per compiler with both R9700s, both capture orders and four input seeds. The [CSV](gfx1201-vllm-kv-reads.csv) includes the sample counts for additional sizes.

Every paired graph matched the previous BF16 output exactly. On each compiler, 114 additional graph replays at 57 sizes through M=32768 matched separate vLLM FP8 conversion followed by WMMA. Maximum relative L2 error against the decoded FP32 reference was below 0.00167. The four conversion variants used 42 or 78 VGPRs. The three mixed grids used 190–207. All seven builds per compiler had zero VGPR and SGPR spills, zero private bytes and no scratch loads or stores.

The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) records the unsuccessful packed maxima and multi-row conversion trials. The selected path adds no public tuning parameters.

The [next comparison](qkv-pairs.md) extends the packed activation maximum to wider QKV grids. To recover the selector measured here, apply [the control patch](qkv-pairs-control.patch) to a copy of the next version’s RDNA 4 backend.

## Reproduce

Run `python kv_reads.py` here to check the archived measurements and rebuild all three CSVs. For a live comparison, set `vllm` to the checkout, `run` to a new absolute directory and `weights` to the [benchmark input directory](README.md#reproduce). Use a separate directory per compiler. The control patch applies to a copy of the backend. Repeat the timing loop with `--confirm` to check the 13 additional comparisons.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{activation,config,wmma,__init__}.py "$run/previous/"
control="$PWD/kv-reads-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python check_stream.py "$run"
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run" --kv-reads
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_kv_reads.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```
