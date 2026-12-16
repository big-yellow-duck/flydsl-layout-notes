# R9700 · Activation dispatch after WMMA tuning

[Latest BF16 layer results and roofline coverage](geometry.md)

[Batch results for both compilers](dispatch-tables.md) · [Per-case results](gfx1201-vllm-dispatch.csv) · [Raw graph times and ISA audits](gfx1201-vllm-dispatch.json.gz)

This pass extends the [WMMA selector](selector.md) in the local vLLM worktree. It changes how a BF16 input becomes FP8. The NVFP4 panels, E4M3 codebook, K16 weight scales and global weight multiplier stay the same. Each row still uses the per-token scale `max(absmax(x), 1/512) / 448` and divides by that FP32 scale before E4M3 rounding.

## How much faster is the BF16 layer?

| FlyDSL | Time vs draft | Time vs tuned WMMA | Median / ideal | Median / measured fused | ≥85% fused, draft → WMMA → final |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | −16.0% | −3.6% | 75.7% | 88.5% | 191 → 235 → 245 |
| 0.5.5 | −15.5% | −3.7% | 75.8% | 89.1% | 200 → 239 → 246 |

Each row covers 399 cases. All median paired time ratios were below one against the draft. The largest slowdown against tuned WMMA was 0.61%. Against theoretical peak, 139 of 399 layers reached 85% in each environment. At M=64 the median was 74.6% of the measured fused reference on FlyDSL 0.4.1 and 73.8% on 0.5.5. All 19 projections at that batch size were below 85%.

The largest incremental wins came on narrow outputs. The 14 fused dot cases used 36.4% less time than tuned WMMA on FlyDSL 0.4.1 and 37.3% less on 0.5.5. The remaining 385 cases saved 2.1% and 2.2% on average. The table shows median µs per projection with FlyDSL 0.4.1.

| Projection | M | Draft | Tuned WMMA | Final | Path |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen BA | 1 | 18.57 | 7.22 | 3.34 | Dot |
| Qwen BA | 8 | 18.64 | 7.28 | 4.53 | Dot |
| Qwen BA | 16 | 18.45 | 7.26 | 6.27 | Dot |
| Qwen BA | 128 | 36.81 | 10.28 | 8.89 | WMMA |
| DeepSeek KV-A | 1 | 23.71 | 10.33 | 7.73 | Dot |
| DeepSeek KV-A | 2 | 23.73 | 10.32 | 8.20 | Dot |
| DeepSeek KV-A | 3 | 23.70 | 10.33 | 9.51 | WMMA |

For BA at M=1 the ideal time is 0.448 µs. An 85% result requires the entire layer to finish within 0.527 µs. A [single-wave control](launch.py) that only writes 32 integers took [2.18 µs per node](launch.json) on the second R9700 with FlyDSL 0.5.5, using 486 nodes per graph. The control measures dispatch plus a small amount of work on this setup. It gives context for the fixed cost of a graph node. The 3.34 µs result is still only 13.4% of theoretical peak.

## What ran

* **Draft** uses each shape’s original WMMA schedule from [10a409c](https://github.com/big-yellow-duck/vllm/commit/10a409cac671068e54a0090070dcba89dcbcfc3d) and vLLM’s standard per-token quantizer.
* **Tuned WMMA** changes the WMMA schedule and keeps the same quantizer.
* **Final** uses the FlyDSL quantizer or fuses it with packed FP8 dot. For WMMA, one workgroup retains the BF16 row across a wave and LDS maximum reduction, then writes packed FP8 and one scale. The width selector uses 8, 16, 32 or 64 values per thread. For dot, one lane owns a K16 group. Four FP8 dot instructions contribute one group-scaled partial before wave and LDS reduction. Each column tile repeats the row quantization, so increasing M or N eventually favors WMMA. FP16 and unsupported layouts keep the standard quantizer.

Fusion covers 14 cases in this catalog. It handles M up to 16 on the 96 × 5120 BA projection and M up to 2 on the 576 × 7168 KV-A projection. At M=3 on KV-A, even the fastest fused tile took about 12.1 µs in screening. Quantization followed by WMMA took about 9.5 µs. The selector limits the number of output elements and the K work those elements repeat.

## Method

Two gfx1201 R9700s ran the same 19 projections and 21 batch sizes as the [initial run](README.md). Both environments used Python 3.13.18, PyTorch 2.13 and ROCm 10.1. Each comparison used three HIP graphs with the same inputs, rotating through at least 128 MiB of weights. Every round shuffled the three graphs. We discarded three warm rounds, measured 13 rounds and took the median of paired ratios per shape. The measured layer starts with BF16 activations and includes the FP8 conversion. It excludes offline repacking, W4A4 input rounding, model execution and serving.

The [roofline definitions](README.md#roofline-definitions) and per-card probes stay fixed. All dot cases are bandwidth-bound under both models. The fused reference uses measured streaming bandwidth and a register-only WMMA loop with lookup and K16 scaling. It can be exceeded. The theoretical reference uses 640 GB/s and 383 dense FP8 TFLOP/s. Neither includes a fixed launch cost.

For each compiler, the ISA audit covered 12 standalone quantizer variants and seven fused dot variants. None used scratch instructions, private bytes, VGPR spills or SGPR spills. The [99 WMMA variants](selector.md) were unchanged. Each WMMA output matched the original quantizer plus the same WMMA schedule bit for bit. All paths passed an independent FP32 check on sampled rows and columns against decoded checkpoint or synthetic weights. Maximum sampled relative L2 error was 0.205% or less.

The K=2048 screen found a slowdown with 16 values per thread at M=512. Eight values per thread reduced the full layer from 92.52 to 83.78 µs on FlyDSL 0.5.5 across the two runs. We repeated all 21 batch sizes for that projection after the change. The final archive includes the corrected configuration and its paired controls. We retained the original timings for other projections whose schedules did not change.

## Double buffering at M=64 and M=128

We kept the tuned WMMA schedules after a [follow-up screen](gfx1201-vllm-lds-recheck.json.gz) of 124 candidates across eight projections on FlyDSL 0.5.5. These combined K64 or K128 stages, one or two LDS buffers, unrolling, global split-K and workgroup split-K. We omitted combinations whose staging and reduction storage exceeded 64 KiB. The compiler reported spills for 38 candidates. We discarded them and timed the remaining 86 at both batch sizes. In the archive, index −1 denotes the tuned WMMA control and other indices link to the compiled variants. Times are in µs for the prepared core.

The best apparent win was 0.3% at M=64, N=34816, K=5120. Across 39 additional shuffled rounds on the other R9700, the two leading double-buffered variants took 197.80 and 200.29 µs versus 194.13 µs for the single-buffered control. Neither improved M=128.

## Reproduction

Run `python dispatch.py` to check the archive and regenerate the CSV and batch tables without a GPU. For a fresh run use the [initial setup](README.md#reproduce) and the local vLLM backend containing `rdna4/activation.py`. Run these commands once per FlyDSL version with a separate empty output directory. Run `HIP_VISIBLE_DEVICES=1 python launch.py` separately on an idle GPU for the graph control. The activation audit also checks packed bytes and scales against vLLM on normal, zero, small and large rows.

```bash
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --activation --index "$i" --total 2 &
done
wait
```

Combine the two directories with

```bash
python dispatch.py --data "$run041" "$run055" --backend "$vllm/vllm/model_executor/kernels/linear/nvfp4"
```
