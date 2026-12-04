# Lesson 06 with both operands in registers on RDNA 4

Lesson 06 feeds word-major MXFP4 weights to the fused kernel inherited from lesson 03. The two placement flags select prefetch into lane registers or staging through LDS. Every variant uses FP8 WMMA and applies each checkpoint scale to the FP32 K32 partial sum. The PR's default dispatcher selected lossless E5M2 folding on both projections.

## Prepared forward timings

Medians in microseconds for layer 0 of the Qwen3.8-27B Quark checkpoint, TP1. Down is N=5120, K=17408 on R9700 GPU 0. Gate/up is N=34816, K=5120 on R9700 GPU 1. Each row compares kernels on the same physical card, on identical E4M3FN activations with unit row scales. Weight preparation, activation generation, output allocation and compilation all precede the events.

“Registers” enables both A and B in registers. “Matched LDS” takes that winning config and changes only `right_in_registers` to false. “Tuned LDS” is the best B-in-LDS finalist, including the matched configurations. The saved default minimizes the geometric mean of hot and evicted medians across both families. [Raw timings, configs and full-output errors](repacked-registers-vs-pr1374-gfx1201.json)

| Projection | M | Registers hot | Matched LDS hot | Tuned LDS hot | PR hot | Registers evicted | Tuned LDS evicted | PR evicted | Default B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Down | 1 | 51.7 | 42.9 | 42.0 | 33.5 | 92.5 | 90.6 | 81.1 | LDS |
| Down | 16 | 53.4 | 45.8 | 45.7 | 37.7 | 92.8 | 91.3 | 81.6 | LDS |
| Down | 64 | 144.6 | 131.8 | 131.8 | 84.3 | 151.2 | 144.8 | 90.8 | LDS |
| Down | 256 | 544.4 | 517.4 | 411.1 | 247.8 | 540.8 | 428.9 | 260.6 | LDS |
| Down | 1024 | 2,182.2 | 1,941.7 | 1,425.1 | 763.0 | 2,117.0 | 1,403.1 | 767.0 | LDS |
| Gate/up | 1 | 147.2 | 181.6 | 174.7 | 154.7 | 169.3 | 179.5 | 158.3 | registers |
| Gate/up | 16 | 168.9 | 158.1 | 158.1 | 161.7 | 172.3 | 161.4 | 164.5 | LDS |
| Gate/up | 64 | 296.4 | 247.3 | 247.3 | 172.3 | 305.1 | 253.0 | 173.5 | LDS |
| Gate/up | 256 | 1,119.9 | 749.7 | 749.7 | 397.1 | 1,098.1 | 728.5 | 393.9 | LDS |
| Gate/up | 1024 | 4,615.3 | 3,113.5 | 3,113.5 | 1,507.9 | 4,519.3 | 3,046.5 | 1,494.7 | LDS |

Both registers beat the PR hot median on one of ten shapes, gate/up M=1. With the cache evicted, the PR led on all ten. The combined hot/evicted score selected registers for gate/up M=1 and B in LDS for the other nine shapes. The winning config from each placement family had 0.164–0.166% full-output relative RMS error against the original checkpoint FP32 reference.

## Method

The screen varies tile height and width, wave geometry, stage K, unrolling and split-K. It ranks five hot/evicted rounds on activation seed 42. The final compares the top two schedules per family, the matched LDS controls and the walkthrough config on fresh activations (seed 20261204) in 31 shuffled rounds. Every graph also checks changed-input replay at 64 channels, and the best config from each family is checked across all output elements against an independent FP32 checkpoint decode. Each hot graph contains eight forwards for M below 128 and two otherwise. Evicted timing starts after a separate 256 MiB read and activation warm-up.

The raw report includes a second upstream series, `pr_grouped`, using the PR's own grouped K32 dispatch. The main PR columns use its normal dispatcher. Layout, scheduling and scaling strategy all contribute to differences in the normal-dispatch timings. [Pinned upstream code](https://github.com/ROCm/FlyDSL/tree/0556505ab5877ba66b794f73bf1a8cbd4f36a1a3/kernels/gemm/rdna4_mxfp4)

Use the checkpoint files and pinned FlyDSL checkout described in the earlier comparison. Each command can run independently on its assigned GPU. Omitting `--shortlist` repeats the candidate screen.

```bash
base=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8
bench="$base/06-repacked-weights/compare_pr1374.py"
args=(--weights /tmp/quark-linears --flydsl-src /tmp/FlyDSL-1374 --final-seed 20261204 --rounds 31 --pr-grouped)
HIP_VISIBLE_DEVICES=0 pixi run python "$bench" "${args[@]}" --projection mlp_down --output /tmp/direct-down.json
HIP_VISIBLE_DEVICES=1 pixi run python "$bench" "${args[@]}" --projection mlp_gate_up --output /tmp/direct-gate-up.json
```

[Checkpoint setup and historical PR comparison](repacked-vs-pr1374.md) · [Lesson 06](../06-repacked-weights/README.md)
