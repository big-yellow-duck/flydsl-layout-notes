# gfx1151 attention measurements

The benchmarks use the Radeon 8060S with HIP 7.16.26385. The graph runs use FlyDSL 0.5.3, vLLM `1c063d6e2`, and AITER `fefed2a4d` from the ROCm 10.1 workspace. This AITER build requires FlyDSL 0.5 or newer. The worked examples and practices run in the repository's pinned FlyDSL 0.4.1 environment. The recorded reports include the compiler, framework, timing method, seed, and individual GPU-event samples.

Each case checks the entire BF16 output against Torch before capture. GDN verifies the updated convolution and recurrent states. Its Torch reference reproduces the FP32 tap products used by FlyDSL and the BF16 products that both Triton kernels truncate toward zero on gfx1151. The external outputs also pass the comparison against the FP32 reference. Paged GQA checks the appended K/V entries. Inkling checks the paged convolution cache and the resulting K/V. Compilation and capture finish before timed replay. Each timing round shuffles the backend order. [Triton convolution check](gfx1151-gdn-tap-rounding.json)

| Workload | Timed graph | Comparison backends |
| --- | --- | --- |
| Qwen3.8-27B GDN | Packed BF16 QKVZ and B/A through convolution, FP32 state update, and gated RMSNorm | vLLM conv, packed Triton recurrence, and gated RMSNorm. AITER fused reshape/conv with the #8549 recurrence settings and the same epilogue. |
| Qwen3.8-27B full attention | Resolve the cache slot from the page table, append new BF16 K/V, read paged history, and gate the output | AITER Unified Attention, AITER Paged Decode, and vLLM ROCm Segmented Attention with a sweep over its tuner candidates. |
| Inkling 2 Mini local attention | Projected Q/R/K/V and original relative weights through clipping, short convolution, cache writes, content and relative logits, split merge, sink, and output gate | vLLM's RDNA draft at `8b697355`, including the slot lookup, relative weight shift, prologue, and split merge. |

The Qwen head geometry comes from the 27B configuration. The Inkling runs use its static local-convolution path, 24 query heads, 8 K/V heads, 128-wide heads, and the 1,024-token window. Times are for one decode layer from synthetic projected inputs with these real model shapes. [Qwen configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) · [Inkling configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json) · [RDNA draft](https://github.com/vllm-project/vllm/pull/70848)

## GDN geometry sweep

Median microseconds for the complete graph. The FlyDSL column selects the best measured geometry from 30 configurations. The baseline's published settings were selected using each test's actual FP32 state size. [AITER #8549](https://github.com/ROCm/aiter/pull/8549)

| Requests | State per layer | FlyDSL grouped fusion | vLLM packed Triton | AITER tuned |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 MiB | 10.99 | 15.47 | 17.76 |
| 8 | 24 MiB | 59.83 | 68.78 | 71.91 |
| 16 | 48 MiB | 514.01 | 544.15 | 456.63 |

[Initial three-way run](gfx1151-gdn-initial.json) · [Batch 1 geometry sweep](gfx1151-gdn-geometry-b1.json) · [Batch 8 geometry sweep](gfx1151-gdn-geometry-b8.json) · [Batch 16 geometry sweep](gfx1151-gdn-geometry-b16.json)

Sharing head dynamics and using cache policy 2 for both copies reduced the grouped graph to 8.49 µs at batch 1 and 57.97 µs at batch 8. For the larger state, dividing the recurrence into independent value-row tiles reduced FlyDSL's batch-16 median to 468.98 µs. The same run measured tuned AITER at 458.95 µs. Each streamed replay includes the convolution and the output norm. [Batch 1 cache sweep](gfx1151-state-gdn-1.json) · [Batch 8 cache sweep](gfx1151-state-gdn-8.json) · [Batch 16 cache sweep](gfx1151-state-gdn-16.json) · [Batch 16 streaming sweep](gfx1151-stream-gdn-16.json)

The batch-16 kernel trace measured 20.56 µs for the original FlyDSL convolution, 438.85 µs for the state update, and 4.09 µs for the gated norm. The tuned AITER state update alone took 429.83 µs on that trace. Fusing RMSNorm into the streamed block or increasing row reuse both raised complete graph time. Vectorizing the convolution reduced the complete graph to 462.39 µs in the I/O sweep, alongside 459.16 µs for AITER. [Kernel trace](gfx1151-gdn-trace-b16.json) · [RMSNorm fusion](gfx1151-norm-gdn-16.json) · [Row reuse](gfx1151-rowpack-gdn-16.json) · [Vector I/O](gfx1151-io-gdn-16.json)

A second sweep combined DPP dot reductions, inline V convolution, and four-element copies in the gated RMSNorm. The selected variant measured 460.50 µs against AITER at 461.70 µs while screening. With the configuration fixed and fewer candidate graphs in memory, three fresh seeds put AITER ahead at batch 16. [Occupancy](gfx1151-occupancy-gdn-16.json) · [DPP reduction](gfx1151-reduction-gdn-16.json) · [V fusion](gfx1151-value-gdn-16.json) · [Vector epilogue](gfx1151-epilogue-gdn-16.json)

The trace after inline V fusion puts Q/K preparation at 5.53 µs and recurrence at 446.48 µs. A 128-bit state-copy variant led the next screening run at 458.34 µs. Its three fixed-config comparisons all favored AITER, with medians from 459.29 to 464.43 µs for FlyDSL and 455.50 to 458.49 µs for AITER. [Refined trace](gfx1151-gdn-refined-trace-b16.json) · [Memory sweep](gfx1151-memory-gdn-16.json) · [128-bit held-out comparison](gfx1151-wide-held-gdn-16-82671.json)

Keeping the convolved activations in BF16 with separate FP32 Q/K normalization factors reduced staging traffic. Applying those factors before the dot products measured 455.78 µs at batch 16 in the sweep. Applying them after the dot products reached 456.34 µs in its sweep. The held-out medians for both versions stayed within 0.7% of tuned AITER, with each version winning one of three seeds. [BF16 staging sweep](gfx1151-compact-gdn-16.json) · [Late normalization sweep](gfx1151-late-gdn-16.json) · [Before-dot comparison](gfx1151-compact-held-gdn-16-82671.json) · [After-dot comparison](gfx1151-late-held-gdn-16-82671.json)

The final launch uses grouped fusion at batches 1 and 8. At batch 16 it keeps the BF16 staging and applies the factors before the dots. Its median landed within 0.5% of tuned AITER on all four seeds. Each kernel led on two seeds, and FlyDSL led in 40 of the 52 paired rounds. [Final scheduling sweep](gfx1151-final-schedule-gdn-16.json)

| Batch | FlyDSL, µs | vLLM packed Triton, µs | AITER tuned, µs | Samples |
| ---: | ---: | ---: | ---: | --- |
| 1 | 8.55 | 15.64 | 17.84 | [Graph](gfx1151-confirmed-gdn-small.json) |
| 8 | 58.05 | 69.34 | 75.54 | [Graph](gfx1151-confirmed-gdn-small.json) |
| 16 | 457.00 | 538.41 | 456.24 | [Seed 77669](gfx1151-confirmed-gdn-16-77669.json) |
| 16 | 457.13 | 537.87 | 459.37 | [Seed 82671](gfx1151-confirmed-gdn-16-82671.json) |
| 16 | 456.82 | 544.48 | 459.10 | [Seed 91231](gfx1151-confirmed-gdn-16-91231.json) |
| 16 | 462.55 | 542.14 | 462.04 | [Seed 101789](gfx1151-confirmed-gdn-16-101789.json) |

## Qwen full attention

Clamping the operand address to a live row lets each lane issue a full-width read and keeps poisoned tail rows out of the tile. The score uses the original logical visibility mask. The four-lane merge reduces the cost of shorter splits, and coalesced K staging in LDS improves the largest cases. The final FlyDSL graph appends K/V with one vector kernel that looks up the physical page and writes both cache rows. Fusing that work into the attention tile raised graph time on the tested workloads. [Tail-copy sweep](gfx1151-clamp-paged-8-8192.json) · [Short-context append trial](gfx1151-native-append-tune-1-1024.json) · [Long-context append trial](gfx1151-native-append-tune-8-8192.json)

The following runs use fresh activations and page maps, with each launch config selected before measuring. The vLLM column gives the faster median of its production heuristic and the winner from its tuner candidate sweep. FlyDSL beat each matched backend in all 11 rounds on these five workloads. Context is the longest request in each batch. [vLLM configurations](gfx1151-segmented-lock-configs.json)

| Batch | Context | FlyDSL, µs | vLLM Segmented, µs | AITER Unified, µs | AITER Paged, µs | Samples |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1,024 | 18.22 | 25.14 | 37.58 | 83.33 | [Graph](gfx1151-native-append-held-1-1024.json) |
| 1 | 8,192 | 64.44 | 90.63 | 192.88 | 277.84 | [Graph](gfx1151-native-append-held-1-8192.json) |
| 1 | 32,768 | 587.05 | 611.22 | 677.27 | 1,022.35 | [Graph](gfx1151-native-append-held-1-32768.json) |
| 8 | 1,024 | 69.30 | 93.09 | 202.48 | 124.82 | [Graph](gfx1151-native-append-held-8-1024.json) |
| 8 | 8,192 | 1,150.38 | 1,195.25 | 1,397.60 | 1,620.27 | [Graph](gfx1151-native-append-held-8-8192.json) |

The timing fixtures use finite cache backing storage and uneven request lengths. With NaNs in inactive tail rows, AITER Unified Attention returned NaNs on seven of eight requests in the initial run. `--poison-tail` reproduces the input pattern. The worked FlyDSL exercises keep their poisoned-row checks.

## Inkling 2 Mini local attention

These runs change the synthetic activations, cache contents, and physical page map from the first sweep. The FlyDSL configurations compute the bias directly from the distance-indexed weights, keep Q in registers, and use the four-lane merge. The draft column selects its fastest tested split count with the slot lookup and relative weight shift captured in the graph. FlyDSL beat every tested draft config in all 11 rounds on each workload. Both graphs include the prologue, cache writes, and gated output.

| Batch | Context | FlyDSL, µs | RDNA draft, µs | Samples |
| ---: | ---: | ---: | ---: | --- |
| 1 | 512 | 14.49 | 85.41 | [Graph](gfx1151-raw-inkling-1-512.json) |
| 1 | 1,024 | 18.72 | 93.26 | [Graph](gfx1151-raw-inkling-1-1024.json) |
| 1 | 8,193 | 19.29 | 96.37 | [Graph](gfx1151-raw-inkling-1-8193.json) |
| 8 | 8,193 | 68.32 | 225.95 | [Graph](gfx1151-raw-inkling-8-8193.json) |
| 16 | 8,193 | 327.57 | 441.00 | [Graph](gfx1151-raw-inkling-16-8193.json) |

The initial production-layout control supplied pre-shifted weights and prepared slots to the draft. The fastest draft medians under that boundary were 21.21, 29.58, 33.14, 129.46, and 362.72 µs in table order. [One-request control](gfx1151-final-inkling-1-512.json) · [Eight-request control](gfx1151-final-inkling-8-8193.json) · [Sixteen-request control](gfx1151-final-inkling-16-8193.json)

## Reproduce

Run the benchmark scripts in a ROCm environment with editable vLLM and AITER installed. Pass that environment's `site-packages` as `--external-site` to include the external baselines. For GDN pass the FP32 decode table from the pinned #8549 revision as `--aiter-pr-config`. For Inkling pass a directory with `norm.py`, `sconv.py`, and `attention.py` from the same draft revision. [AITER tuning table](https://github.com/tangzzycc/aiter/blob/5f2fdc2442df5b97b5ffa379b214869be12b8af9/aiter/ops/triton/configs/gfx1151/triton/attention/fused_rearrange_sigmoid_gdr/DEFAULT.json) · [Pinned Inkling AMD ops](https://github.com/GodRishUniverse/vllm/tree/8b697355500852070af5d64ae3b87b14d9bffdbb/vllm/models/inkling2/amd/ops)

The scripts print JSON to standard output. `--sweep` tests the declared native candidate grids. For the paged run, pass `--include-aiter-paged` and `--segmented-config results/gfx1151-segmented-lock-configs.json` from this chapter directory to replay the selected vLLM candidates. Set `VLLM_ROCM_SEGMENTED_ATTN_AUTOTUNE=0` to keep the separate heuristic control on its default launch. `--sweep-segmented` repeats the vLLM candidate search. For the Inkling comparison, use `--draft-splits 2 4 8 16` to time the draft grid alongside its default dispatch.

[GDN benchmark](../benchmark_gdn.py) · [Paged GQA benchmark](../benchmark_paged.py) · [Inkling benchmark](../benchmark_inkling.py) · [Attention lessons](../README.md)

Earlier sweeps retain their original per-round samples and launch settings. [GDN experiments](gfx1151-gdn-experiments.json) · [Paged GQA experiments](gfx1151-paged-experiments.json) · [Inkling experiments](gfx1151-inkling-experiments.json)
