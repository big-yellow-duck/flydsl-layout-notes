# AITER PR 8835 and the checkpoint-native fused lesson on gfx1151

The comparison uses fork commit `9de41aaf5` and lesson commit `e3dfcf4`. The fork commit adds seven gate/up rows and changes three previously shipped rows. The MLP-down file has five rows. [PR commit](https://github.com/big-yellow-duck/aiter/commit/9de41aaf5c62e95991a7dfd93c374b5235bd2c4b) · [Tuned gate/up rows](https://github.com/big-yellow-duck/aiter/blob/9de41aaf5c62e95991a7dfd93c374b5235bd2c4b/aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16/GEMM-MXFP4-W4A16-N=34816-K=5120.json) · [Tuned down rows](https://github.com/big-yellow-duck/aiter/blob/9de41aaf5c62e95991a7dfd93c374b5235bd2c4b/aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16/GEMM-MXFP4-W4A16-N=5120-K=17408.json)

Both kernels ran on the same 40-CU Radeon 8060S using the PR’s FlyDSL 0.5.3 in an isolated overlay, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. Both consumed layer-zero weights and E8M0 scales from AMD's Quark Qwen3.8-27B checkpoint. AITER prepared its N-packed weights once. The lesson consumed the checkpoint bytes directly. GPU events timed BF16 GEMMs with preallocated outputs and scratch. Input preparation, weight repacking, compilation, and activation QDQ were outside the timings. The PR’s published linear timings include activation QDQ. [Checkpoint](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4/tree/93245f7c00f1a8964b66a97c6e02e2fd09080be4) · [Comparison harness](../compare_aiter_mlp.py)

Each configuration ran on three activation seeds, seven shuffled paired batches per seed. Both graphs were warmed and checked against an independent decoded-weight FP32 reference rounded to BF16, with a sign-flip replay and output sentinels. Latencies are medians of the three seed medians, in microseconds. Ratios are median paired lesson/PR latency. Values above 1 mean the PR was faster. The archive includes full settings, batch orders, timings, correctness errors, and additional public-launch measurements for down's own rows. [Full measurements](aiter-pr8835-9de41aa-gfx1151.json)

## Down with its own tuned rows

| M | PR µs | Lesson µs | Lesson / PR |
| ---: | ---: | ---: | ---: |
| 1 | 267.5 | 725.3 | 2.68× |
| 8 | 267.4 | 743.2 | 2.78× |
| 32 | 337.8 | 763.1 | 2.26× |
| 128 | 766.0 | 919.7 | 1.20× |
| 512 | 3,125.2 | 3,926.6 | 1.26× |

## Exact gate/up rows on both projections

Gate/up is N=34,816, K=5,120. Down is N=5,120, K=17,408. Each pair uses every field in the gate/up JSON row, including the cache modifiers. For M=4, 8 and 32, the lesson’s public validator rejects four wave groups along N. Those rows use its unchanged kernel through the JIT launch bridge and pass the same numerical checks. All rows below use that same core timing path.

| M | Gate/up PR µs | Gate/up lesson µs | Lesson / PR | Down PR µs | Down lesson µs | Lesson / PR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 588.5 | 3,401.8 | 5.78× | 552.3 | 686.2 | 1.24× |
| 2 | 532.0 | 1,777.0 | 3.34× | 410.7 | 401.6 | 0.97× |
| 4 | 570.0 | 3,634.7 | 6.42× | 532.1 | 442.4 | 0.83× |
| 8 | 581.0 | 3,644.0 | 6.28× | 532.4 | 495.8 | 0.93× |
| 16 | 577.9 | 15,872.3 | 27.71× | 556.9 | 784.4 | 1.41× |
| 32 | 550.1 | 2,235.5 | 4.05× | 534.4 | 430.0 | 0.80× |
| 64 | 871.2 | 4,140.1 | 4.72× | 892.6 | 1,174.7 | 1.32× |
| 128 | 1,444.8 | 2,362.5 | 1.64× | 717.6 | 912.4 | 1.27× |
| 256 | 2,779.4 | 4,666.7 | 1.67× | 1,821.8 | 2,259.4 | 1.24× |
| 512 | 5,721.7 | 6,729.8 | 1.18× | 3,006.5 | 3,552.3 | 1.19× |
| 1024 | 11,325.2 | 13,387.7 | 1.18× | 5,915.5 | 7,135.4 | 1.21× |
| 2048 | 22,788.7 | 26,814.0 | 1.18× | 11,367.9 | 13,435.4 | 1.19× |
| 4096 | 45,632.1 | 54,081.8 | 1.18× | 22,491.9 | 27,218.6 | 1.22× |
| 8192 | 91,403.8 | 108,067.4 | 1.18× | 44,775.6 | 52,888.2 | 1.18× |

All measured rows use B through LDS. AITER loads packed words across adjacent output channels at fixed K, then publishes a K-by-channel LDS tile. The lesson loads words along K inside each checkpoint channel and publishes a channel-by-K tile. For the gate/up M=1 row, the PR’s 32 lanes cover one contiguous 128-byte packed stripe. The lesson’s wave covers 16 eight-byte spans with starts 2,560 bytes apart. The timings compare the complete kernels and do not isolate the individual costs of global loads, scale reuse and LDS layout. [PR kernel](https://github.com/big-yellow-duck/aiter/blob/9de41aaf5c62e95991a7dfd93c374b5235bd2c4b/aiter/ops/flydsl/kernels/gemm/mxfp4_w4a16/rdna3/mxfp4_w4a16.py#L613) · [Lesson kernel](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/solution.py#L666)

To reproduce, use FlyDSL 0.5.3, the checked-out fork and the benchmark's `mlp_down` and `mlp_gate_up` checkpoint files. Run the harness three times with `--weights DIR --output FILE` and the following arguments.

| Measurement | Additional arguments |
| --- | --- |
| Down, shipped rows | `--projection mlp_down` |
| Gate/up, shipped rows | `--projection mlp_gate_up` |
| Down, transferred rows | `--projection mlp_down --schedule-projection mlp_gate_up` |

## Isolating the B load and LDS layout

The historical register-LUT lesson and the PR have the same bodies for the B stage loader, LUT decoder and WMMA compute stage. In the current lesson each lane loads four bytes containing eight K-adjacent weights for one output channel. In the PR each lane loads four bytes containing eight adjacent channels for a single K, loads their eight scales together, and reuses that scale word across K rows in the stage. The PR writes those eight decoded BF16s to adjacent channel positions in LDS. [Historical lesson](https://github.com/big-yellow-duck/flydsl-layout-notes/blob/6e37942030df178edb73f93ec83133813701c227/lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-lut-decode/solution.py#L957)

In the first experiment, packed weights were optionally arranged as contiguous bytes of shape (K/32, N, 16) and scales as (K/32, N) before timing. The corresponding kernel changes were confined to B global address calculations. Lane ownership, the two perm_b32 lookups and LDS staging stayed fixed. The raw-load control uses the existing checkpoint-native raw benchmark. Each column uses its projection's shipped config.

| Core latency (µs) | Down M=1 | Down M=128 | Gate/up M=16 |
| --- | ---: | ---: | ---: |
| Current lesson | 713.9 | 918.6 | 15,866.4 |
| Raw-load control | 717.6 | 912.6 | 15,766.9 |
| Change packed layout only | 417.5 | 870.7 | 6,757.1 |
| Change scale layout only | 405.9 | 878.3 | 8,085.9 |
| Change both layouts | 254.6 | 886.0 | 434.4 |
| Historical lesson with PR inputs | 277.4 | 764.9 | 555.9 |
| PR | 278.4 | 769.2 | 568.2 |

In a separate paired run, a temporary variant of the current lesson adopted the PR's prepared B inputs, per-lane word and scale loads, scale reuse, and channel-contiguous LDS layout. The current lesson supplied A, the pipeline, WMMA, split-K and output. The variant was specialized to the three aligned configs below. All three paths passed the FP32 reference, sign-flip replay and sentinel checks on each seed. Compare within a column and run because timings vary across runs.

| Core latency (µs) | Down M=1 | Down M=128 | Gate/up M=16 |
| --- | ---: | ---: | ---: |
| Current lesson | 717.3 | 915.7 | 15,866.2 |
| Current lesson with PR B staging | 236.7 | 763.6 | 557.6 |
| PR | 235.4 | 763.4 | 527.0 |

On gate/up M=16 the checkpoint-native lesson also improved from 15,866.4 µs with the tuned B cache modifier 4 to 3,636.0 µs with modifier 2. This config field interacts strongly with the B layout on that shape. The archive includes the configs, variant diffs, input transformations and individual batches. [B staging measurements](aiter-pr8835-b-staging-gfx1151.json)
