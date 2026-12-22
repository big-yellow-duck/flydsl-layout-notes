# Earlier BF16 results · Route ranks and sorted weights

This report preserves the two original schedules and their full measurements. For the expanded sweep, the current dispatch thresholds, the definition of each input and the timing protocol, see the [current graph comparison](README.md).

The selected FlyDSL graph beat vLLM's default BF16 Triton graph on **50 of 50 tested combinations** from 1 to 8,192 tokens on AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1. The largest speedup was 2.442× at four skewed tokens. One token took 0.438 ms versus 0.866 ms. With 8,192 random tokens the difference shrank to 0.263 ms, about 1%.

The [direct modular comparison](#direct-comparison-with-tritonexpertsapply) also passed all 50 cases. The two implementations received the same five tensors and returned a BF16 token matrix. This measures the routed expert portion of one layer. Router scoring, top-k selection, the shared expert, communication and the rest of the model are outside the comparison.

For the [Qwen4-35B-A3B text configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) we use hidden width 2,048, intermediate width 512, 256 experts and top-8 with SiLU. Gate/up is `[256, 1024, 2048]`, down is `[256, 2048, 512]`. Both are contiguous BF16, 1.5 GiB total. We generate the weights and assignments locally. These are synthetic inputs at the model dimensions.

## Choose by captured shape

This sweep used [07 · Route ranks](../07-route-ranks/README.md) for up to 512 tokens and [04 · Sorted weights](../../prefil/04-sorted-weights/README.md) above 512 for this model shape. The [prefill schedule](../../prefil/README.md#pick-a-tile-before-capture) changes tile sizes above 2,048. The harness selected once from the tensor shapes, so changing IDs in the graph's input buffer needs no host routing pass. They accept contiguous BF16 activations and weights, FP32 route weights and Int32 IDs on one ROCm device.

![Graph speedup versus Triton, ranging from 1.032 times to 2.442 times. Token count doubles on the horizontal axis.](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/results/speedup.svg)

The table gives median **milliseconds per replay** and the ratio `Triton / FlyDSL`. The two-way [sweep](dispatch.json) has 21 interleaved rounds for each of 27 cases. FlyDSL won 566 of 567 pairs. At one token the balanced and skewed assignments coincide. Timing here includes the final slot reduction and all per-replay preparation.

| Tokens | Balanced FlyDSL | Triton | Speedup | Skewed FlyDSL | Triton | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.438 | 0.866 | 1.975× | — | — | — |
| 2 | 0.704 | 1.342 | 1.905× | 0.443 | 0.943 | 2.127× |
| 4 | 1.299 | 2.008 | 1.546× | 0.441 | 1.077 | 2.442× |
| 8 | 2.286 | 3.350 | 1.466× | 1.091 | 1.814 | 1.663× |
| 16 | 4.253 | 5.554 | 1.306× | 1.213 | 1.592 | 1.312× |
| 32 | 8.459 | 10.209 | 1.207× | 1.624 | 2.178 | 1.341× |
| 64 | 8.527 | 10.448 | 1.225× | 2.646 | 3.557 | 1.344× |
| 128 | 8.719 | 12.483 | 1.432× | 5.078 | 7.452 | 1.468× |
| 256 | 9.045 | 12.341 | 1.364× | 10.463 | 13.222 | 1.264× |
| 512 | 9.679 | 12.520 | 1.294× | 13.181 | 14.371 | 1.090× |
| 1,024 | 10.482 | 13.817 | 1.318× | 12.067 | 15.174 | 1.257× |
| 2,048 | 11.431 | 15.318 | 1.340× | 14.693 | 17.301 | 1.177× |
| 4,096 | 15.049 | 17.507 | 1.163× | 19.608 | 21.270 | 1.085× |
| 8,192 | 25.070 | 25.876 | 1.032× | 28.262 | 29.591 | 1.047× |

### Additional routing and tile boundaries

Two further sweeps use 13 rounds per case. Every case passed the same paired test. The table shows a selection. All times are medians in milliseconds.

| Tokens | Routing | FlyDSL | Triton | Speedup | Wins |
| ---: | --- | ---: | ---: | ---: | ---: |
| 512 | Random | 11.104 | 12.660 | 1.140× | 13/13 |
| 513 | Balanced | 10.041 | 12.807 | 1.275× | 13/13 |
| 513 | Skewed | 10.823 | 14.034 | 1.297× | 13/13 |
| 768 | Balanced | 10.382 | 13.528 | 1.303× | 13/13 |
| 768 | Skewed | 11.394 | 14.520 | 1.274× | 13/13 |
| 1,024 | Random | 10.584 | 13.782 | 1.302× | 13/13 |
| 2,048 | Random | 13.176 | 14.965 | 1.136× | 13/13 |
| 2,049 | Balanced | 12.813 | 15.264 | 1.191× | 13/13 |
| 2,049 | Skewed | 15.454 | 17.262 | 1.117× | 13/13 |
| 2,049 | Random | 12.987 | 14.999 | 1.155× | 13/13 |
| 3,072 | Random | 14.135 | 15.866 | 1.122× | 13/13 |
| 4,096 | Random | 17.965 | 18.678 | 1.040× | 13/13 |
| 6,144 | Random | 22.106 | 22.341 | 1.011× | 13/13 |
| 8,192 | Random | 27.200 | 27.463 | 1.010× | 10/13 |

- [Random routing and the first switch](extra-routes.json) cover 14 cases, including the move from a fused expert to grouped projections at 513 tokens. FlyDSL won 179 of 182 pairs.
- [The second switch and intermediate lengths](boundaries.json) cover balanced, skewed and random routing at 2,049, 3,072 and 6,144 tokens. FlyDSL won 117 of 117 pairs.
- The [earlier 27 cases](dispatch-through-03.json) and [14 extra cases](extra-routes-through-03.json) used prefill 03. They are separate measurements. The [prefill progression](../../prefil/README.md#scatter-route-weights-with-the-ids) compares lessons 03 and 04 directly in a single run.

The second environment, FlyDSL 0.5.5, passed the same 50 cases. Its [main sweep](dispatch-flydsl055.json), [random and switch cases](extra-routes-flydsl055.json) and [intermediate lengths](boundaries-flydsl055.json) used order seeds 123, 141 and 224. The smallest speedup was 1.018× at 6,144 random tokens.

Small margins can change with clock behavior, other routing distributions or a tuned vLLM configuration. The graphs were measured on this GPU only. RDNA 4 performance remains unverified.

### Direct comparison with TritonExperts.apply

We repeated all 50 cases against vLLM's modular expert, using FlyDSL 0.4.1 for the lesson graphs. The [main sweep](triton-experts.json), [extra routes](triton-experts-extra.json) and [tile boundaries](triton-experts-boundaries.json) all passed. Across 866 paired rounds, FlyDSL won 862. The speedup ranged from 1.008× to 2.423×. These are separate captures from the `fused_experts` runs above, with the same inputs and timing protocol. The workspace allocations and backend selection happen before capture. The table shows selected medians in milliseconds per graph.

| Tokens | Routing | FlyDSL | TritonExperts.apply | Speedup | Wins |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Balanced | 0.437 | 0.868 | 1.986× | 21/21 |
| 4 | Skewed | 0.446 | 1.080 | 2.423× | 21/21 |
| 64 | Balanced | 8.556 | 10.462 | 1.223× | 21/21 |
| 512 | Skewed | 13.157 | 14.291 | 1.086× | 21/21 |
| 513 | Skewed | 10.793 | 13.956 | 1.293× | 13/13 |
| 2,048 | Balanced | 11.454 | 15.427 | 1.347× | 21/21 |
| 2,049 | Skewed | 15.505 | 17.412 | 1.123× | 13/13 |
| 4,096 | Random | 17.976 | 18.762 | 1.044× | 13/13 |
| 6,144 | Random | 22.176 | 22.364 | 1.008× | 11/13 |
| 8,192 | Balanced | 24.999 | 25.836 | 1.033× | 20/21 |
| 8,192 | Skewed | 29.089 | 29.831 | 1.026× | 21/21 |
| 8,192 | Random | 26.422 | 27.231 | 1.031× | 12/13 |

To test sensitivity to the random expert IDs, we repeated the 6,144- and 8,192-token cases with two additional score seeds. Across these four checks FlyDSL won **121 of 124** pairs. These are independent of the 50-case table. The margin remained small.

| Random seed | Tokens | FlyDSL (ms) | TritonExperts.apply (ms) | Wins |
| ---: | ---: | ---: | ---: | ---: |
| [101](random-101.json) | 6,144 | 22.034 | 22.321 | 30/31 |
| 101 | 8,192 | 27.293 | 27.626 | 31/31 |
| [2026](random-2026.json) | 6,144 | 22.029 | 22.343 | 30/31 |
| 2026 | 8,192 | 27.315 | 27.681 | 30/31 |

The [modular profiler run](triton-experts-counters.csv) calls `TritonExperts.apply` directly with all experts local and vLLM's unquantized config. The [metadata](triton-experts-counters.json) records the same five input shapes and each backend's error. There are two Triton projection dispatches per call. With one token the entire vLLM call takes five launches. At the other four profiled sizes it takes six.

The 8,192-token random case illustrates why fetching fewer bytes does not guarantee a large speedup. On the second instrumented call FlyDSL fetched 3,024,115 KiB against 4,423,850 KiB. It also issued 161.8 million LDS instructions against 107.9 million for Triton. Each program handles the same useful rows. Padded workgroups, different memory layouts and different tile sizes affect the instruction counts.

[Current schedules](README.md#choose-by-captured-shape) · [Timing method](README.md#timing-and-profiling)
