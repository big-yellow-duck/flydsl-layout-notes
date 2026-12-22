# BF16 routed experts · FlyDSL and vLLM Triton

The selected FlyDSL graph beat vLLM's default BF16 Triton graph on **50 of 50 tested combinations** from 1 to 8,192 tokens on AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1. The largest speedup was 2.442× at four skewed tokens. One token took 0.438 ms versus 0.866 ms. With 8,192 random tokens the difference shrank to 0.263 ms, about 1%.

The two implementations received the same five tensors and returned a BF16 token matrix. This measures the routed expert portion of one layer. Router scoring, top-k selection, the shared expert, communication and the rest of the model are outside the comparison.

For the [Qwen4-35B-A3B text configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) we use hidden width 2,048, intermediate width 512, 256 experts and top-8 with SiLU. Gate/up is `[256, 1024, 2048]`, down is `[256, 2048, 512]`. Both are contiguous BF16, 1.5 GiB total. We generate the weights and assignments locally. These are synthetic inputs at the model dimensions.

## Choose by captured shape

Use [07 · Route ranks](../07-route-ranks/README.md) for up to 512 tokens and [04 · Sorted weights](../../prefil/04-sorted-weights/README.md) above 512 for this model shape. The [prefill schedule](../../prefil/README.md#pick-a-tile-before-capture) changes tile sizes above 2,048. The harness selects once from the tensor shapes, so changing IDs in the graph's input buffer needs no host routing pass. Neither lesson implements vLLM's full fused-expert API. They accept contiguous BF16 weights, FP32 route weights and Int32 IDs on one ROCm device.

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

Small margins can change with clock behavior, other routing distributions or a tuned vLLM configuration. The graphs were measured on this GPU only. RDNA 4 performance remains unverified.

## Check each new lesson

The promotion test requires a lower median and a strict majority of paired wins on **each** case. The table below is a different run. It interleaves all four ownership lessons with Triton, so these figures differ slightly from the two-way sweep above. Values are **microseconds per replay**. The last column gives wins out of 21 for 05 over 04, 06 over 05, 07 over 06 and 07 over Triton.

| Case | Active experts | 04 | 05 | 06 | 07 | Triton | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `q1` | 8 | 1,375.9 | 589.9 | 471.4 | 439.8 | 865.9 | 21 / 21 / 21 / 21 |
| `q16` | 128 | 5,319.3 | 4,988.4 | 4,412.9 | 4,257.3 | 5,514.8 | 20 / 21 / 21 / 21 |
| `q16s` | 23 | 2,087.2 | 1,878.6 | 1,309.3 | 1,195.7 | 1,598.4 | 19 / 21 / 21 / 21 |
| `q64` | 256 | 17,009.9 | 10,279.2 | 9,102.5 | 8,535.6 | 10,420.7 | 21 / 21 / 21 / 21 |
| `c16` | 128 | 5,084.7 | 4,896.2 | 4,434.8 | 4,271.3 | 5,600.8 | 21 / 21 / 21 / 21 |
| `c16s` | 40 | 2,142.2 | 2,029.0 | 1,667.9 | 1,627.0 | 2,269.2 | 19 / 21 / 21 / 21 |
| `c337` | 16 | 23.47 | 19.88 | 18.54 | 15.33 | 31.20 | 21 / 21 / 21 / 21 |
| `c337s` | 16 | 41.80 | 27.79 | 25.33 | 21.96 | 33.78 | 21 / 21 / 21 / 21 |

The [first run](graphs.json), [confirmation with a different order seed](graphs-confirm.json) and [FlyDSL 0.5.5 check](graphs-flydsl055.json) each passed all 32 comparisons. The [original course harness](../README.md#measurements) also checks lessons 00–07 in order. See the [prefill comparisons](../../prefil/README.md#measurements) for the separate long-prompt progression and its fixed-tile control. The [experiment archive](../../../../../experiments/bf16-expert-ownership/README.md) includes rejected settings.

### Inputs and correctness

- `qT` uses the [fixed-route fixture](../../benchmark.py), seed 15. Slot `s` of token `t` selects `(8*t + s) % 256` before a fixed expert permutation. With the `s` suffix it selects `(t * (t % 5 == 0) + s) % 256`. With `r` it uses the eight highest of 256 synthetic random scores per token, seed 29. All use the same expert permutation and FP32 coefficients for a given T.
- `cT` reproduces the [course cases](../../../../../tools/bench_expert_ownership.py). The 16-token case has the same expert dimensions. The 337-token case uses H=128, I=64, E=16 and top-4. With the `s` suffix, the first `floor(4T/5)` tokens select the same first experts. This explains the two different active counts at 16 skewed tokens.
- The independent Torch calculation uses FP32 matrix products with BF16 roundings at gate/up, SiLU, activation, weighted down and final output. Tolerances are absolute 0.008 and relative 0.018. Each graph must also reproduce a different set of valid IDs in the same storage. The harness overwrites the output with NaNs before each correctness replay, restores the original IDs and checks again after timing.

The [16,384-token diagnostic](../../../../../experiments/bf16-expert-ownership/04-repeat-padding/README.md) falls outside these sweeps. The skewed case had one output outside the Torch tolerance in 33,554,432 elements. The two GPU backends agreed bit for bit. We kept the tolerance and excluded this case from speedup claims.

### Timing and profiling

The comparison calls [vLLM 0.35.0 `fused_experts`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/fused_moe.py) with its normal BF16 defaults. The installation had no tuned configuration file for this device and shape. Each JSON records the selected tile configuration and whether a tuning override was present. A separate rocprofv3 run confirmed two `fused_moe_kernel` dispatches per vLLM call. Both backend graphs include alignment or worklist creation as applicable, the two projections, activation, weighting and final sum. The ownership implementation uses two launches, grouped prefill seven and vLLM five or six.

Graph replay is the only timing boundary. Compilation, buffer allocation, capture, warmup, input creation and correctness checks happen outside it. Each pair of rounds uses a seeded random order followed by its reverse. Device event timestamps on this host gave zero duration. A synchronized host clock covers graph submission through completion. Each sample averages eight replays below 16 tokens, three on larger Qwen4 inputs and 40 on the 337-token fixture.

The [counter CSV](counters.csv) and [worker metadata](counters.json) come from three separately profiled calls per backend and case. The worker invokes warmed kernels directly only to collect counters. It records no latency. `FETCH_SIZE` gives fetch volume in KiB. `SQ_WAVES_sum`, `SQ_INSTS_LDS_sum` and `SQ_WAVE_CYCLES_sum` are totals over the call. Wave cycles can overlap. They cannot be converted into elapsed graph time. The projection columns show the largest workgroup, LDS reservation and register count among projection dispatches. The first projection includes down for the fused ownership kernel.

## Reproduce

Run `python3 tools/check_bf16_moe_results.py` from the repository root to [verify the saved results](../../../../../tools/check_bf16_moe_results.py) without a GPU. It checks source hashes, recomputes medians and paired wins and requires every retained comparison to pass. Experimental wins and losses are both preserved.

For fresh measurements use an idle ROCm GPU. The comparison environment used PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, FlyDSL 0.4.1, vLLM 0.35.0+rocm101, Triton 3.8.0+git669b31ac.rocm10.1.0 and rocprofv3 1.4.1. The GPU was native `gfx1151` with no HSA architecture override. Use `pixi run python` without `--vllm` for the course-only comparisons. To include Triton, run in a ROCm environment containing both vLLM and the tested FlyDSL version, with `ROCM_PATH` pointing to the SDK that supplies `amdgcn/bitcode`.

```bash
export FLYDSL_GPU_ARCH=gfx1151
python tools/compare_expert_ownership.py --vllm --rounds 21 > /tmp/ownership.json
python tools/compare_expert_ownership.py --vllm --rounds 21 --order-seed 123 > /tmp/ownership-confirm.json
python tools/compare_expert_ownership.py --track dispatch --vllm --rounds 21 --order-seed 97 > /tmp/dispatch.json
python tools/compare_expert_ownership.py --track dispatch --vllm --rounds 13 --order-seed 51 --cases q8r q16r q64r q128r q256r q512r q513 q513s q768 q768s q1024r q2048r q4096r q8192r > /tmp/extra-routes.json
python tools/compare_expert_ownership.py --track dispatch --vllm --rounds 13 --order-seed 158 --cases q2049 q2049s q2049r q3072 q3072s q3072r q6144 q6144s q6144r > /tmp/boundaries.json
```

For a separate counter run, expose the SDK's `librocprofiler-sdk-roctx.so.1` on the library path. Run once with `track=ownership` and again with `track=prefil`.

```bash
track=ownership
rocprofv3 --selected-regions -d "/tmp/$track" -o profile --output-format csv \
  --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum SQ_WAVE_CYCLES_sum -- \
  python tools/compare_expert_ownership.py --track "$track" --vllm --profile 3 > "/tmp/$track-worker.json"
python tools/summarize_expert_profile.py "/tmp/$track-worker.json" \
  "/tmp/$track/profile_counter_collection.csv" > "/tmp/$track-counters.csv"
```

The [comparison tool](../../../../../tools/compare_expert_ownership.py) exits unsuccessfully if a checked stage loses a case. The [counter summarizer](../../../../../tools/summarize_expert_profile.py) checks dispatch order and call boundaries. Recreate the plot from the checked-in sweep with `python3 tools/draw_bf16_prefill.py`.

[Ownership](../README.md) · [Prefill](../../prefil/README.md) · [BF16 MoE](../../README.md)
