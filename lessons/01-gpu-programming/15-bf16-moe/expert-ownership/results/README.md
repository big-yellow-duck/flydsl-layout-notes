# BF16 routed experts · FlyDSL and vLLM Triton

[07 · Integrated dispatch](../../07-integrated-dispatch/README.md) puts the four selected schedules in one file. Its [graph replay checks](../../../../../experiments/moe-integrated-dispatch/README.md) compare the bundled paths with the original standalone launchers used for the shape policy.

**Current short graph.** [Workgroup scheduling](../08-counted-decode/README.md) now runs through 128 tokens. On [180 recorded calls](../../../../../experiments/bf16-expert-ownership/08-counted-decode/README.md), it beat both ownership 07 and `TritonExperts.apply`. The original synthetic sweeps below used [route ranks](../07-route-ranks/README.md) at those sizes. The longer branches are unchanged.

The [new dispatch tests](../../../../../experiments/bf16-expert-ownership/08-counted-decode/README.md#synthetic-dispatch-checks) passed 23/23 synthetic short cases and all three switches to the medium graph at 129 tokens. Triton still won at 16, 32 and 64 tokens when every token selected the same eight experts.

In the original sweep on AMD Radeon 8060S (`gfx1151`), the selected FlyDSL graph beat vLLM's default BF16 `TritonExperts.apply` graph in **83 of 83 tested cases**. FlyDSL won 1,739 of 1,743 paired rounds. One token took **0.436 ms versus 0.861 ms**. At 8,192 tokens with random top-8 IDs, the medians were **26.787 ms versus 27.483 ms**.

These cases use balanced, skewed and random top-8 routing. In a [separate stress test](../../../../../experiments/bf16-expert-ownership/README.md#every-token-chooses-the-same-experts), every token selected the same eight experts. The retained dispatch won 7 of 16 sizes there. [AITER SonicMoE](../../../../../experiments/bf16-expert-ownership/sonicmoe/README.md) remains a secondary experiment.

The comparison starts from the same five tensors after routing. It includes all device scheduling, alignment, projection, activation, weighting and reduction work through the final BF16 token matrix. Router scoring, top-k selection, the shared expert, distributed communication and the rest of the model are outside the timing boundary.

For the [Qwen4-35B-A3B text configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) we use hidden width 2,048, intermediate width 512, 256 experts and top-8 with SiLU. Gate/up is `[256, 1024, 2048]`, down is `[256, 2048, 512]`. Both are contiguous BF16, 1.5 GiB total. We generate the weights and assignments locally. These are synthetic inputs at the model dimensions.

## Choose by captured shape

The [comparison harness](../../../../../tools/compare_expert_ownership.py) chooses from tensor shapes before capture. It never reads the routing values on the host to choose a faster graph. Workgroups read the current assignments during each replay.

| Tokens | Selected graph | Launches | How a workgroup gets a tile |
| ---: | --- | ---: | --- |
| 1–128 | [Workgroup scheduling](../08-counted-decode/README.md) | 3 | Count live batches on the GPU, then let each worker cross expert boundaries. |
| 129–512 | [Tile dispatch](../../prefil/medium/01-tile-dispatch/README.md) | 8 | Keep up to 16 live rows in LDS. Give larger tiles to the grouped projections. |
| 513–1,023 | [Sorted weights](../../prefil/04-sorted-weights/README.md) | 7 | Read a 64-row worklist tile and its sorted FP32 coefficients. |
| 1,024–2,048 | [Valid routes](../../prefil/05-valid-routes/README.md) | 7 | Use the same tile and check the total route count before reducing slots. |
| 2,049–8,192 | [Valid routes](../../prefil/05-valid-routes/README.md) | 7 | Use 128-row tiles to share each weight read across more routed rows. |

The [medium comparison](../../prefil/medium/README.md#graph-results) tests the switch at 129. The [early prefill trials](../../../../../experiments/bf16-expert-ownership/README.md#check-all-distributions) explain why 04 stays in use until 1,024. The [grouped lesson progression](../../prefil/README.md#measurements) tests the four longer lengths. See the [previous 50 cases](through-04.md) for the older two-schedule measurements.

## Where the lesson fits in vLLM

For single-device BF16 SiLU with router weights applied after down, the five positional inputs to `moe_bf16(x, w1, w2, topk_weights, topk_ids)` match the common [routed expert handoff](../../README.md#where-the-router-hands-off). It returns a BF16 tensor of shape `[T, H]`. Both projection weights are already in vLLM order. No weight conversion or host routing pass is needed.

The lesson is **not a drop-in vLLM backend**. The [modular Triton implementation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/experts/triton_moe.py) has an `apply` method that writes a supplied output and takes two workspaces sized by `workspace_shapes`. It also supports expert maps, different activation and quantization settings, and other choices about when to apply the route weight. The lessons have their own `out=` and `workspace=` contract and implement the measured subset. A vLLM adapter would need to honor its workspace contract, select supported calls and leave other configurations on the original backend.

### Direct comparison with TritonExperts.apply

These are two independent graph sweeps on identical synthetic inputs. Every case had 21 paired rounds with alternating order. A case passes when the FlyDSL median is lower and more than half the pairs favor FlyDSL. Speedup is the ratio of Triton's median time to FlyDSL's.

| vLLM entry point | FlyDSL | Cases passed | Faster pairs | Smallest speedup | Largest speedup |
| --- | --- | ---: | ---: | --- | --- |
| [TritonExperts.apply](dispatch/triton-experts.json) | 0.4.1 | 83/83 | 1,739/1,743 | 1.023× at 6,144 random | 2.409× at 4 skewed |
| [fused_experts](dispatch/graphs.json) | 0.4.1 | 83/83 | 1,741/1,743 | 1.019× at 6,144 random | 2.409× at 4 skewed |

Small margins can change with routing, GPU clocks, hardware or a tuned Triton configuration. These runs used one device with the vLLM defaults. RDNA 4 performance remains unverified.

![TritonExperts.apply graph time divided by FlyDSL time for balanced and skewed routes at powers of two.](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/results/speedup-latest.svg)

### All 83 modular comparisons

The chart shows 27 cases. The table gives all 83 measured combinations against `TritonExperts.apply` on FlyDSL 0.4.1. Each time cell lists **FlyDSL / Triton in milliseconds per graph**. At one token balanced and skewed routing coincide.

| Tokens | Balanced (ms) | Speedup | Skewed (ms) | Speedup | Random (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.436 / 0.861 | 1.975× | — | — | 0.426 / 0.853 | 2.001× |
| 2 | 0.686 / 1.310 | 1.909× | 0.435 / 0.938 | 2.157× | 0.684 / 1.314 | 1.919× |
| 4 | 1.281 / 2.011 | 1.570× | 0.448 / 1.079 | 2.409× | 1.260 / 2.004 | 1.590× |
| 8 | 2.283 / 3.347 | 1.466× | 1.096 / 1.813 | 1.654× | 2.168 / 3.339 | 1.540× |
| 16 | 4.250 / 5.561 | 1.308× | 1.216 / 1.589 | 1.307× | 3.681 / 4.888 | 1.328× |
| 32 | 8.454 / 10.199 | 1.206× | 1.625 / 2.196 | 1.352× | 5.771 / 6.922 | 1.199× |
| 64 | 8.529 / 10.427 | 1.223× | 2.648 / 3.571 | 1.349× | 7.501 / 9.211 | 1.228× |
| 128 | 8.704 / 12.496 | 1.436× | 5.064 / 7.518 | 1.485× | 8.569 / 12.053 | 1.407× |
| 129 | 8.655 / 12.143 | 1.403× | 4.859 / 7.194 | 1.481× | 8.521 / 11.831 | 1.388× |
| 160 | 8.703 / 12.222 | 1.404× | 6.396 / 8.761 | 1.370× | 8.651 / 12.016 | 1.389× |
| 192 | 8.742 / 12.338 | 1.411× | 7.245 / 10.379 | 1.433× | 8.761 / 12.254 | 1.399× |
| 224 | 8.784 / 12.286 | 1.399× | 8.150 / 11.677 | 1.433× | 8.800 / 12.241 | 1.391× |
| 256 | 8.830 / 12.392 | 1.403× | 9.331 / 13.144 | 1.409× | 8.878 / 12.363 | 1.393× |
| 257 | 8.828 / 12.393 | 1.404× | 9.335 / 13.201 | 1.414× | 8.883 / 12.332 | 1.388× |
| 320 | 8.905 / 12.470 | 1.400× | 9.500 / 13.632 | 1.435× | 9.206 / 12.417 | 1.349× |
| 384 | 9.001 / 12.550 | 1.394× | 9.369 / 13.818 | 1.475× | 9.494 / 12.454 | 1.312× |
| 448 | 9.092 / 12.581 | 1.384× | 9.504 / 14.194 | 1.493× | 9.797 / 12.573 | 1.283× |
| 512 | 9.195 / 12.466 | 1.356× | 9.675 / 14.426 | 1.491× | 10.342 / 12.735 | 1.231× |
| 513 | 10.017 / 12.919 | 1.290× | 10.783 / 13.936 | 1.292× | 10.029 / 12.907 | 1.287× |
| 768 | 10.328 / 13.534 | 1.310× | 11.384 / 14.559 | 1.279× | 10.284 / 13.259 | 1.289× |
| 1,023 | 10.517 / 13.757 | 1.308× | 12.095 / 15.271 | 1.263× | 10.561 / 13.726 | 1.300× |
| 1,024 | 10.473 / 13.862 | 1.324× | 12.016 / 15.118 | 1.258× | 10.516 / 13.656 | 1.299× |
| 2,048 | 11.369 / 15.416 | 1.356× | 14.597 / 17.315 | 1.186× | 13.086 / 15.026 | 1.148× |
| 2,049 | 12.901 / 15.378 | 1.192× | 15.424 / 17.338 | 1.124× | 12.979 / 14.997 | 1.156× |
| 3,072 | 13.960 / 16.406 | 1.175× | 17.556 / 19.420 | 1.106× | 14.022 / 15.930 | 1.136× |
| 4,096 | 14.966 / 17.451 | 1.166× | 19.839 / 21.349 | 1.076× | 17.851 / 18.764 | 1.051× |
| 6,144 | 22.043 / 23.238 | 1.054× | 24.376 / 25.693 | 1.054× | 21.864 / 22.373 | 1.023× |
| 8,192 | 24.120 / 25.561 | 1.060× | 28.787 / 29.959 | 1.041× | 26.787 / 27.483 | 1.026× |

### What the profiler saw

The [counter table](dispatch/counters.csv) and [worker metadata](dispatch/counters.json) cover three separately instrumented calls per case. The table below uses the second call. Each entry lists FlyDSL first, then `TritonExperts.apply`. Fetch volume and LDS instructions include every launch in the call.

| Tokens | Routing | Launches | Fetch (MiB) | LDS instructions (millions) |
| ---: | --- | ---: | ---: | ---: |
| 1 | Balanced | 2 / 5 | 48.1 / 48.1 | 0.1 / 0.5 |
| 128 | Random | 2 / 6 | 1,604.9 / 1,522.7 | 2.2 / 23.1 |
| 129 | Random | 8 / 6 | 1,598.6 / 1,523.5 | 2.1 / 29.3 |
| 512 | Skewed | 8 / 6 | 1,702.2 / 1,767.6 | 12.9 / 35.5 |
| 513 | Random | 7 / 6 | 1,576.8 / 1,601.1 | 49.3 / 44.0 |
| 1,023 | Random | 7 / 6 | 1,619.4 / 1,669.9 | 49.3 / 44.0 |
| 1,024 | Random | 7 / 6 | 1,619.9 / 1,674.1 | 49.3 / 44.0 |
| 2,048 | Balanced | 7 / 6 | 1,726.2 / 1,840.7 | 49.3 / 44.0 |
| 2,049 | Skewed | 7 / 6 | 2,102.6 / 2,255.8 | 90.8 / 60.6 |
| 6,144 | Random | 7 / 6 | 2,536.5 / 3,504.3 | 132.1 / 88.1 |
| 8,192 | Random | 7 / 6 | 3,018.5 / 4,299.1 | 161.8 / 107.9 |

At 6,144 random tokens, down issued **372.2 million wave instructions** on FlyDSL and **155.1 million** on Triton. Down accumulated 12.45 and 7.85 billion wave cycles respectively. At 8,192 random tokens the same instruction counts rose to 471.1 and 189.8 million. The extra work in down helps explain the narrow lead despite lower total fetch volume. These hardware counts overlap in time and are separate from the graph measurements.

The [grid-stride experiment](../../../../../experiments/bf16-expert-ownership/04-grid-stride/README.md) isolates scheduling. With expert sizes 256, 32, 96 and 128, four workgroups of 32-row tiles went from loads of 8, 1, 3 and 4 tiles to four apiece. Their graph took 24.67 µs versus 32.97 µs with one expert per workgroup. The existing grouped kernel took 18.04 µs. At 8,192 skewed tokens, the 40-worker variant used more registers and fetched twice as much data in down as the grouped baseline. That experiment motivated keeping a whole workgroup on each small fused tile and using grouped projections for larger tiles.

## Check each new lesson

The [comparison of 07 and 08](graphs-08.json) and its [confirmation](graphs-08-confirm.json) cover the same eight cases as the earlier progression below. All 16 passed. The [complete progression](gfx1151-08.csv) runs from the naive baseline through 08.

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

- `qT` uses the [fixed-route fixture](../../benchmark.py), seed 15. Slot `s` of token `t` selects `(8*t + s) % 256` before a fixed expert permutation. With the `s` suffix it selects `(t * (t % 5 == 0) + s) % 256`. With `r` it uses the eight highest of 256 synthetic random scores per token, default seed 29. Suffix `h` repeats the same eight distinct IDs for every token. All use the same expert permutation and FP32 coefficients for a given T.
- `cT` reproduces the [course cases](../../../../../tools/bench_expert_ownership.py). The 16-token case has the same expert dimensions. The 337-token case uses H=128, I=64, E=16 and top-4. With the `s` suffix, the first `floor(4T/5)` tokens select the same first experts. This explains the two different active counts at 16 skewed tokens.
- The independent Torch calculation uses FP32 matrix products with BF16 roundings at gate/up, SiLU, activation, weighted down and final output. Tolerances are absolute 0.008 and relative 0.018. Each graph must also reproduce a different set of valid IDs in the same storage. The harness overwrites the output with NaNs before each correctness replay, restores the original IDs and checks again after timing.

The [16,384-token diagnostic](../../../../../experiments/bf16-expert-ownership/04-repeat-padding/README.md) falls outside these sweeps. The skewed case had one output outside the Torch tolerance in 33,554,432 elements. The two GPU backends agreed bit for bit. We kept the tolerance and excluded this case from speedup claims.

### Timing and profiling

The primary comparison calls `TritonExperts.apply` with preallocated modular workspaces. The companion run calls [vLLM 0.35.0 `fused_experts`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/fused_moe.py) with its normal BF16 defaults. The installation had no tuned configuration file for this device and shape. Each JSON records the selected tile configuration and whether a tuning override was present. A separate rocprofv3 run confirmed two `fused_moe_kernel` dispatches per vLLM call. Both backend graphs include alignment or worklist creation as applicable, the two projections, activation, weighting and final sum. The original ownership graph uses two launches and lesson 08 uses three on short Qwen4 inputs. Tile dispatch uses eight, grouped prefill seven and vLLM five or six.

Graph replay is the only timing boundary. Compilation, buffer allocation, capture, warmup, input creation and correctness checks happen outside it. Each pair of rounds uses a seeded random order followed by its reverse. Device event timestamps on this host gave zero duration. A synchronized host clock covers graph submission through completion. Each sample averages eight replays below 16 tokens, three on Qwen4 inputs with 16 or more tokens and 40 on the 337-token fixture.

The [ownership counter CSV](counters.csv) and [worker metadata](counters.json) come from three separately profiled calls per backend and case. The worker invokes warmed kernels directly only to collect counters. It records no latency. `FETCH_SIZE` gives fetch volume in KiB. `SQ_WAVES_sum`, `SQ_INSTS_LDS_sum` and `SQ_WAVE_CYCLES_sum` are totals over the call. Wave cycles can overlap. They cannot be converted into elapsed graph time. The projection columns show the largest workgroup, LDS reservation and register count among projection dispatches. The first projection includes down for the fused ownership kernel.

## Reproduce

Run `python3 tools/check_bf16_moe_results.py` from the repository root to [verify the saved results](../../../../../tools/check_bf16_moe_results.py) without a GPU. It checks source hashes, recomputes medians and paired wins and requires every retained comparison to pass. Experimental wins and losses are both preserved.

For fresh measurements use an idle ROCm GPU. The comparison environment used PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, FlyDSL 0.4.1, vLLM 0.35.0+rocm101, Triton 3.8.0+git669b31ac.rocm10.1.0 and rocprofv3 1.4.1. The GPU was native `gfx1151` with no HSA architecture override. Use `pixi run python` without `--vllm` for the course-only comparisons. To include Triton, run in a ROCm environment containing both vLLM and the tested FlyDSL version, with `ROCM_PATH` pointing to the SDK that supplies `amdgcn/bitcode`.

```bash
export FLYDSL_GPU_ARCH=gfx1151
python tools/compare_expert_ownership.py --through 7 --vllm --rounds 21 > /tmp/ownership.json
python tools/compare_expert_ownership.py --through 7 --vllm --rounds 21 --order-seed 123 > /tmp/ownership-confirm.json
python tools/compare_expert_ownership.py --track dispatch --vllm --rounds 21 --order-seed 97 > /tmp/dispatch.json
python tools/compare_expert_ownership.py --track dispatch --triton-experts --rounds 21 --order-seed 199 > /tmp/triton-experts.json
```

The dispatch commands use the latest lesson for short inputs. To rerun the original short comparisons, replace `--track dispatch` with `--track ownership --start 7 --through 7` and select the same short inputs with `--cases`. The [new short comparison](../../../../../experiments/bf16-expert-ownership/08-counted-decode/README.md#reproduce) includes the current commands for 08.

For the counter run, expose the SDK's `librocprofiler-sdk-roctx.so.1` on the library path. The [counter summarizer](../../../../../tools/summarize_expert_profile.py) checks dispatch order and call boundaries.

```bash
rocprofv3 --selected-regions -d /tmp/dispatch-prof -o profile --output-format csv \
  --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum SQ_WAVE_CYCLES_sum SQ_INSTS_ALL_sum -- \
  python tools/compare_expert_ownership.py --track dispatch --triton-experts --profile 3 \
  --cases q1 q16s q128r q129r q256r q257 q384r q512s q513r q1023r q1024r q2048 q2049s q6144r q8192r \
  > /tmp/dispatch-worker.json
python tools/summarize_expert_profile.py /tmp/dispatch-worker.json \
  /tmp/dispatch-prof/profile_counter_collection.csv > /tmp/dispatch-counters.csv
```

The [comparison tool](../../../../../tools/compare_expert_ownership.py) exits unsuccessfully if a checked stage loses a case. For the older ownership profile, use `--track ownership --through 7 --vllm --profile 3` with its default cases. Recreate the figures with `python3 tools/draw_bf16_prefill.py`.

[Ownership](../README.md) · [Medium prompts](../../prefil/medium/README.md) · [Grouped prefill](../../prefil/README.md) · [BF16 MoE](../../README.md)
