# Does putting dispatch in the lesson change the captured graph?

The [BF16 lesson](../../lessons/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/README.md) bundles four schedules. The [NVFP4 W4A16 lesson](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md) bundles six. Each solution runs independently. This experiment compares each automatic launcher with the standalone lesson selected by its original policy.

**Each integration matched its own selected implementation bit for bit** on 125 fixed entries and 372 changing calls. The median ratio of integrated to original graph time was 1.00008 for BF16 and 1.00011 for NVFP4. These results support using the single-file launchers. They count as integration checks, separate from the [BF16](../bf16-expert-ownership/README.md) and [NVFP4](../nvfp4-moe-rdna3/README.md) optimization comparisons.

The original Qwen4 timings and profiler pairs use the integration in Git revision `6ec8a11`. The [current GPU checks](results/validation.json) and [one-route example](results/switch.json) use the updated lesson. The checks include offset views, top-16 routing, a sparse worklist with 1025 experts and a gate/up bank where expert 512 starts at byte 2³¹.

## Native vLLM comparison

We also ran [the two integrated launchers against vLLM](native.py) at eight recorded sizes covering every preset. Both won all 12 interleaved rounds on all eight inputs. The median speedup across entries was **1.26× for BF16** and **3.79× for NVFP4 W4A16**. Times are medians in milliseconds per complete routed layer. Each gain divides the corresponding Triton time by the integrated time, using the unrounded [samples](results/native.json).

| Tokens | BF16 Triton | BF16 integrated | Gain | NVFP4 Triton | NVFP4 integrated | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.927 | 0.417 | 2.22× | 0.287 | 0.078 | 3.69× |
| 4 | 2.006 | 1.081 | 1.86× | 0.733 | 0.236 | 3.11× |
| 64 | 7.272 | 5.772 | 1.26× | 6.218 | 1.597 | 3.89× |
| 316 | 10.582 | 7.952 | 1.33× | 11.370 | 2.809 | 4.05× |
| 632 | 12.248 | 9.733 | 1.26× | 20.998 | 3.943 | 5.32× |
| 1,224 | 13.424 | 11.569 | 1.16× | 23.616 | 5.362 | 4.40× |
| 2,342 | 14.690 | 13.506 | 1.09× | 26.891 | 7.397 | 3.64× |
| 8,027 | 27.869 | 25.867 | 1.08× | 58.850 | 18.816 | 3.13× |

This pass used FlyDSL 0.5.5, Triton 3.8.0 and the [native ROCm vLLM checkout at 591087e9](https://github.com/big-yellow-duck/vllm/tree/591087e9addd6ab73c4d4f2caf384af4c21b3f33) on the same Radeon 8060S. Its default configurations applied because no matching tuned file was present for this GPU and shape. For a separate search over NVFP4 tile choices see [the tuning controls](../nvfp4-moe-rdna3/README.md#compare-vllm-in-the-native-rocm-environment).

BF16 uses [`TritonExperts.apply`](../../tools/compare_expert_ownership.py). NVFP4 uses the [packed emulation projection twice](../nvfp4-moe-rdna3/compare.py), with BF16 activations, GPU route alignment, SiLU and reduction. Both sides use the same inputs for each pair. The NVFP4 control isolates weight-only execution and omits simulated activation quantization. These are captured expert computations. No vLLM backend was installed or changed. [Native validation](results/native-validation.json) also repeats all 15 boundary lengths per precision, the forced schedules and the isolated practice checks.

## Inkling 2 Mini

Lesson 11 now separates the schedule from the packed load layout. At 54 tokens, Inkling 2 Mini has 432 slots across 128 experts. For the gate projection, K = 2304 fills nine 256-value windows. The down projection has K = 1152, so it uses nine 128-value windows with four scale bytes per lane. The [lesson walkthrough](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md#choose-a-wmma-load-for-each-projection) follows one pair of lanes.

The table summarizes an earlier run of the corresponding vLLM FlyDSL backend on Radeon 8060S, gfx1151, FlyDSL 0.4.1 and BF16 activations. The [49 measurements](results/inkling-flydsl.csv) include a sweep, prefixes of a second 128-request batch and the boundary checks. The baseline already supported SiTU. Each timing is the median of eight interleaved HIP graph replays divided by 44 NVFP4 calls. The 20 physical layers include repeated layers. Each version used the same checkpoint weights in gate-then-up order, real hidden states, top-k IDs and FP32 coefficients. Timings cover the worklist, palettes, both projections, SiTU and the final combine. They exclude routing, one-time checkpoint conversion, MXFP8 layers and the rest of inference.

| Tokens | Previous FlyDSL µs | Updated kernels, previous schedule µs | Updated kernels and schedule µs | Selected schedule |
| ---: | ---: | ---: | ---: | --- |
| 1 | 208.23 | 207.68 | 207.68 | DIRECT |
| 16 | 1884.72 | 917.28 | 917.28 | BATCHED |
| 54 | 3193.43 | 1675.70 | 1529.03 | MIXED |
| 128 | 5038.98 | 3030.41 | 2353.15 | MIXED |
| 512 | 8270.02 | 5310.35 | 4574.67 | MEDIUM |
| 1024 | 10389.92 | 7592.20 | 7252.41 | LONG |
| 2048 | 11891.51 | 11921.01 | 11921.01 | LONG |

At 54 tokens, the kernel changes saved 1517.73 µs with the original schedule. Switching to MIXED saved another 146.67 µs. Every fixed-schedule comparison gave zero relative L2 error. Switching schedules changed the accumulation order, with a maximum per-call relative L2 difference of 0.113%. At 2048 tokens both versions used the same cooperative kernel and the new median was 0.25% higher. This is a shape-specific calibration outside the specialist lesson progression.

At 769 tokens, MEDIUM took 5995 µs versus 6068 µs for LONG. At 1024 tokens the final boundary check favored LONG at 7261 µs versus 7573 µs for MEDIUM. This is why the selector keeps MEDIUM through 1023 for this shape. A [separate five-round comparison](results/inkling-triton.csv) measured 1.60× to 1.95× speedup over Inkling's native Triton NVFP4 experts at 16, 32, 54, 64 and 128 tokens. The CSV includes timings with the gate and router.

For a separate correctness check we replayed activations and routes from [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) against both the standalone solution and the vLLM backend. The outputs matched bit for bit on all 44 NVFP4 calls at each of 1, 4, 16, 54, 256 and 1024 tokens, covering the six schedules in order.

## What gets selected?

[The original BF16 selector](../../tools/compare_expert_ownership.py) takes a shape. [The original NVFP4 selector](../nvfp4-moe-rdna3/replay.py) takes a token count. For the recorded Qwen4 shape both integrated launchers implement these policies locally. Pin an NVFP4 schedule before capture with `config=Schedule.MIXED` or another member of `Schedule`. The graphs read the current device inputs on every replay.

The table gives the number of entries in the [paired sample file](results/paired.json) and the distribution of ratios. Each ratio divides the integrated median by the original median for one entry. Below 1 means the integrated graph took less time. A row with some higher times and some lower times establishes no consistent speedup.

| Precision | Automatic preset | Entries | Minimum | Median | Maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | COUNTED | 77 | 0.9862 | 0.99991 | 1.0041 |
| BF16 | MIXED | 6 | 0.9954 | 1.00108 | 1.0028 |
| BF16 | SORTED | 6 | 0.9993 | 1.00073 | 1.0086 |
| BF16 | VALID | 36 | 0.9929 | 0.99998 | 1.0112 |
| NVFP4 | DIRECT | 10 | 0.9979 | 1.00026 | 1.0024 |
| NVFP4 | STRIPS | 23 | 0.9970 | 1.00024 | 1.0023 |
| NVFP4 | BATCHED | 44 | 0.9856 | 0.99997 | 1.0049 |
| NVFP4 | MIXED | 6 | 0.9929 | 0.99841 | 1.0025 |
| NVFP4 | MEDIUM | 9 | 0.9918 | 0.99941 | 1.0058 |
| NVFP4 | LONG | 33 | 0.9824 | 1.00048 | 1.0341 |

The integrated median was lower in 62 of 125 BF16 pairs and 61 of 125 NVFP4 pairs. The largest difference occurred on `int4/gsm8k-long-3000-p50`, with 2,342 tokens. NVFP4 took 7.657 ms integrated versus 7.404 ms original. We [repeated both precisions](recheck.py) for every entry with an absolute difference over 2%. This was the only such entry. In [48 more interleaved rounds](results/recheck.json), its NVFP4 times were 8.158 ms integrated and 8.179 ms original. The initial slowdown did not reproduce. The table retains the first run.

## Change one route in the same graph

[`switch_route.py`](switch_route.py) uses the [316-token recording](../qwen4-bf16-comparison/routing/replays/queue1/mixed-129-512-p50.npz). It captures each automatic launcher once. It then changes `topk_ids[4,3]` from 225, observes the worklists and restores the original ID. The coefficient stays fixed. Each edit is independent. The [three snapshots per precision](results/switch.json) come from the GPU.

| Call | Expert after edit | Recorded split | Edited split | `out[4,5]` before and after |
| --- | --- | --- | --- | --- |
| BF16 | 98 grows from 16 to 17 rows | 168 fused, 43 grouped | 167 fused, 44 grouped | 0.1962890625 to 0.24609375 |
| NVFP4 | 28 grows from 4 to 5 rows | 95 dot, 195 WMMA gates | 94 dot, 196 WMMA gates | 0.1962890625 to 0.12890625 |

The BF16 edit changed only token 4. The NVFP4 edit also changed five output channels for token 215, which already selected expert 28. Its largest difference was 0.001953125 at channel 1464. Switching from dot products to WMMA changes the order of the gate/up accumulation. Two values in the four existing activation rows changed after BF16 rounding. For example, route 1723, channel 9 went from 0.0751953125 to 0.07568359375.

We inverted the scatter permutation and compared those same four rows with separate gate controls. They matched forced `BATCHED` before the edit and forced `MEDIUM` afterward, exactly. Both outputs passed the PyTorch check. Both precisions restored the original output bit for bit when the original ID returned.

## Inputs and timing

* The pinned environment used an AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. The [three manifests](../qwen4-bf16-comparison/routing/replays/) contain 45, 27 and 53 entries. Two entries share identical file contents. The 125 entries represent 124 distinct file hashes and receive equal weight. They sample recorded coding, GSM8K and general workloads from the INT4 model.
* `H=2048`, `E=256`, `I=512` and `S=8`. The packed checkpoint and hidden states are seeded. BF16 uses the independent expansion of that same checkpoint. The [driver](replay_dispatch.py) compares like precision with like precision. The native vLLM comparison above uses its own environment.
* Each pair shares its inputs and preallocated workspace, with separate output buffers and serial replays. We verified identical workspace shapes, names and dtypes. For small active sets, a graph rotates through identical checkpoint copies at distinct addresses to cover at least 64 MiB of active weight data. Time is divided by the number of copies and replays.
* Compile, warm up and capture first. Change all IDs by one modulo 256, reverse the coefficients and replay. Restore and replay again. Before each check, poison scratch and outputs. Compare the two implementations exactly and check the output against a separate PyTorch decode and FP32 matmuls with BF16 rounding. Tolerances are `rtol=0.018` and `atol=0.008`. The largest observed absolute difference from that reference across the fixed checks was 0.015625.
* Time only synchronized graph replay batches. Each entry gets 12 interleaved rounds. Reverse the order on alternate rounds. Each sample uses 12 replays through four tokens, four through 128, two through 1,000 and one above that. Every required GPU operation from the original buffers to the reduced output is included. Input replacement, verification and profiling stay outside those intervals. These measurements exclude the router, shared experts and serving.
* The [372-call archive](../bf16-expert-ownership/08-counted-decode/fixtures.zip) exercises changing hidden states, IDs and coefficients on one 64-token graph per implementation. This separate check verifies outputs without timing. Maximum absolute error against PyTorch was 0.0078125 for both precisions.

## Boundaries and profiles

[`check_dispatch.py`](check_dispatch.py) checks selectors from 0 through 8,192 at the Qwen4 dimensions and at an alternate shape, including explicit overrides, invalid configuration values, aliasing and zero tokens. It checks 15 Qwen4 lengths on the GPU covering all cutoffs and the BF16 tile change at 2,049. Two deliberately unaligned shapes per preset and five states per graph give 100 forced checks. It also runs each isolated solution, starter and temporary completion. [Validation records](results/validation.json)

[`rocprofv3` records](results/counters.csv) pair 101 dispatches across [eight inputs per precision](results/profile.json). The profiler runs separately on warmed calls so it can identify each kernel. Geometry, wave count and LDS allocation matched throughout. Scratch use was zero. VGPR counts matched for 98 pairs. The integrated direct and strip palette kernels used 24 registers per thread versus 32. The mixed NVFP4 index kernel used 40 versus 48. The 2,342-token NVFP4 pair matched on VGPRs as well. Counter values are observations from this pass. Use the uninstrumented graph runs for latency.

## Reproduce

From the repository root, use the pinned environment. The first command after setting `bench` checks the recorded dispatch experiments without running GPU kernels. The audit reads the original NVFP4 lesson and driver from Git revision `6ec8a11`, so include that commit in the local history. The remaining commands write new observations to a temporary directory. Use a quiet device and run the timing and profiling commands separately.

```bash
bench=experiments/moe-integrated-dispatch
pixi run --frozen python "$bench/audit.py"
dest=$(mktemp -d)
pixi run --frozen python "$bench/check_dispatch.py" --output "$dest/validation.json"
pixi run --frozen python "$bench/switch_route.py" --output "$dest/switch.json"
pixi run --frozen python "$bench/replay_dispatch.py" --output "$dest/paired.json"
pixi run --frozen python "$bench/recheck.py" "$dest/paired.json" --output "$dest/recheck.json"
pixi run --frozen rocprofv3 --selected-regions -d "$dest" -o profile \
  --output-format csv --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum \
  SQ_WAVE_CYCLES_sum SQ_INSTS_ALL_sum -- python "$bench/profile_dispatch.py" "$dest/profile.json"
pixi run --frozen python "$bench/profile_dispatch.py" "$dest/profile.json" \
  --counters "$dest/profile_counter_collection.csv" > "$dest/counters.csv"
```

For the native comparison, use the [ROCm environment with compiled vLLM operators](../nvfp4-moe-rdna3/README.md#compare-vllm-in-the-native-rocm-environment). Set `VLLM_ROOT` to that checkout and use the same `bench` and `dest` variables as above.

```bash
export PATH="$VLLM_ROOT/.venv/bin:$PATH" PYTHONPATH="$VLLM_ROOT"
export VLLM_ROCM_USE_AITER=0 VLLM_MOE_PADDING=0 VLLM_ROCM_MOE_PADDING=0
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
python "$bench/check_dispatch.py" --output "$dest/native-validation.json"
python "$bench/native.py" --output "$dest/native.json"
```

[BF16 MoE](../../lessons/01-gpu-programming/15-bf16-moe/README.md) · [NVFP4 W4A16 MoE](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/README.md) · [Experiment index](../README.md)
