# SonicMoE on Radeon 8060S

[vLLM TritonExperts.apply](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md) is the main reference. This experiment asks how much the choice of AITER tile shape and physical weight layout matters. These runs have no role in promoting a lesson.

The four retained FlyDSL implementations beat **stock AITER SonicMoE on all 83 cases** from 1 to 8,192 tokens with the same contiguous vLLM weights. They won 1,743 of 1,743 paired graph rounds, with a speedup of 1.246× to 7.004×. [Samples and source hashes](stock/graphs.json) cover balanced, skewed and random top-8 IDs at 28 lengths. A [separate stress run](stock/all-hot.json) with the same eight IDs for every token passed 16 of 16 against SonicMoE. On those inputs the same FlyDSL selection beat [vLLM](../all-hot-triton.json) at 7 of 16 lengths.

| Tokens | Routing | FlyDSL, ms | Stock SonicMoE, ms |
| ---: | --- | ---: | ---: |
| 1 | Balanced | 0.443 | 3.018 |
| 128 | Random | 8.565 | 18.970 |
| 512 | Skewed | 9.689 | 20.642 |
| 2,048 | Random | 13.042 | 22.855 |
| 8,192 | Balanced | 24.599 | 30.647 |
| 8,192 | Skewed | 28.572 | 42.066 |
| 8,192 | Random | 26.511 | 34.507 |

## Match the work

Both graphs consume the same synthetic BF16 activations, BF16 gate/up and down weights, FP32 scores and int32 IDs at the [Qwen4-35B-A3B dimensions](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#inputs-and-correctness). H is 2,048, intermediate width is 512 and each token selects eight of 256 local experts. Every replay includes preparing the expert assignments, both projections, SiLU multiplication, scoring and the final reduction. Router logits, top-k selection, the shared expert and communication are outside the timer.

The [comparison tool](../../../tools/compare_sonicmoe.py) starts where [AITER's fixed top-k layer](https://github.com/ROCm/aiter/blob/d89924130f6f7304b5d4a0c89b4dbde08f4af318/aiter/ops/triton/moe/sonicmoe.py#L1270-L1361) has selected its experts. It calls AITER's own `TC_topk_router_metadata_triton`, `_UpProjection` and `_DownProjection`. The latter two are private entry points at the pinned revision. Inference mode and concatenated SwiGLU match the tensor layout. The two legacy views use `permute(1, 2, 0)`, which copies no data. AITER rebuilds its metadata on every replay.

A synchronized clock measures a batch of eight graph replays below 16 tokens or three at larger sizes, divided by the replay count. The 21 paired rounds use seeded orders and their reverses after three warmups. Compilation, allocation, capture, validation and profiling are outside timing. A lower median and a strict majority of paired wins are both required.

## Match the BF16 rounding

The vLLM-compatible lesson rounds SiLU before multiplying by up, then rounds the weighted down value to BF16. SonicMoE rounds the product of SiLU and up, then rounds down before multiplying by the FP32 route score. Both paths use a BF16 gate/up result and final output.

Each passed an independent Torch calculation with the corresponding rounding and the same tolerances of 0.008 absolute and 0.018 relative. The two original GPU outputs differed beyond tolerance at **one of 197,011,456 elements**. At 1,023 balanced tokens, token 703, channel 586, the contributions in slots 4 and 6 nearly cancel. [Recomputing the dot products in FP64](rounding.json) confirms that the rounding sequence changes the sign of the result.

| SiLU before multiplication | Down before scoring | BF16 output |
| --- | --- | ---: |
| BF16 | FP32 | 0.00793457 |
| BF16 | BF16 | 0.00570679 |
| FP32 | FP32 | 0 |
| FP32 | BF16 | −0.00032806 |

The [rounding control](rounding.patch) changes temporary copies of the four FlyDSL solutions, leaving all lesson sources intact. The scratch copies retain their original routing schedules. For ownership 07 the buffer can hold FP32 weighted contributions. The other three store an unweighted BF16 down result and apply scores in the sum. The patched kernel reproduced SonicMoE's value exactly at the affected position. The [full matched comparison](matched.json) passed 83 of 83 timing cases with 1,743 of 1,743 paired wins. The direct comparison passed at all 197,011,456 output positions.

## Replay with changing routes

[One capture per size](changed-routing.csv) ran balanced, skewed, all-hot and random assignments, then the AITER router's own scores and IDs, then the original inputs again. The all-hot replay also changed the activations and scores. The [test](../check_replays.py) poisons output and FlyDSL workspace storage before replay. On all 13 router cases the captured SonicMoE output and expert counts matched the public `moe_TC_softmax_topk_layer` bit for bit. Across 78 pairs the matched FlyDSL control and SonicMoE passed the same tolerances on all 202,948,608 elements. They differed at the bit level on 84,969 elements.

## Why the settings matter

The [gfx1151 BF16 configuration](https://github.com/ROCm/aiter/blob/d89924130f6f7304b5d4a0c89b4dbde08f4af318/aiter/ops/triton/configs/gfx1151/triton/moe/sonicmoe_bf16/DEFAULT.json) selects `large_NK` for both projections because E = 256 exceeds the medium bucket. That means a 256 × 128 × 64 tile, 16 waves, two stages and grouping by eight M tiles. The [grouped kernel](https://github.com/ROCm/aiter/blob/d89924130f6f7304b5d4a0c89b4dbde08f4af318/aiter/ops/triton/_triton_kernels/moe/sonicmoe/grouped_gemm.py#L82-L131) scans expert offsets to resolve each workgroup. Small expert batches leave many padded rows.

At eight balanced tokens the complete graphs fetched about 386 and 385 MiB respectively in the [separate profiling run](stock/counters.csv). They issued 7.6 million and 720.8 million wave instructions. At 8,192 balanced tokens each expert fills 256 rows. SonicMoE fetched less than FlyDSL there and the latency gap was the smallest of the 83 cases. The [counter metadata](stock/counters.json) describes three warmed calls per case per backend. Profiling supplies no timing samples.

[Eleven other tile settings](tiles.csv) reduced the gap. With the original weights FlyDSL still beat every tested AITER alternative on all nine screened inputs. We also measured a [separate weight layout](tiles-kn.csv) in which **only AITER** receives a contiguous `[expert, K, N]` matrix prepared before capture. The fastest AITER tile per case was then faster on eight of nine cases. This is a best-of-screen result with a one-time transpose excluded. It does not represent the stock configuration, an online selector or a lesson win.

All times are median milliseconds. The two layouts were screened in separate runs.

| Case | Matched FlyDSL | Stock AITER | Fastest tile, original | Matched FlyDSL in second run | Fastest tile, repacked |
| --- | ---: | ---: | ---: | ---: | ---: |
| q8 | 2.294 | 6.541 | 3.950 | 2.294 | 2.215 |
| q64r | 7.505 | 16.775 | 9.310 | 7.527 | 6.598 |
| q256s | 9.280 | 19.528 | 12.147 | 9.278 | 7.954 |
| q512r | 10.314 | 19.843 | 11.908 | 10.381 | 8.246 |
| q1024 | 10.485 | 20.894 | 12.973 | 10.476 | 9.250 |
| q2048s | 14.402 | 24.643 | 17.462 | 14.487 | 12.638 |
| q4096r | 17.426 | 25.342 | 18.907 | 17.678 | 15.107 |
| q8192 | 24.302 | 30.544 | 27.180 | 23.733 | 24.029 |
| q8192s | 28.255 | 41.515 | 32.242 | 27.301 | 27.099 |

The [screen](sweep.py) temporarily provides alternate launch settings to the two grouped GEMMs during capture. AITER's kernels and installation remain unchanged. A label contains M, N, K, waves, row grouping and stages. `stock` and `flydsl-matched` are controls. Each screen has nine interleaved rounds of two replays. The [first probe](probe.json), seven-round [original](layout-vllm.json) and [repacked](layout-kn.json) checks, and [five-round rounding check](match-smoke.json) are separate preliminary runs.

## Reproduce

Use the [ROCm environment](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#reproduce) with FlyDSL 0.4.1. The command uses upstream AITER and needs its headers. The comparison tool records the Git revision, kernel and config hashes and selected tiles. Run from the repository root.

```bash
git clone --filter=blob:none --no-checkout https://github.com/ROCm/aiter.git /tmp/aiter-bf16
git -C /tmp/aiter-bf16 checkout d89924130f6f7304b5d4a0c89b4dbde08f4af318
export PYTHONPATH="/tmp/aiter-bf16${PYTHONPATH:+:$PYTHONPATH}"
export FLYDSL_GPU_ARCH=gfx1151 AITER_TRITON_ONLY=1 SONIC_MOE_USE_QWEN3_TUNED_GEMM=0
unset HSA_OVERRIDE_GFX_VERSION
x=experiments/bf16-expert-ownership
python tools/compare_sonicmoe.py --rounds 21 --order-seed 97 > /tmp/sonic.json
python tools/compare_sonicmoe.py --match-rounding --order-seed 133 > /tmp/sonic-matched.json
python tools/compare_sonicmoe.py --order-seed 42 \
  --cases q8h q16h q32h q64h q128h q129h q256h q512h q513h q1023h q1024h \
          q2048h q2049h q4096h q6144h q8192h > /tmp/sonic-hot.json
python "$x/sonicmoe/diagnose.py" --cases q1023 > /tmp/rounding.json
python "$x/check_replays.py" --sonic --qwen 1 128 129 256 257 384 512 513 1023 1024 2048 2049 8192 > /tmp/replay.csv
python "$x/sonicmoe/sweep.py" > /tmp/tiles.csv
python "$x/sonicmoe/sweep.py" --weight-layout expert-kn --order-seed 73 > /tmp/tiles-kn.csv
```

Expose `librocprofiler-sdk-roctx.so.1` on the library path for the separate counter run.

```bash
rocprofv3 --selected-regions -d /tmp/sonic-counters -o profile --output-format csv \
  --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum SQ_WAVE_CYCLES_sum SQ_INSTS_ALL_sum -- \
  python tools/compare_sonicmoe.py --profile 3 \
    --cases q8 q128r q129s q256r q512s q513 q1024 q2048r q4096s q8192 q8192s \
    > /tmp/sonic-worker.json
python tools/summarize_expert_profile.py /tmp/sonic-worker.json \
  /tmp/sonic-counters/profile_counter_collection.csv > /tmp/sonic-counters.csv
```

[Other experiments](../README.md) · [Primary vLLM benchmark](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md)
