# BF16 MoE · Dedicated prefill kernels

A prompt can route enough tokens to an expert to fill many 16-row tiles. At 2,048 tokens, top-8 and 256 equally loaded experts, each expert gets 64 rows. [Route ranks](../expert-ownership/07-route-ranks/README.md) can process them in several workgroups, each revisiting its weights. The [grouped scheduler](../05-expert-scheduling/README.md) gives us another option. Make the expert's row tile larger and let its waves share weights in LDS.

For **medium prompts**, the [tile dispatch lesson](medium/README.md) lets a short tile finish both projections in LDS while other workgroups share weights across larger tiles in the same replay. The five lessons below form the separate long-prompt progression.

| Lesson | One change | Checkpoint |
| --- | --- | --- |
| [01 · Row waves](01-row-waves/README.md) | Assign waves to rows as well as columns in a grouped projection. | Wave 7 owns sorted row 50, channel 83. |
| [02 · BF16 contributions](02-bf16-contributions/README.md) | Keep the weighted result in BF16 between down and the FP32 reduction. | The example's 140 route rows occupy 71,680 bytes. |
| [03 · Reuse rows](03-reuse-rows/README.md) | Compute the source row once per thread and reuse it for every K stage. | Thread 32 reads two chunks of the same token. |
| [04 · Sorted weights](04-sorted-weights/README.md) | Scatter the coefficient alongside the route ID. | Both metadata loads for sorted row 50 use byte offset 200. |
| [05 · Valid routes](05-valid-routes/README.md) | Use the existing valid route count to skip redundant ID checks. | The count changes from 140 to 138 and back to 140. |

All five grouped lessons start with the same five [expert tensors](../README.md#where-the-router-hands-off). Each captured call has seven launches. Four build the worklist on the device. The fifth computes gate, up and SwiGLU. The sixth computes down and writes a weighted contribution to the original slot. The seventh adds valid slots and rounds the output to BF16. The Torch checks include duplicate choices, invalid IDs and empty experts.

## Pick a tile before capture

The settings below apply to `H=2048, E=256, I=512, TOP_K=8`. The [comparison harness](../../../../tools/compare_expert_ownership.py) chooses the implementation by shape at capture time. No scheduling decision reads device IDs on the host.

| Tokens | Implementation | M × N × K per stage | Row waves × column waves | Threads |
| --- | --- | --- | --- | ---: |
| 1–128 | [Workgroup scheduling](../expert-ownership/08-counted-decode/README.md) | 16 × 16 × 16 per wave | Varies with token count | 64 or 128 |
| 129–512 | [Tile dispatch](medium/01-tile-dispatch/README.md) | 16 × 16 × 16 for fused tiles, 64 × 32 × 128 for grouped | 2 fused waves or 4 × 2 grouped | 64 or 256 |
| 513–1,023 | [Sorted weights](04-sorted-weights/README.md) | 64 × 32 × 128 | 4 × 2 | 256 |
| 1,024–2,048 | [Valid routes](05-valid-routes/README.md) | 64 × 32 × 128 | 4 × 2 | 256 |
| Above 2,048 | [Valid routes](05-valid-routes/README.md) | 128 × 64 × 64 | 4 × 4 | 512 |

The [early prefill comparison](../../../../experiments/bf16-expert-ownership/README.md#check-all-distributions) found two losses for lesson 05 on FlyDSL 0.4.1. We keep lesson 04 between the medium and long ranges.

The two grouped projections use the same tile, prefetch the next K stage and group up to four consecutive row tiles per expert. `Config.row_waves` is the only setting added to the earlier grouped scheduler. The existing M and K choices now reach 128. `config=` and `down_config=` can override the two projection tiles. They must agree on the number of rows in a worklist tile. For other model dimensions, calling a prefill lesson directly defaults to `Config()`.

To reuse storage, create the tensors listed by `_workspace_spec((T, H, E, I, TOP_K))` on the same device as the inputs. For an explicit configuration pass its `block_m` as the second argument. Use a fresh specification if you change lessons. Lesson 02 changes the dtype of `contributions`. Lesson 04 adds `sorted_weights`, one FP32 value per route.

## Measurements

These are median **milliseconds per complete graph replay** on Radeon 8060S (`gfx1151`), FlyDSL 0.4.1. The inputs use [Qwen4-35B-A3B text dimensions](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and synthetic assignments. The Triton column uses vLLM 0.35.0+rocm101 with its default BF16 configuration.

### From route ranks through lesson 05

The [51-round progression](results/graphs-through-05.json) interleaves all five grouped lessons, the earlier route-ranks graph and Triton. The promotion rule requires both a lower median and a strict majority of faster pairs for **every case**. All 40 steps between lessons passed. Lesson 05 also beat Triton in all eight cases, winning 408 of 408 paired rounds. The two rightmost columns give wins for lesson 05 over 04 and the ratio `Triton / 05`.

| Tokens | Routing | Route ranks | 01 | 02 | 03 | 04 | 05 | Triton | Wins vs 04 | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Balanced | 12.679 | 11.332 | 11.027 | 10.830 | 10.505 | 10.476 | 13.798 | 32/51 | 1.317× |
| 1,024 | Skewed | 17.419 | 12.938 | 12.734 | 12.144 | 12.043 | 12.006 | 15.083 | 28/51 | 1.256× |
| 2,048 | Balanced | 20.185 | 13.173 | 12.470 | 11.711 | 11.437 | 11.367 | 15.326 | 43/51 | 1.348× |
| 2,048 | Skewed | 27.909 | 15.942 | 15.526 | 14.720 | 14.490 | 14.448 | 17.226 | 36/51 | 1.192× |
| 4,096 | Balanced | 36.560 | 18.099 | 16.887 | 15.171 | 14.940 | 14.839 | 17.479 | 40/51 | 1.178× |
| 4,096 | Skewed | 48.837 | 22.564 | 21.610 | 19.659 | 19.400 | 19.327 | 21.103 | 37/51 | 1.092× |
| 8,192 | Balanced | 69.419 | 29.702 | 27.834 | 24.462 | 24.202 | 23.845 | 25.482 | 49/51 | 1.069× |
| 8,192 | Skewed | 89.897 | 32.245 | 30.389 | 28.262 | 27.927 | 27.573 | 29.529 | 46/51 | 1.071× |

The smallest median gain between lessons was 0.28% at 1,024 balanced tokens. The closest paired decision was 28 wins out of 51 for lesson 05 on the skewed case at that length. The [direct two-lesson checks](#count-valid-routes-once) repeat this step with different measurement orders and compiler versions. The largest absolute error in the 51-round run was 0.0078125.

### From route ranks through lesson 04

In the [complete progression](results/graphs-through-04.json), all six implementations share the same inputs in each of 21 interleaved rounds. Speedup is Triton time divided by lesson 04 time.

| Tokens | Routing | Route ranks | 01 | 02 | 03 | 04 | Triton | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Balanced | 12.645 | 11.292 | 10.973 | 10.776 | 10.489 | 13.811 | 1.317× |
| 1,024 | Skewed | 17.423 | 12.898 | 12.695 | 12.130 | 12.049 | 15.118 | 1.255× |
| 2,048 | Balanced | 20.169 | 13.164 | 12.482 | 11.676 | 11.418 | 15.329 | 1.342× |
| 2,048 | Skewed | 27.899 | 15.918 | 15.542 | 14.748 | 14.509 | 17.296 | 1.192× |
| 4,096 | Balanced | 36.510 | 18.084 | 16.854 | 15.229 | 14.941 | 17.396 | 1.164× |
| 4,096 | Skewed | 49.020 | 22.499 | 21.706 | 19.998 | 19.889 | 21.213 | 1.067× |
| 8,192 | Balanced | 69.122 | 29.639 | 27.882 | 24.406 | 24.074 | 25.504 | 1.059× |
| 8,192 | Skewed | 89.643 | 32.370 | 30.920 | 29.180 | 28.886 | 29.703 | 1.028× |

All **40 comparisons** passed. Each lesson needed a lower median and a strict majority of paired wins over its predecessor on **every** case. We also compared lesson 04 with Triton. The closest decision between lessons was 04 over 03 at 4,096 skewed tokens, with 13 of 21 wins. The largest absolute error versus the BF16-aware Torch reference was 0.0078125. The [shape-based comparison](../expert-ownership/results/README.md) interleaves only the chosen kernel and Triton, so its medians differ slightly.

Lessons 01–03 cite the [first run through lesson 03](results/graphs.json). For instance, at 2,048 balanced tokens those lessons took 13.173, 12.454 and 11.677 ms. At 8,192 balanced tokens lesson 03 reduced the second lesson's 27.905 ms to 24.927 ms. That run, an [independent confirmation](results/graphs-confirm.json) and a [FlyDSL 0.5.5 check](results/graphs-flydsl055.json) each passed 32 comparisons, including lesson 03 against Triton.

### Scatter route weights with the IDs

[Lesson 04](04-sorted-weights/README.md) makes the scale and destination loads independent. In its [direct comparison with 03](results/graphs-04.json), time at 2,048 balanced tokens dropped from 11.692 to 11.424 ms. At 8,192 skewed tokens it fell from 29.510 to 29.275 ms. All eight cases passed against both 03 and Triton in this run, a [second run with another order seed](results/graphs-04-confirm.json) and the [FlyDSL 0.5.5 run](results/graphs-04-flydsl055.json). The raw files record the candidate's original location in experiments. Its source hash is unchanged after promotion. The extra FP32 array costs 256 KiB at 8,192 tokens.

### Count valid routes once

[Lesson 05](05-valid-routes/README.md) uses the existing count at `tile_count[1]` to select a shorter final loop. When it equals `T * TOP_K`, down has written every contribution and the reduction can read them in order without consulting the ID array. Any invalid route takes the whole grid back to the guarded loop. No worklist allocation, tile choice or launcher parameter changes.

The [31-round run](results/graphs-05.json) uses the same eight cases as the earlier progression. The times below are median milliseconds per graph. Wins count the pairs in which 05 was faster than 04. The [confirmation](results/graphs-05-confirm.json) and the [FlyDSL 0.5.5 run](results/graphs-05-flydsl055.json) each passed all eight cases against both 04 and Triton. The smallest margin in the first run was 0.24%. The raw runs identify the candidate at its original path, with the same source hash as the retained lesson.

| Tokens | Routing | 04 | 05 | Triton | Wins vs 04 | Speedup vs Triton |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Balanced | 10.472 | 10.447 | 13.850 | 17/31 | 1.326× |
| 1,024 | Skewed | 12.028 | 11.991 | 15.097 | 26/31 | 1.259× |
| 2,048 | Balanced | 11.447 | 11.368 | 15.315 | 28/31 | 1.347× |
| 2,048 | Skewed | 14.637 | 14.574 | 17.281 | 26/31 | 1.186× |
| 4,096 | Balanced | 15.115 | 14.918 | 17.515 | 26/31 | 1.174× |
| 4,096 | Skewed | 19.966 | 19.800 | 21.438 | 29/31 | 1.083× |
| 8,192 | Balanced | 24.276 | 24.003 | 25.665 | 30/31 | 1.069× |
| 8,192 | Skewed | 29.006 | 28.643 | 29.694 | 27/31 | 1.037× |

The [reduction counters](results/counters-05.csv) and [worker metadata](results/counters-05.json) cover both versions of the final loop on valid assignments. At 8,192 random tokens, the second profiled call executed 117,964,800 reduction instructions in 04 and 66,060,288 in 05. Both launched 524,288 waves for this step. The 44% drop applies to that launch alone. The smaller end-to-end gain includes the unchanged projections.

### Isolate the row layout

The [11-round control](results/controls.json) compares lesson 01 against the earlier grouped lesson with `Config(32, 64, 64, group_m=4)` and against lesson 01 with only `row_waves` changed to one. Four row waves won all 11 rounds against both controls on all eight cases. At fixed M, N and K the speedups ranged from 1.19× to 1.49×. A wave can now reuse a staged weight tile with other row waves. Extra waves cost workgroup resources, so smaller inputs have their own schedule.

### Read the profiler

The [per-call counters](results/counters.csv) and [worker report](results/counters.json) use three separate, untimed calls per backend and case. At 2,048 balanced tokens, the second call's `FETCH_SIZE` fell from 7,011,608 KiB for route ranks to 1,810,525 KiB for row waves. BF16 contributions then halved reduction reads. Reusing rows reduced the first projection's VGPR count from 168 to 128 at 8,192 tokens.

The [new profile](results/counters-04.csv) and [worker report](results/counters-04.json) include lesson 04. For the second call at 2,048 balanced tokens, down fetched 543,689 KiB in lesson 03 and 541,744 KiB in lesson 04. Both used 128 VGPRs per lane in down. The small difference in bytes alone does not explain the latency change.

The [workgroup scheduling experiment](../../../../experiments/bf16-expert-ownership/04-grid-stride/README.md) tests a fixed grid of workers across the same worklist. It evens out the tile counts when one expert gets most of the rows. Individual workgroups per tile still won at 8,192 tokens. See [all trials](../../../../experiments/bf16-expert-ownership/README.md) for other alternatives.

## Reproduce

Use the [environment and graph protocol](../expert-ownership/results/README.md#reproduce) from the comparison. Run from the repository root with an idle GPU. The first command runs the entire grouped progression. Use `--start 4` for the final step alone. To repeat the 0.5.5 check, change the order seed to 117 and use that environment.

```bash
python tools/compare_expert_ownership.py --track prefil --vllm --rounds 51 --order-seed 721 > /tmp/prefill.json
python tools/compare_expert_ownership.py --track prefil --start 4 --vllm --rounds 31 > /tmp/valid-routes.json
python tools/compare_expert_ownership.py --track prefil --start 4 --vllm --rounds 31 --order-seed 123 > /tmp/valid-routes-confirm.json
python tools/compare_expert_ownership.py --track controls --rounds 11 > /tmp/controls.json
```

For the last counter file, include the instruction counter in the [profiler command](../expert-ownership/results/README.md#reproduce) and run the following comparison outside any timing loop.

```bash
rocprofv3 --selected-regions -d /tmp/valid-prof -o profile --output-format csv \
  --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum SQ_WAVE_CYCLES_sum SQ_INSTS_ALL_sum -- \
  python tools/compare_expert_ownership.py --track prefil --start 4 --vllm --profile 3 \
  --cases q1024 q1024s q2048 q2048s q4096 q4096s q6144r q8192 q8192s q8192r > /tmp/valid-worker.json
python tools/summarize_expert_profile.py /tmp/valid-worker.json \
  /tmp/valid-prof/profile_counter_collection.csv > /tmp/valid-counters.csv
```

[BF16 MoE](../README.md) · [Expert ownership](../expert-ownership/README.md) · [Graph comparison](../expert-ownership/results/README.md) · [Integrated dispatch](../07-integrated-dispatch/README.md)
