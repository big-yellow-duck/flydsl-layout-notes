# BF16 MoE · Dedicated prefill kernels

A prompt can route enough tokens to an expert to fill many 16-row tiles. At 2,048 tokens, top-8 and 256 equally loaded experts, each expert gets 64 rows. [Route ranks](../expert-ownership/07-route-ranks/README.md) can process them in several workgroups, each revisiting its weights. The [grouped scheduler](../05-expert-scheduling/README.md) gives us another option. Make the expert's row tile larger and let its waves share weights in LDS.

| Lesson | One change | Checkpoint |
| --- | --- | --- |
| [01 · Row waves](01-row-waves/README.md) | Assign waves to rows as well as columns in a grouped projection. | Wave 7 owns sorted row 50, channel 83. |
| [02 · BF16 contributions](02-bf16-contributions/README.md) | Keep the weighted result in BF16 between down and the FP32 reduction. | The example's 140 route rows occupy 71,680 bytes. |
| [03 · Reuse rows](03-reuse-rows/README.md) | Compute the source row once per thread and reuse it for every K stage. | Thread 32 reads two chunks of the same token. |
| [04 · Sorted weights](04-sorted-weights/README.md) | Scatter the coefficient alongside the route ID. | Both metadata loads for sorted row 50 use byte offset 200. |

All four lessons start with the same five [expert tensors](../README.md#where-the-router-hands-off). Each captured call has seven launches. Four build the worklist on the device. The fifth computes gate, up and SwiGLU. The sixth computes down and writes a weighted contribution to the original slot. The seventh adds valid slots and rounds the output to BF16. The Torch checks include duplicate choices, invalid IDs and empty experts.

## Pick a tile before capture

The settings below apply to `H=2048, E=256, I=512, TOP_K=8`. The [comparison harness](../../../../tools/compare_expert_ownership.py) chooses the implementation by shape at capture time. No scheduling decision reads device IDs on the host.

| Tokens | Implementation | M × N × K per stage | Row waves × column waves | Threads |
| --- | --- | --- | --- | ---: |
| 1–512 | [Route ranks](../expert-ownership/07-route-ranks/README.md) | 16 × 16 × 16 per wave | Varies with token count | 64 or 128 |
| 513–2,048 | [Sorted weights](04-sorted-weights/README.md) | 64 × 32 × 128 | 4 × 2 | 256 |
| Above 2,048 | [Sorted weights](04-sorted-weights/README.md) | 128 × 64 × 64 | 4 × 4 | 512 |

The prefill lessons use the same tile for both projections, prefetch the next K stage and group up to four consecutive row tiles per expert. `Config.row_waves` is the only setting added to the earlier grouped scheduler. The existing M and K choices now reach 128. `config=` and `down_config=` can override the two projection tiles. They must agree on the number of rows in a worklist tile. For other model dimensions, calling a prefill lesson directly defaults to `Config()`.

To reuse storage, create the tensors listed by `_workspace_spec((T, H, E, I, TOP_K))` on the same device as the inputs. For an explicit configuration pass its `block_m` as the second argument. Use a fresh specification if you change lessons. Lesson 02 changes the dtype of `contributions`. Lesson 04 adds `sorted_weights`, one FP32 value per route.

## Measurements

These are median **milliseconds per complete graph replay** on Radeon 8060S (`gfx1151`), FlyDSL 0.4.1. The inputs use [Qwen4-35B-A3B text dimensions](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and synthetic assignments. The Triton column uses vLLM 0.35.0+rocm101 with its default BF16 configuration.

### From route ranks through lesson 03

Speedup in this table is Triton time divided by lesson 03 time.

| Tokens | Routing | Route ranks | 01 | 02 | 03 | Triton | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Balanced | 12.663 | 11.314 | 11.012 | 10.790 | 13.807 | 1.280× |
| 1,024 | Skewed | 17.341 | 12.908 | 12.689 | 12.097 | 15.076 | 1.246× |
| 2,048 | Balanced | 20.114 | 13.173 | 12.454 | 11.677 | 15.291 | 1.310× |
| 2,048 | Skewed | 27.715 | 15.895 | 15.495 | 14.712 | 17.163 | 1.167× |
| 4,096 | Balanced | 36.386 | 18.111 | 16.892 | 15.171 | 17.425 | 1.149× |
| 4,096 | Skewed | 49.041 | 22.599 | 21.713 | 20.143 | 21.270 | 1.056× |
| 8,192 | Balanced | 69.039 | 29.694 | 27.905 | 24.927 | 25.688 | 1.031× |
| 8,192 | Skewed | 89.672 | 32.409 | 30.865 | 29.101 | 29.748 | 1.022× |

A stage needs a lower median and a strict majority of paired wins on **every** case. The [first run](results/graphs.json), [independent confirmation](results/graphs-confirm.json) and [FlyDSL 0.5.5 check](results/graphs-flydsl055.json) each passed all 32 comparisons. These include the three successive changes and the last lesson against Triton. The smallest margin in the first run was 2.2% at 8,192 skewed tokens. The largest absolute error versus the BF16-aware Torch reference was 0.0078125. The [short and long sweep](../expert-ownership/results/README.md) measures only the chosen kernel and Triton, so its medians differ slightly.

### Scatter route weights with the IDs

[Lesson 04](04-sorted-weights/README.md) makes the scale and destination loads independent. The [comparison with 03](results/graphs-04.json) again uses milliseconds per complete replay. Speedup is Triton time divided by lesson 04 time. The last column counts paired wins over 03.

| Tokens | Routing | 03 | 04 | Triton | Speedup | Wins |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Balanced | 10.804 | 10.491 | 13.710 | 1.307× | 21/21 |
| 1,024 | Skewed | 12.132 | 12.011 | 15.177 | 1.264× | 20/21 |
| 2,048 | Balanced | 11.692 | 11.424 | 15.348 | 1.343× | 21/21 |
| 2,048 | Skewed | 14.837 | 14.606 | 17.252 | 1.181× | 21/21 |
| 4,096 | Balanced | 15.224 | 14.984 | 17.508 | 1.168× | 19/21 |
| 4,096 | Skewed | 19.752 | 19.633 | 21.305 | 1.085× | 17/21 |
| 8,192 | Balanced | 24.811 | 24.509 | 25.727 | 1.050× | 16/21 |
| 8,192 | Skewed | 29.510 | 29.275 | 29.982 | 1.024× | 21/21 |

All eight cases passed against both baselines in this run, a [second run with another order seed](results/graphs-04-confirm.json) and the [FlyDSL 0.5.5 run](results/graphs-04-flydsl055.json). The raw files record the candidate's original location in experiments. Its source hash is unchanged after promotion. The extra FP32 array costs 256 KiB at 8,192 tokens.

### Isolate the row layout

The [11-round control](results/controls.json) compares lesson 01 against the earlier grouped lesson with `Config(32, 64, 64, group_m=4)` and against lesson 01 with only `row_waves` changed to one. Four row waves won all 11 rounds against both controls on all eight cases. At fixed M, N and K the speedups ranged from 1.19× to 1.49×. A wave can now reuse a staged weight tile with other row waves. Extra waves cost workgroup resources, so smaller inputs have their own schedule.

### Read the profiler

The [per-call counters](results/counters.csv) and [worker report](results/counters.json) use three separate, untimed calls per backend and case. At 2,048 balanced tokens, the second call's `FETCH_SIZE` fell from 7,011,608 KiB for route ranks to 1,810,525 KiB for row waves. BF16 contributions then halved reduction reads. Reusing rows reduced the first projection's VGPR count from 168 to 128 at 8,192 tokens. The [new profile](results/counters-04.csv) and [worker report](results/counters-04.json) include lesson 04. For the second call at 2,048 balanced tokens, down fetched 543,689 KiB in lesson 03 and 541,744 KiB in lesson 04. Both used 128 VGPRs per lane in down. The small difference in bytes alone does not explain the latency change.

The [workgroup scheduling experiment](../../../../experiments/bf16-expert-ownership/04-grid-stride/README.md) tests a fixed grid of workers across the same worklist. It evens out the tile counts when one expert gets most of the rows. Individual workgroups per tile still won at 8,192 tokens. See [all trials](../../../../experiments/bf16-expert-ownership/README.md) for other alternatives.

## Reproduce

Use the [environment and graph protocol](../expert-ownership/results/README.md#reproduce) from the comparison. Run from the repository root with an idle GPU. The first command now includes all four prefill lessons. Use `--start 3` to repeat the final comparison on its own.

```bash
python tools/compare_expert_ownership.py --track prefil --vllm --rounds 21 > /tmp/prefill.json
python tools/compare_expert_ownership.py --track prefil --start 3 --vllm --rounds 21 > /tmp/sorted-weights.json
python tools/compare_expert_ownership.py --track prefil --start 3 --vllm --rounds 21 --order-seed 123 > /tmp/sorted-weights-confirm.json
python tools/compare_expert_ownership.py --track controls --rounds 11 > /tmp/controls.json
```

[BF16 MoE](../README.md) · [Expert ownership](../expert-ownership/README.md) · [Graph comparison](../expert-ownership/results/README.md)
