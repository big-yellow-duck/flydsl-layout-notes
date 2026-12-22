# Qwen4-35B-A3B expert routing in the first mixed queue

**This trace motivated [lesson 08](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/README.md).** The selector in these tables refers to lesson 07, which was the baseline when we collected the trace. See the [measured scheduling results](../../bf16-expert-ownership/08-counted-decode/README.md) for the follow-up. In this queue, 82.7% of input rows went through the M ≤ 128 branch of the selector. The three experimental large-prefill variants would change grouping for 1.29% of all routed assignments. Their relative speed remains unmeasured on these routes.

[Activation counts by expert](results/queue1/activation_counts.csv) · [Layer summaries](results/queue1/layers.csv) · [Actual step sizes](results/queue1/by_m.csv) · [Replay cases](replays/queue1/manifest.csv) · [Method](METHOD.md) · [Reproduction](REPRODUCE.md)

The [workload and context checks](PATTERNS.md) compare this queue with 56 separate requests. The busiest experts were most consistent across GSM8K math answers and least consistent across general-use answers.

## What ran

One offline vLLM queue on the Radeon 8060S admitted up to 64 simultaneous text requests. The mix was 59 HumanEval coding prompts, 58 GSM8K questions and 59 Dolly instructions. All 176 requests reached EOS and produced answer tokens after a single closing thinking marker. The 65,536-token output limit left room for the longest generation of 11,674 tokens. Median output was 457 tokens.

The model used [Qwen's original BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B) for the router and other non-routed weights. Only the routed projections used [Intel's INT4 weights](https://huggingface.co/intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound), expanded into BF16 buffers for vLLM's TritonExperts. This is a proxy for BF16 routing. A full-precision model can select different IDs as its hidden states evolve.

The recorder observed **164,347 input rows, 11,674 steps, 466,960 layer calls and 52,591,040 expert assignments**. An [independent recount](results/queue1/recount.json) matched all steps and layers. No input positions were recomputed. The 40 layers each have 256 routed experts and select eight per token. Each layer has its own IDs. The shared expert is outside this count.

## Answers have a different distribution

The busiest expert changed between reasoning and answer inputs in **37 of 40 layers** when pooling the queue. The two phases shared an average of 1.98 of their eight busiest expert IDs per layer. The task mix also changed between phases. Looking within each task, the busiest ID changed in 19 coding layers, 16 math layers and 29 general-use layers. This favors scheduling from current counts over assigning particular IDs a permanent priority.

| Inputs | Tokens | Busiest expert, % of tokens | Busiest eight, % of assignments | Effective experts | Shared with next token, out of 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt | 24,309 | 34.3% | 19.8% | 97.6 | 3.00 |
| Reasoning | 75,919 | 25.4% | 17.3% | 100.7 | 3.41 |
| Answer after thinking | 63,943 | 18.1% | 13.2% | 131.6 | 3.19 |

Each row pools tokens within each layer. The percentages and effective expert counts are medians across layers. The last column averages consecutive token pairs inside the same request and phase. Effective experts is the inverse sum of squared assignment shares. It measures concentration. A single scheduler step may activate a different number of experts.

The other 176 routed inputs were the closing `</think>` markers. The model sampled 140,214 output tokens. The last one in each response was EOS, which does not feed back through the model. See [phase totals](results/queue1/domains.csv), [step composition](results/queue1/steps.csv.gz) and [changes in expert IDs](results/queue1/reasoning_vs_answer.csv).

### Distribution within the answer

| Workload | Requests | Answer inputs | Busiest expert, % of tokens | Busiest eight, % of assignments | Effective experts | Largest observed layer rate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Coding | 59 | 25,270 | 34.6% | 20.5% | 83.6 | L16 E76, 82.5% |
| GSM8K | 58 | 8,862 | 50.2% | 28.9% | 55.1 | L24 E112, 98.2% |
| General | 59 | 29,811 | 23.7% | 17.7% | 93.9 | L3 E158, 56.8% |

GSM8K was the most concentrated. For example, layer 24 expert 112 received 8,704 of its 8,862 answer inputs. A high rate for one expert can coexist with many active experts because each token selects seven others. The mixed distribution is broader because the workloads favor different IDs.

For a check at the same M and request mix, we selected one real token per request at matched fractional positions in each phase. In [reconstructed 64-request batches](results/queue1/matched_phases.csv), the median active count rose from 154 during reasoning to 169 during answers, while the p95 busiest count fell from 30 to 24. The measured vLLM steps below include both phases together.

### Why the output limit matters

Truncating these same histories at 192 output tokens would retain just **11,062 of 63,943 answer inputs, or 17.3%**. At 1,024 the fraction is 69.7%, at 4,096 it is 94.2% and at 8,192 it is 99.2%. At 192, the busiest decode ID agrees with the complete histories in only eight layers. This comparison uses [prefixes of the recorded responses](results/queue1/cap_coverage.csv) and [their actual expert IDs](results/queue1/decode_by_cap.csv).

Although request counts were nearly equal, general use generated 62.1% of output tokens. The longest request alone supplied 14.7% of all reasoning inputs and 0.79% of answer inputs. [Excluding that request](results/queue1/longest_request.csv) lowers the median busiest reasoning rate from 25.4% to 20.5%. The answer rate changes from 18.1% to 18.2%. With [equal weight per request](results/queue1/equal_request.csv), the peak rates are 27.5% for reasoning and 22.0% for answers. Both weightings put higher concentration in reasoning.

## What the scheduler saw

M is the number of real input tokens in a vLLM step. There was one pure prompt step, 107 mixed prompt and decode steps and 11,566 pure decode steps. This trace used eager inference to recover real route tensors and excludes graph padding. The analysis maps those counts onto the existing FlyDSL schedules. It measures work distribution. Speed and GPU utilization require separate graph benchmarks and profiling.

| Pure decode at M = 64 | Steps | Median active experts | Peak tokens p50 / p95 | Answer inputs |
| --- | ---: | ---: | ---: | ---: |
| First 64 requests | 131 | 163 | 17 / 28 | 29.6% |
| During queue refill | 929 | 171 | 13 / 20 | 48.0% |
| After all requests entered | 53 | 170 | 13 / 21 | 44.3% |
| Combined | 1,113 | 170 | 14 / 21 | 45.6% |

These are [actual decode steps](results/queue1/queue_by_m.csv), with 40 observations per step. The first synchronized batch overstates peak load during refill. The math fraction fell from 32.8% to 16.8% and the fraction of answers rose. These two effects are intertwined. For smaller M, the queue often consists of a few long-lived requests. M = 1 alone accounts for 5,173 steps, so a single unweighted average over all steps would obscure the full-batch distribution. The [56 separate requests](results/small/by_m.csv) give an additional small-batch comparison.

### How many rows per expert

For M = 64 there are 512 assignments per layer. The typical layer activated 170 experts, compared with 222.4 expected for independent uniform top-eight choices. The complete [load histogram](results/queue1/decode_histogram.csv) includes inactive experts.

| Tokens selecting an expert in one layer call | Share of active experts | Share of assignments |
| --- | ---: | ---: |
| 1 | 32.19% | 10.71% |
| 2–4 | 48.31% | 44.27% |
| 5–8 | 15.92% | 31.65% |
| 9–16 | 3.38% | 12.07% |
| 17–64 | 0.19% | 1.29% |

Under [route ranks](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/README.md), the Qwen4 shape uses one routing window and eight workgroups per expert. For M = 64 the median is **171 of 2,048 workgroups with projection math**. Others still do route discovery. Only 0.25% of assignments land beyond an expert's first 16 rows. At least one expert needs an extra batch in 22.4% of layer calls, so exceptions still matter. The [workgroup counts](results/queue1/route_rank_work.csv) do not establish a speedup.

### Which schedules are relevant

| Existing size range | Steps | Input rows | Share of all input rows |
| --- | ---: | ---: | ---: |
| 1–128, route ranks | 11,591 | 135,906 | 82.69% |
| 129–512, tile dispatch | 76 | 16,255 | 9.89% |
| 513–1,023, sorted weights | 5 | 2,935 | 1.79% |
| 1,024–2,048, valid routes with 64 rows | 1 | 1,224 | 0.74% |
| Above 2,048, valid routes with 128 rows | 1 | 8,027 | 4.88% |

- In the **medium range**, 87.9% of the 64-row tiles had 16 or fewer live rows. Those tiles held 52.0% of the assignments. This supports keeping the short-tile path in the comparison.
- For **large prefill**, all three [experimental groupings](../../../experiments/bf16-expert-ownership/README.md) require eight or more 128-row tiles for an expert, equivalent to at least 897 tokens. All 40 layers of the opening prefill had eligible experts. They accounted for 436 expert-layer pairs, 5,536 of 25,544 row tiles (21.7%) and 680,430 assignments (26.5% of that step, 1.29% across the whole queue).
- `hc8g1d2`, `hc8g2d1` and `hc8g2d2` cover the same eligible experts. They differ in how they group the gate/up and down projections. This [coverage](results/queue1/selector.csv) cannot rank their cache behavior or latency. These three prefill variants remain experiments.

Dedicated long prompts remain a separate use case. In the [18 long prefill probes](results/int4/prefill_sizes.csv), the affected tile share rose from 4.68% around 2.35K tokens to 12.88% around 4.3K and 29.76% around 8K. Each size has two single prompts per task. The 8,027-token opening step instead pooled 64 prompt histories. Arrival patterns and prompt composition matter.

## Reuse the evidence

- [Layer-by-expert counts](results/queue1/activation_counts.csv) give all 256 columns for each of 40 layers by task and phase. [Per-expert statistics](results/queue1/experts.csv.gz) add rank, assignment share and normalized gate weight.
- [Per-step counts](results/queue1/counts.npz) are indexed by `full-queue-1`, zero-based step, layer and expert. [Layer calls](results/queue1/calls.csv.gz) include M, peak, active count and tile diagnostics.
- [45 queue replay fixtures](replays/queue1/manifest.csv) include real p50 and p95 examples from the initial and refilled M = 64 batches, batches with a majority of answer tokens, mixed steps and prefill. The labels refer to percentiles of peak load divided by M. Each file contains only contiguous top-eight IDs and normalized weights.
- [Native ROCm record](results/native.json) and [reproduction notes](REPRODUCE.md) document the rebuilt gfx1151 extensions and the 150 passing skinny-GEMM tests. The second 176-request queue and the paired BF16 replay are paused.
