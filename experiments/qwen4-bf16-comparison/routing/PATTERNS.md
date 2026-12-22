# How workload and context affect expert routing

**The mix of tasks changes which experts are busy.** On Qwen4-35B-A3B the strongest patterns recur across different questions, even for identical vocabulary IDs in different contexts. The eight choices still vary from token to token. All results below use the [saved vLLM traces](README.md) with BF16 routing and INT4 expert weights expanded to BF16.

## Which experts repeat?

The first queue included 176 requests and 63,943 answer inputs after thinking. Each token selected eight distinct routed experts out of 256 per layer. Under uniform selection, each expert would receive 3.125% of tokens. The table gives the fraction of answer tokens selecting each [example expert](results/patterns/example_experts.csv) at least once in its own layer. Layers and expert IDs start at zero.

| Layer | Expert | HumanEval coding | GSM8K math | Dolly general use |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 112 | 8.45% | 98.22% | 1.83% |
| 16 | 76 | 82.55% | 0.16% | 0.03% |
| 3 | 158 | 13.34% | 33.19% | 56.78% |

Layer 24 expert 112 received over 90% of answer inputs in 57 of 58 math requests. Layer 16 expert 76 received over half in all 59 coding requests. The [phase counts](results/queue1/activation_counts.csv) show the math example rising from 79.1% in the prompt to 90.6% during reasoning and 98.2% in the answer. Other experts shift more sharply. Layer 3 expert 158 received 7.6% of general-use reasoning inputs and 56.8% of general-use answer inputs.

## How skewed is a single request?

In [each of the 176 answers](results/patterns/request_skew.csv), at least 31 of 40 layers had an expert selected by more than a quarter of that answer's tokens. The busiest ID can differ across layers and requests.

| Workload | Typical busiest expert within a single answer | Busiest expert after pooling answers |
| --- | ---: | ---: |
| Coding | 42.7% | 34.6% |
| GSM8K | 62.7% | 50.2% |
| General use | 64.5% | 23.7% |

For each answer we found the busiest expert in each layer, took the median of its selection rates across the 40 layers, then took the median over answers. The [pooled calculation](README.md#distribution-within-the-answer) combines the workload's tokens before finding each layer's busiest expert, weighting longer answers more heavily. General-use requests often favor different experts, so substantial skew within requests can coexist with a broader distribution across the batch. High selection rates show a learned routing preference. Measuring an expert's effect on accuracy would require a separate quality experiment.

## How consistent were the routes on other questions?

For each workload and layer, we counted selections across the first queue's answers and kept the eight busiest experts. Ties favor lower IDs. We compared those lists with [independent lists](results/patterns/rank_transfer.csv) built from 56 other requests in the earlier batches of 8, 16 and 32. All 232 prompts had distinct input token sequences.

| Workload | Mean shared IDs out of eight across 40 layers | Layers with the same busiest expert | Share of new assignments covered by the first queue's eight |
| --- | ---: | ---: | ---: |
| Coding | 6.73 | 28/40 | 21.5% |
| GSM8K | 7.08 | 36/40 | 29.8% |
| General use | 4.43 | 15/40 | 17.7% |

Comparisons across different workloads shared only 0.57 IDs on average. The busiest expert differed in all 40 layers for every cross-workload comparison. General use had the least consistent rankings within a workload.

We also [matched each separate answer](results/patterns/answer_matches.csv) to the workload whose lists covered the most assignments. This used only the layer and expert IDs. One answer token was enough for 38 of 56 matches, eight for 54 and the full answer for 55. The sole full-answer miss was a general information-extraction request that matched coding. This is a retrospective check on three datasets. Their formats, languages and prompts can all contribute to the signal. It does not establish a universal function for any expert.

## Do token identity and order explain the pattern?

- **Same vocabulary ID across requests.** For [40 common IDs](results/patterns/same_token.csv), two occurrences shared about 2.3 of eight experts within a workload and 1.34 across workloads. Each ID appeared in at least five requests per workload in the queue and three in the separate batches. For each ID and layer we computed the expected intersection of independent draws from the two groups, weighting eligible requests equally and occurrences equally within each request. We then averaged equally over IDs, layers and workload pairs. Trimming eight tokens from each end left 37 IDs with means of 2.19 and 1.24.
- **Neighboring positions.** The [63,767 adjacent answer pairs](results/patterns/adjacency.csv) shared 3.19 experts per layer. Randomly reordering each answer while preserving all its routes would give 1.52 in expectation. For an answer of length n and layer counts c, that expectation is the sum of c × (c − 1) across experts divided by n × (n − 1). We weighted each answer by its number of adjacent pairs. The separate requests gave 3.18 and 1.48.

## Implication for scheduling

At the same batch size the task mix changes the load. In [reconstructed batches of 32 answer tokens](results/queue1/matched_phases.csv), the median busiest expert received 17 tokens for math, 13 for coding and 9 for general use. The mixed median was 9. In the [1,113 actual decode steps at M = 64](results/queue1/by_m.csv), including reasoning, an average of 170.4 experts were active per layer. Independent uniform draws of eight distinct IDs per token would activate 222.4 on average.

For example, [queue steps](results/queue1/steps.csv.gz) 100 and 614 both contained 64 decode tokens and thus 512 assignments per layer. In the [recorded counts](results/queue1/counts.npz), layer 24 expert 112 received 21 tokens at step 100 and 11 at step 614. With 16 rows per workgroup the first call needs two batches of 16 and 5 rows, and the second needs one batch of 11. Across all experts that layer needs 170 and 159 nonempty batches respectively.

The model chooses the experts. The kernel decides how to execute the chosen routes. At this size the current FlyDSL route-rank kernel launches eight candidate workgroups per expert. Each group scans the IDs and only groups with matching batches compute projections. A more compact schedule could assign those batches to a fixed pool of workgroups using counts built on the GPU during graph replay. Whether that saves time depends on the cost of preparing and reading the schedule. The trace measures routing only.

[Reproduce the CPU analysis](REPRODUCE.md#regenerate-cpu-summaries)
