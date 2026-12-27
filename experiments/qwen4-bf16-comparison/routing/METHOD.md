# Measuring routed expert activations on the Radeon 8060S

[Results and scheduling implications](README.md) · [Reproduction commands](REPRODUCE.md)

## Scope

The unit of computation here is one call to one routed MoE layer during one vLLM scheduler step. Every text token selects eight of that layer's 256 experts. The 40 layers have separate expert namespaces. For example, expert 120 in layer 9 and expert 120 in layer 10 have different weights. The always-on shared expert runs independently. The text trace excludes image inputs, speculative MTP passes, warmup, graph padding and dummy inputs.

### Models and native software

- The source is [Qwen/Qwen4-35B-A3B at c93e56b8](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json). Hidden width is 2,048, routed intermediate width is 512 and the shared expert width is 512.
- For the main trace only the routed expert projections use [Intel's W4A16 AutoRound release at 98de0d6f](https://huggingface.co/intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound/blob/98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d/README.md). It names the same base revision. The router, dense paths, attention, shared experts, language head and n-gram embedding table come from the original BF16 checkpoint.
- vLLM checkout `vllm-rdna3-nvfp4` at `591087e9addd6ab73c4d4f2caf384af4c21b3f33` runs offline with one in-process GPU worker. It uses the checkout's Qwen4 MoE to Qwen4Exp mapping and AMD implementation. The device is AMD Radeon 8060S, `gfx1151`, with shared system memory. [Native build record](results/native.json) identifies the libraries and PyTorch/HIP versions. ROCm 10.1 and PyTorch 2.13 are pinned by the checkout's Pixi profile.
- The stale wheel had `wvSplitK` in a different shared object. The current checkout registers the ROCm ops in `_C_stable_libtorch`. This run rebuilt the five local native targets, tested the new modules before and after installation, and enabled native skinny GEMMs. vLLM retains its usual shape guards. The 150 `test_rocm_wvsplitk_kernel` cases passed. Existing binaries are backed up under `native-backup.*/`. No tracked vLLM source or FlyDSL lesson was changed by this study.

### Weight staging

The full source checkpoint occupies 113.65 GB. On this 61 GiB UMA system, `engine.py` and `weights.py` stage the weights needed by the current layer. The packed W4 tensors and FP16 scales use 15.47 GiB. A small unpack operation expands signed nibbles with symmetric group size 128 to BF16. At small M it expands the selected experts. At large M it expands the whole layer. The 40 layers share a pair of reusable BF16 projection buffers for the vLLM `TritonExperts` computation. A paired full-precision comparison remains pending. INT4 can change hidden states and therefore later expert choices. vLLM computes the PLE hashes and the loader reads their 128-element BF16 rows from the original memory-mapped 128-shard table. The hooks live inside the trace process.

This is an eager inference study of routing. Weight staging, CPU lookups, checks and synchronization make these runs unsuitable for inference latency and kernel throughput comparisons. The startup helper limits time spent autotuning linear-attention operators on UMA. The separate kernel benchmarks use graph timings.

### Integrity

- [All 38 downloaded weight files](results/weight-files.json) match the published SHA-256 digests. The five Intel files contain all 30,720 quantized expert matrices. All 889 common non-routed text tensors available for comparison were identical. The remaining five use the original source directly.
- [Checkpoint audit](results/checkpoints.json) compares 72 sample expert projections against their BF16 counterparts to check scale and gate/up order. The INT4 unpacker independently matches `compressed-tensors` on 28,311,552 values across layers 0, 17 and 39. The PLE mmap check compares 384 rows across all 128 shards against `safetensors`. A load check verifies the only missing ordinary parameters are the 80 staged expert buffers.
- `capture.py` snapshots the real step inputs in `GPUModelRunner.prepare_inputs` and takes expert IDs and weights at `RoutedExperts.forward_modular`. Every observed input row must have 40 layers, eight distinct IDs in range, and finite non-negative weights summing to one. For up to 64 evenly spaced tokens per step in every layer it also checks the selected IDs against the router logits before selection. The smallest selected logit must be at least the largest unselected logit within the numerical tolerance. Exact ties at the eighth score are valid. Softmax on the eight selected logits must reproduce vLLM's weights.
- Each request is matched to its entire input sequence and contiguous positions, including scheduler reordering. The last token sampled for a request is never fed back. Thus `T = prompt length + generated length − 1`. Prefill includes the prompt position that produced the first sampled token. Decode means generated tokens subsequently used as inputs. The prefill and decode rows of mixed steps belong to their respective phases in task summaries. The scheduler tables keep each mixed step intact.

## Workloads

The complete plan contains 136 distinct prompts from each of three sources. This assessment covers the first deep queue, with 59 coding, 58 GSM8K and 59 general requests. Three earlier submissions with 56 different prompts are reported independently. Selection seed is 73538. All are single-turn chats using the source compatibility tokenizer and chat template, with stop IDs 248046 and 248044. Prefix caching, speculative decoding and async scheduling are off. vLLM uses chunked prefill, an 8,192-token step budget and up to 64 active requests. This is a controlled public-prompt mix. Traffic, prefixes, request arrivals and output lengths in an actual service may differ.

| Domain | Source and preparation |
| --- | --- |
| Coding | [OpenAI HumanEval](https://huggingface.co/datasets/openai/openai_humaneval/tree/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544) Python function prompt inside a completion request. No tests or canonical solution. |
| Math | [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) main test questions, zero-shot. No test answers. |
| General | [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a) instructions and supplied context, 17 per category across eight categories. Prompts longer than 1,536 tokens were skipped. No reference responses. |

### Complete answers

The primary generation series uses [Qwen's thinking settings](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) with high effort, temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. Each request has its own recorded seed. The output limit is 65,536 tokens and the context limit is 69,632 tokens. No minimum length is forced. The completed submissions contain 8, 16 and 32 requests followed by the first FCFS queue of 176 requests. The queue admits up to 64 simultaneous requests with an 11 GiB KV allocation and replenishes them from waiting requests. The second planned queue is outside this assessment.

The prompt ends with `<think>`. For each response the first token 248069 (`</think>`) separates the reasoning inputs from the answer inputs. The delimiter is its own category since it predicts the first answer token. EOS is sampled but never routed back into the network. Generations that never close the marker are recorded separately. Recomputed positions count in the actual scheduler loads. Each position contributes only once to per-domain frequencies. The denominator for the per-token rate is the number of unique input positions in that domain and phase.

The length comparison takes prefixes of the completed high-effort histories. At limit B the first B output tokens could have been sampled and at most B − 1 of those could have been routed as inputs. The prefix calculation leaves the original tokens and expert IDs unchanged. A separate run with a different limit could sample different text as the scheduler reassigns requests.

The primary summaries pool tokens. The equal-request check first normalizes each chat's assignment histogram in a phase, then averages over chats with both reasoning and answer inputs. Its percentile intervals resample those chats with replacement 512 times, retaining each chat's 40 layers together. They describe variation within this sample, with no assumption that these prompts represent all production uses.

The 176-request queue permits a same-size comparison across different points in service. `queue_by_m.csv` uses pure decode steps. `initial` includes the first 64 requests before any replacement arrives. `rolling` starts with request 65 and lasts until the last waiting request is admitted. `all_admitted` begins with the step in which the last request starts. The smaller submissions use `single` and are archived under `results/small`. To determine admission times, the analysis uses the first observed input row of each distinct request. Answer fraction and domain mix can both change during refill, so the comparison describes the queue and does not isolate a single cause.

For the matched phases analysis, 256 sets of distinct requests are drawn at each feasible M of 8, 16, 32 and 64. Within a set each request supplies one recorded token at a random fractional position in its reasoning. The same requests and fractions supply answer tokens for the other side. All layers are retained. This controls batch size and request mix. These reconstructed batches did not run in vLLM. In the first queue each domain has fewer than 64 requests, so the M = 64 comparison uses the combined mix. Scheduler loads, counts and replay fixtures always use original step boundaries.

### Short control

Before the full-answer run the 408 planned prompts were measured with thinking off, greedy sampling, a 192-token limit, 9,216-token context and 8 GiB of KV cache. The 37 submissions comprise 24 single requests, three same-domain batches of eight, three mixed batches apiece of 8, 16 and 32 requests, and a single 192-request FCFS queue. These captures cover specific short shapes. Comparisons with full answers also change sampling and batching. Dataset revisions, source file digests, exact row IDs and tokenized inputs are preserved under `inputs/`.

### Separate checks

- **Long prefill** uses six single requests per domain, two at each of roughly 2.35K, 4.3K and 8K tokens. The tasks use Python 3.14 standard-library review excerpts, GSM8K train examples followed by a held-out test question, or multiple independent Dolly articles. One output token gives exactly one measured prompt forward per case. These intentionally long examples stay separate from the 408 planned prompts.
- **Thinking** repeats 24 of the same mixed requests with high reasoning effort. The comparison also truncates both sides to the shorter generated input count for each request.

## Reading the measurements

| Quantity | Definition |
| --- | --- |
| M | Number of real input tokens in one step, including all scheduled requests |
| Active | Experts with at least one of the `8M` assignments in that layer |
| Peak | Largest token count assigned to one expert. Peak divided by M is the share of tokens selecting that expert |
| Top eight | Sum of the busiest eight expert counts divided by `8M`. The top eight expert identities may vary by layer and workload |
| Effective experts | Inverse sum of squared expert route shares. Uniform routing to N experts yields N |
| Total variation | Half the absolute differences in route share summed across 256 experts in one layer. Zero means identical distributions |
| Adjacent shared | Average intersection size of consecutive tokens' expert sets for the same request, layer and phase. Range is 0–8 |
| Eligible expert | Under the prior eight-tile condition with 128-row tiles, the expert has at least 897 assignments. With 64 rows the analogous count is 449 |
| Affected tile share | Sum of eligible experts' row tiles divided by total row tiles. Each count is rounded up separately by expert. This is a share of tiles, with no timing model |
| All-hot | All M tokens choose the same eight experts, irrespective of slot order. At M = 1 this is automatic |

See the [existing size selector](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/README.md) and the [three experimental groupings](../../../experiments/bf16-expert-ownership/README.md). The large-prefill grouping result uses only M above 2,048. The 64-row diagnostic has no effect on the current large-prefill selector.

For M up to 128, [route ranks](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/solution.py) uses one routing window at this shape and eight stripes per expert. Each stripe takes at most one nonempty batch. The width in rows is 1 at M = 1, 8 through M = 16 and 16 above that. Thus the sum of rounded-up expert batch counts equals the number of workgroups assigned projection math in a grid of 256 × 8. All groups still participate in route discovery. This fraction describes the lesson's static work assignment. GPU occupancy, utilization and time require separate profiling.

## Files

- `runs/full` contains a JSON manifest and a lossless NPZ for each high-effort submission. `runs/int4` holds the short and long controls. `ids` is uint8 and `weights` is float32, both shaped `[input_tokens, 40, 8]`. `offsets` delineates scheduler steps. `req`, `tok`, `pos` and `decode` identify the input rows. The full run also records `repeat` and phase codes 0 prompt, 1 reasoning, 2 delimiter, 3 answer and 4 no delimiter. Raw tokens can reconstruct prompts and continuations. Keep the source datasets' license terms in mind when sharing them.
- In `results/queue1`, `results/small` and `results/int4`, `counts.npz` stores one array per tag with shape `[steps, 40, 256]`. `calls.csv.gz` contains one row per layer per step. The `by_m`, `by_size`, `by_branch` and `phases` summaries use these observed calls. `step_histogram.csv` is the exact frequency of each load including zero. `load_bands.csv` separates share of experts, assignments and row tiles. `route_rank_work.csv` gives short-batch workgroup counts.
- `experts.csv.gz` provides per-expert counts, rate per token, route share, weight share and rank within each layer by domain and phase. `domains.csv` pools all tokens of a group before taking per-layer summaries. The `all` rows are token weighted. They overlap the individual domain rows. `results/queue1/activation_counts.csv` has one column per expert, with the same counts for prompt, reasoning and answer inputs.
- `results/queue1/requests.csv` and `audit.csv` give the completion and verification records. `cap_coverage.csv` and `decode_by_cap.csv` use prefixes of the same response. `matched_phases.csv` and `equal_request.csv` provide the fixed-size and equal-request checks. `reasoning_vs_answer.csv` and `domain_overlap.csv` track layer-specific changes in the busiest expert identities.
- For the main experiment `steps.csv.gz` maps each tag and step number to M, the number of requests, task and phase composition, queue stage and size branch. `selector.csv` applies the eight-tile trigger only above M = 2,048. The other raw `hot128` columns show what the threshold alone would identify at any M.
- `decode_histogram.csv` separates each exact M up to 128. In `route_rank_work.csv` the fraction `active_experts_with_extra_batches` counts nonempty experts that take more than one batch and `routes_beyond_first_batch` counts only assignments in those later batches. Each uses its own denominator, active experts and total assignments respectively.
- `results/int4/matched_windows.csv` resamples recorded routes into controlled sizes. Decode bundles use one token per distinct request at a shared output position. Prefill bundles use non-overlapping contiguous token windows at each size. Only this supplemental analysis uses these windows. The `steps` field counts reconstructed windows there.
- `replays/` contains route-only benchmark fixtures. The manifest identifies the original run, step and layer. A p50 or p95 fixture is an actual layer nearest that percentile of peak tokens divided by M. The labels refer to activation concentration. Fixtures marked majority require over half the actual inputs to be in the named phase. Load `weights, ids = fixtures.load(path)` to get contiguous FP32 weights and INT32 expert IDs for a future graph benchmark.
