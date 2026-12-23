# 15 · BF16 mixture of experts

Start in [00 · Naive MoE](00-naive/README.md). Run the [full PyTorch layer](00-naive/reference.py) on CPU to follow one token from router scores through the weighted sum. Then switch to the five expert inputs below. Each GPU lesson contains a standalone expert-only PyTorch reference and a FlyDSL implementation for gfx11.

For one file with automatic kernel selection, use [07 · Integrated dispatch](07-integrated-dispatch/README.md). Its [`moe_bf16` launcher](07-integrated-dispatch/solution.py) selects one of four schedules before capture. The GPU assigns rows from the current expert IDs on every replay.

## Choose a progression

[Expert ownership and fusion](expert-ownership/README.md) covers short batches in [eight measured steps](expert-ownership/README.md#measurements). [Workgroup scheduling](expert-ownership/08-counted-decode/README.md) uses three launches at the Qwen4 shape. Its first launch assigns batches from the live expert counts.

[Medium prompts](prefil/medium/README.md) use a live worklist. A workgroup can finish a short tile in LDS while separate grouped projections handle the larger tiles in the same graph.

[Prefill](prefil/README.md) takes the grouped WMMA path to longer prompts. Follow one sorted row through the wave layout, BF16 contribution storage, repeated K stages, the scatter of routing coefficients and the final check for valid slots. See the [graph comparison against vLLM Triton](expert-ownership/results/README.md) for Qwen4-35B-A3B dimensions, replay timings and profiler data.

The original progression below explores alternative schedules, including decode and adaptive dispatch.

| Stage | What to trace |
| --- | --- |
| [00 · Naive MoE](00-naive/README.md) | Decode a route ID into its token and top-k slot, run its expert, and reduce the token's contributions. |
| [01 · Grouped WMMA](01-grouped-wmma/README.md) | Build an expert worklist on the GPU and select the A rows and expert B tile for a workgroup. |
| [02 · Fused MoE](02-fused/README.md) | Apply SwiGLU and route weights to the FP32 accumulators. Compare slot reduction, atomic accumulation, and direct GEMV for sparse decode. |
| [03 · Decode](03-decode/README.md) | Split a single dot across adjacent lanes and combine partial sums with XOR shuffles. |
| [04 · Prefill](04-prefill/README.md) | Fetch the next K stage into registers while computing from LDS. |
| [05 · Expert scheduling](05-expert-scheduling/README.md) | Reorder row tiles within an expert and handle the short final group. |
| [06 · Adaptive dispatch](06-adaptive-dispatch/README.md) | Choose GEMV, direct WMMA or grouped WMMA from the shape before graph capture. |

[07 · Integrated dispatch](07-integrated-dispatch/README.md) brings the measured ownership and prefill branches together. Compare it with the [selected implementation for each shape](../../../experiments/moe-integrated-dispatch/README.md). The seven-stage timing table below covers 00–06.

## Where the router hands off

The [vLLM v0.32.0 modular runner](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L571-L585) selects experts and computes their coefficients before calling the expert implementation. In the [worked example](00-naive/README.md#why-optimize-the-experts), expert projections account for 48 times the arithmetic of the router projection. Our benchmark holds the routing decisions fixed and times the expert computation through the final token sum.

Every FlyDSL launcher takes the same five positional tensors as vLLM's Triton `fused_experts(hidden_states, w1, w2, topk_weights, topk_ids)` and returns the reduced routed-expert output. The contract covers unquantized BF16 SwiGLU on one ROCm device, with contiguous tensors, local expert IDs, and router weights applied after down projection. [vLLM v0.32.0 Triton entry point](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/fused_moe.py#L1501-L1512) · [vLLM BF16 weight allocation](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py)

| Argument | Shape | Dtype |
| --- | --- | --- |
| `hidden_states` | `[T, H]` | BF16 |
| `w1` (`w13_weight`) | `[E, 2I, H]`, with gate followed by up | BF16 |
| `w2` (`w2_weight`) | `[E, H, I]` | BF16 |
| `topk_weights` | `[T, top_k]` | FP32 |
| `topk_ids` | `[T, top_k]` | int32 |
| Return value | `[T, H]` | BF16 |

`T` is the token count, `E` the expert count, `H` the hidden width, and `I` the expert intermediate width. Each weight row stores the K dimension contiguously. The projections accumulate in FP32. Round the gate and up results to BF16 before SwiGLU. Round SiLU to BF16 before multiplying by up and round the resulting activation to BF16 before down projection. Round each weighted down result to BF16 before the FP32 token sum, which returns BF16. Different accumulation orders can produce small numerical differences. [vLLM pointwise activation](https://github.com/vllm-project/vllm/blob/v0.32.0/csrc/activation_kernels.cu)

The caller supplies routing and adds any shared-expert contribution separately. Quantized weights and distributed expert maps have separate backend contracts. The lesson treats IDs outside `[0,E)` as zero contributions and returns an empty output for zero tokens. All launches use the current GPU stream. Pass `out=` to reuse an output buffer, and use dedicated `workspace=` buffers per concurrent stream or graph.

In the original progression, the grouped and fused stages accept `config=Config(block_m, block_n, stage_k, prefetch, group_m)`. Pass a separate `down_config` to tune the down projection. Both configs share `block_m` because the two projections consume the same worklist. In [07](07-integrated-dispatch/README.md) a single `config=` selects the full schedule and its internal tile sizes.

## Compare the original seven lessons

See [measured results and trade-offs on gfx1152](results/README.md#seven-lesson-comparison). Lesson 02 keeps its original dispatch options for comparison. Lessons 03–06 change the defaults in turn and introduce no new tuning parameters.

Run the default decode and prefill cases from the repository root.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/benchmark.py
```

The benchmark writes one JSON report to stdout and sends case summaries to
stderr. Redirect stdout to save the report.

Each practice and solution is a standalone Python file. When vLLM is installed, `--vllm` passes the same input tensors directly to its Triton path, including the original gate/up and down weight buffers. The benchmark checks the tensor vLLM returns directly.

Compare lesson 06’s adaptive dispatch against vLLM with two synthetic cases at Qwen3.5-35B-A3B's routed dimensions. Each case uses 1.5 GiB for the BF16 expert weights of one layer. [Qwen3.5 text configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)

```bash
python lessons/01-gpu-programming/15-bf16-moe/benchmark.py --vllm \
  --only adaptive vllm-triton \
  --case 1,2048,256,512,8,balanced --case 16,2048,256,512,8,balanced
```

Add `--tune` for tile, traversal, prefetch, and GEMV K-lane candidates. Add `--trace /tmp/moe-traces` for per-kernel GPU traces. See [vLLM 0.35.0 versus adaptive FlyDSL](results/README.md#vllm-0350-versus-adaptive-flydsl) for the paired results, compatibility setting and reproduction commands.

[Previous · Quantized matmul](../14-quantized-matmul/README.md) · [GPU programming](../README.md) · [Next · Attention decode](../16-attention/README.md)
