# 15 · BF16 mixture of experts

Run a routed SwiGLU feed-forward layer on one gfx11 GPU. Start with scalar dot products, use BF16 WMMA to process routes that share an expert, then move activation and routing weights into the projection epilogues. The lesson takes expert IDs and weights from an upstream router.

| Stage | What to trace |
| --- | --- |
| [00 · Naive MoE](00-naive/README.md) | Decode a route ID into its token and top-k slot, run its expert, and reduce the token's contributions. |
| [01 · Grouped WMMA](01-grouped-wmma/README.md) | Build an expert worklist on the GPU and select the A rows and expert B tile for a workgroup. |
| [02 · Fused MoE](02-fused/README.md) | Apply SwiGLU and route weights to the FP32 accumulators. Compare slot reduction, atomic accumulation, and direct GEMV for sparse decode. |

Every stage's Torch reference starts with hidden states and learned router weights. It projects router logits, selects and renormalizes the top‑k experts, then runs and combines them. The GPU checks compute routes from the same inputs before handing them to each FlyDSL implementation, as vLLM's modular path does. [Naive router walkthrough](00-naive/README.md#trace-a-token-through-the-router-and-experts) · [vLLM v0.32.0 MoE runner](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L571-L585)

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

The grouped and fused stages accept `config=Config(block_m, block_n, stage_k, prefetch, group_m)`. Pass a separate `down_config` to tune the down projection. Both configs share `block_m` because the two projections consume the same worklist.

Run the default decode and prefill cases from the repository root.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/benchmark.py
```

The benchmark writes one JSON report to stdout and sends case summaries to
stderr. Redirect stdout to save the report.

Each practice and solution is a standalone Python file. When vLLM is installed, `--vllm` passes the same input tensors directly to its Triton path, including the original gate/up and down weight buffers. The benchmark checks the tensor vLLM returns directly.

Compare the fused lesson against vLLM with two synthetic cases at Qwen3.5-35B-A3B's routed dimensions. Each case uses 1.5 GiB for the BF16 expert weights of one layer. [Qwen3.5 text configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)

```bash
python lessons/01-gpu-programming/15-bf16-moe/benchmark.py --vllm \
  --only fused-auto vllm-triton \
  --case 1,2048,256,512,8,balanced --case 16,2048,256,512,8,balanced
```

Add `--tune` for tile, traversal, prefetch, and GEMV K-lane candidates. Add `--trace /tmp/moe-traces` for per-kernel GPU traces. See the [gfx1151 results](results/README.md) for timing scope and comparisons.

[Previous · Quantized matmul](../14-quantized-matmul/README.md) · [GPU programming](../README.md) · [Next · Attention decode](../16-attention/README.md)
