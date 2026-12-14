# 04 · Prefetch weights for grouped prefill

During prefill many rows can use one weight tile. We return to the [grouped worklist](../01-grouped-wmma/README.md) and enable `Config(prefetch=True)`. The gate/up and down kernels stage the next inputs in registers while the current tile is available in local data share (LDS). This gives the GPU an opportunity to overlap memory requests and arithmetic. More live registers can also reduce occupancy.

## Follow a partial stage

The extra check uses T=64, H=97, E=4, I=65 and top-2. Repeating IDs 0, 1, 2, 3 gives each expert 32 rows. Expert 0 receives tokens 0, 2, …, 62. Its two 16-row tiles can reuse the same weights. Each workgroup uses 64 threads for 32 output columns. Gate/up needs three column tiles per row tile and down needs four. The grid reserves extra worklist capacity and skips unused tiles.

![Four stages cover 97 K positions and the final one is padded](../../../../assets/01-gpu-programming/15-bf16-moe/04-prefill/stages.svg)

In `_grouped_projection_impl`, `load_stage` gathers the A rows and loads the matching B tile. Each stage spans `BK = 32` K positions. In stage 3 the first A coordinate maps to K=96. Only this element is in bounds. Masked positions contribute zero. Down uses K=65 and needs three stages.

## Follow the data through LDS

1. Load stage 0 into registers and publish it to LDS with `fx.copy` and a barrier.
2. Load stage 1 into registers. Run two 16-wide WMMA steps on stage 0 in LDS.
3. After the readers finish, publish stage 1. Repeat for the remaining stages.
4. Compute the last published stage once after the loop. Apply the fused epilogue.

With `prefetch=False`, each stage loads, publishes and computes before the next stage starts.

## Practice

In [practice.py](practice.py), complete TODO 1 for `k_base`. Convert the zero-based stage number into its first K coordinate inside `load_stage`. The scaffold supplies the other kernels, inputs and expert-only PyTorch reference.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/04-prefill/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/04-prefill/solution.py
```

The starter reports `Practice not finished`. The checker compares both prefetch settings with the reference on the same balanced batch. A completed practice and the [solution](solution.py) print `Exercise passed` with the two-token output and the hand-traced column `[0.73046875, 5.28125, 4.28125]`.

Compare this path with the other lessons using the [Radeon 860M measurements and benchmark command](../results/README.md#seven-lesson-comparison). All implementations start with the [same five expert inputs](../README.md) at the [vLLM modular handoff](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L571-L585).

## Revision question

Why does the pipeline need a final compute after the loop?

<details><summary>Answer</summary>

The last iteration publishes the final tile after consuming its predecessor. K=96 would otherwise be missing from every gate and up dot.

</details>

[Previous · Decode](../03-decode/README.md) · [Lesson index](../README.md) · [Next · Expert scheduling](../05-expert-scheduling/README.md)
