# 06 · Choose an expert kernel for the batch

One launch policy has to handle sparse decode and dense prefill. This lesson combines the [decode](../03-decode/README.md), [prefill](../04-prefill/README.md) and [scheduling](../05-expert-scheduling/README.md) paths behind `dispatch="auto"`. All return BF16 rows in token order.

## Make a decision before allocating scratch

Follow `_dispatch(shape, dispatch)` in [solution.py](solution.py). It uses tensor dimensions already available on the host, so it never waits for the GPU to count assignments. The same decision drives `_workspace_spec` and the launcher.

![Three input shapes at the dispatch thresholds](../../../../assets/01-gpu-programming/15-bf16-moe/06-adaptive-dispatch/paths.svg)

1. Compute `routes = tokens * top_k`. Use at most half as many routes as experts and cap the sparse path at four routes. With 32 experts, the cap is four.
2. For sparse batches use adjacent-lane GEMV if both H and I are at most 1024. Wider shapes use direct WMMA with one route per row tile. Neither path constructs a worklist.
3. Above four routes in this example, build the worklist and use grouped WMMA with prefetch and expert-local traversal.

At T=2 and top-2, the default GEMV uses eight lanes per channel. A 128-thread block produces 16 channels. With I=64 the gate/up grid is (4, 4, 1). Increase H from 1024 to 1025 and the policy switches to direct WMMA. Add one token instead and the six routes trigger grouping.

The four-route cap keeps the 16-route batch on grouped WMMA because GEMV was slower there on the Radeon 860M. The [earlier gfx1151 sweeps](../results/README.md#wider-projections) used the original lane layout and a width cutoff of 512. With adjacent K lanes on gfx1152, GEMV also won at H=1024 and I=768. We use 1024 as the largest tested winning width. Wider shapes fall back to direct WMMA without a measured crossover. A shape alone cannot distinguish balanced and skewed routing. Compare explicit `dispatch="grouped"`, `"gemv"` and `"direct-wmma"` on the target GPU before choosing deployment defaults.

## Practice

In [practice.py](practice.py), complete TODO 1 for `sparse`. Include the boundary when comparing with the smaller of four and half the expert count. Leave explicit dispatch overrides intact. The scaffold supplies the other kernels, inputs and expert-only PyTorch reference.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/06-adaptive-dispatch/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/06-adaptive-dispatch/solution.py
```

The starter reports `Practice not finished`. The checker verifies the three decisions above and compares every output with the reference. A completed practice and the [solution](solution.py) print `Exercise passed` with the two-token output and the hand-traced column `[0.73046875, 5.28125, 4.28125]`.

Compare this path with the other lessons using the [Radeon 860M measurements and benchmark command](../results/README.md#seven-lesson-comparison). All implementations start with the [same five expert inputs](../README.md) at the [vLLM modular handoff](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L571-L585).

## Revision question

Can changing just the IDs during graph replay select a different kernel?

<details><summary>Answer</summary>

No. A replay uses the captured launches. The kernels read updated IDs and grouped execution rebuilds the worklist, while the dispatch decision stays fixed.

</details>

[Previous · Expert scheduling](../05-expert-scheduling/README.md) · [Lesson index](../README.md) · [Next · Integrated dispatch](../07-integrated-dispatch/README.md)
