# 03 · Split a decode dot product across lanes

One new token with top-2 gives two routes. If each expert gets one row, a 16-row WMMA tile has 15 unused rows. This lesson defaults to `dispatch="gemv"`. Each block handles a single route and reads the expert ID directly. This saves the worklist but gives up reuse across rows.

## Follow lane 5

Open `_gemv_projection_impl`. In this lesson adjacent lanes cooperate on one channel. Set `k_lanes=4` for the diagram. Each 128-thread block has four waves of 32 lanes. Each wave produces eight channels, so the grid is `(ceildiv(N, 32), T * top_k, 1)`.

![Two groups of four adjacent lanes load eight K positions per channel](../../../../assets/01-gpu-programming/15-bf16-moe/03-decode/lanes.svg)

```python
thread_layout = fx.make_ordered_layout((WAVES, COLUMNS, K_LANES), (2, 1, 0))
thread_coordinate = fx.idx2crd(fx.thread_idx.x, thread_layout)
```

Thread 5 in block (0, 1) has coordinates (wave 0, column 1, K lane 1). Route 1 belongs to token 0, slot 1. At K=8 this lane multiplies positions 1 and 5 of the input row by the matching positions of weight row 1. For gate/up it also uses row `N + 1` of that expert.

## Reduce without crossing channels

Every lane starts with its partial dot. XOR distance 1 joins lanes 4 and 5, and 6 and 7. Distance 2 joins the pairs. Lane 4 now has all eight products and writes channel 1. Every lane executes the shuffles, even when the last channel tile has inactive columns. The gate/up pass stores SwiGLU. Down applies the routing coefficient before the token sum.

The default uses eight lanes per channel for up to four routes and two lanes otherwise. Increasing the lane count shortens each lane’s dot and reduces the channels per block.

## Practice

In [practice.py](practice.py), complete TODO 1 for `distance`. Use the power of two for the current shuffle step. The scaffold supplies the other kernels, inputs and expert-only PyTorch reference.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/03-decode/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/03-decode/solution.py
```

The starter reports `Practice not finished`. The extra test runs two, four and eight K lanes at H=129 and I=67 to catch tail errors. A completed practice and the [solution](solution.py) print `Exercise passed` with the two-token output and the hand-traced column `[0.73046875, 5.28125, 4.28125]`.

Compare this path with the other lessons using the [Radeon 860M measurements and benchmark command](../results/README.md#seven-lesson-comparison). All implementations start with the [same five expert inputs](../README.md) at the [vLLM modular handoff](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L571-L585).

## Revision question

Why would a first XOR distance of 8 be wrong here?

<details><summary>Answer</summary>

Lane 5 would read lane 13, which owns another output channel. The first two distances must stay within lanes 4–7.

</details>

[Previous · Fused epilogues](../02-fused/README.md) · [Lesson index](../README.md) · [Next · Prefill](../04-prefill/README.md)
