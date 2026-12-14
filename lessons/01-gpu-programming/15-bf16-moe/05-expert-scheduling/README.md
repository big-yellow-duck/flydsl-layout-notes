# 05 · Schedule tiles within a busy expert

The [prefill lesson](../04-prefill/README.md) spreads one expert across several row tiles. When token assignments are uneven, a busy expert may have many tiles while another has one. Here we change the order of workgroups so nearby blocks can reuse a weight tile in cache. The default is `Config(group_m=4)`. This changes locality without changing how many routes each expert receives.

## Follow a skewed batch

The checker sends 70 rows to expert 0, four to expert 1 and zero to expert 2. With `block_m=16`, the first expert gets five tiles, the second gets one and the last gets none. Each worklist entry records its expert’s first tile and tile count.

![Five row tiles for expert zero and one for expert one](../../../../assets/01-gpu-programming/15-bf16-moe/05-expert-scheduling/groups.svg)

For H=64 and I=48, each projection needs two 32-column tiles. Each block uses 64 threads. The flattened grid has `capacity * 2` blocks. The first 12 do useful work. Use `flat // 2` to locate the expert’s run, then reorder only within it.

| Flat block IDs | Row tile IDs | Column tile |
| --- | --- | --- |
| 0–3 | 0, 1, 2, 3 | 0 |
| 4–7 | 0, 1, 2, 3 | 1 |
| 8–9 | 4, 4 | 0, 1 |
| 10–11 | 5, 5 | 0, 1 |

## Handle the final group

For block 9, `first=0`, `count=5`, `group_base=4`. Only one row tile remains. The local layout must have height one, so the second block of this group visits column tile 1 of row tile 4. Expert 1 starts a new run at block 10. The launch order encourages cache reuse but the GPU decides when each block executes.

## Practice

In [practice.py](practice.py), complete TODO 1 for `height`. Take the smaller of the configured group height and the tiles remaining in this expert’s run. Use `fx.min` for device values. The scaffold supplies the other kernels, inputs and expert-only PyTorch reference.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/05-expert-scheduling/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/05-expert-scheduling/solution.py
```

The starter reports `Practice not finished`. The checker runs the skewed case with group heights 1, 2 and 4. A completed practice and the [solution](solution.py) print `Exercise passed` with the two-token output and the hand-traced column `[0.73046875, 5.28125, 4.28125]`.

Compare this path with the other lessons using the [Radeon 860M measurements and benchmark command](../results/README.md#seven-lesson-comparison). All implementations start with the [same five expert inputs](../README.md) at the [vLLM modular handoff](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L571-L585).

## Revision question

Why is the last group height one when tile 4 holds six routes?

<details><summary>Answer</summary>

Height counts row tiles. The six routes fit inside one 16-row tile. A second tile would cross into expert 1.

</details>

[Previous · Prefill](../04-prefill/README.md) · [Lesson index](../README.md) · [Next · Adaptive dispatch](../06-adaptive-dispatch/README.md)
