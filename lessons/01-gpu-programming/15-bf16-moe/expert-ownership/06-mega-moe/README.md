# 06 · Complete a token tile in one launch

A separate combine launch provides a global ordering point. To remove it, give one worker every slot of the token rows it will reduce. That worker can now finish its output without waiting for another block. This single-GPU teaching kernel keeps the WMMA and LDS computation from lesson 02.

## Change ownership

With 337 tokens, there are 22 tiles of up to 16 tokens. On a device reporting 20 compute units, worker 0 handles tiles 0 and 20. Worker 1 handles tiles 1 and 21. Its last tile contains only token 336.

![Work assignment for the example](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/06-mega-moe/ownership.svg)

```python
for token_tile in range(fx.block_idx.x, fx.ceildiv(T, MMA), WORKERS):
    first_token = token_tile * MMA
    token_end = fx.min(T, first_token + MMA)
```

For each expert the wave scans only routes inside its token interval, using 128-route windows. It packs matches in LDS, computes both projections and writes preweighted results by token and slot. The workgroup then synchronizes. Each lane reduces every 32nd hidden channel across all valid slots. Global scratch remains `(T, TOP_K, H)` in FP32. Only the worker that wrote a token’s slots reads them.

## Compare with Mega MoE

[DeepGEMM’s scheduler](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh) tracks dependencies across projection tiles. Its [BF16 kernel](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh) overlaps communication and computation on NVIDIA hardware. Here ownership removes cross-worker dependencies. There is no multi-GPU dispatch, ring buffer or communication overlap.

The main cost is limited parallelism. With 16 tokens this design launches one wave for the entire layer. See the [measurements](../README.md#measurements) before treating the launch count as a performance goal.

## Practice

In [practice.py](practice.py), fill in TODO 1 for `first_token`. Convert the persistent token tile index to its first token. Tile 1 begins at token 16. Compare with [solution.py](solution.py) after trying the exercise.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/06-mega-moe/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/06-mega-moe/solution.py
```

The starter reports `Practice not finished`. A completed run checks the Torch reference, odd widths, duplicate selections, invalid IDs and preallocated buffers. The trace should store `5.28125` at `contributions[1, 1, 0]` and return `[0.73046875, 5.28125, 4.28125]`.

## Review

Why would splitting one token’s slots across blocks break this design?

<details><summary>Answer</summary>

A workgroup barrier cannot wait for other blocks. The reducer could read an unfinished slot. Separate producers would need another launch or a correct cross-block completion protocol.

</details>

[Previous](../05-persistent/README.md) · [Track and sources](../README.md) · [Next](../../06-adaptive-dispatch/README.md)
