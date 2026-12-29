# 01 · One routed FP8 matmul

Two tokens can choose the same expert in different slots. Put those tokens in one WMMA tile, then put their outputs back into the original slots.

```python
y = routed_matmul(x, ids, packed, scales, factors)
```

Use BF16 activations `x[T,K]`, int32 expert IDs `ids[T,top_k]` and the three [checkpoint tensors](../../format/04-fp8-experts/README.md) on the same GPU. Both N and K must be multiples of 16. The output is FP32 `y[T,top_k,N]`. IDs outside [0,E) leave a zero slot. Repeated choices remain separate. Router coefficients enter later, after the down projection.

## Trace one route

For four experts, the first fixture uses `ids = [[1,0],[0,-1],[1,3]]`. Flatten a slot to `route = token * top_k + slot`. Sorting live routes by expert gives this worklist.

| Expert | Original routes | Padded rows | Source tokens |
| ---: | --- | --- | --- |
| 0 | 1, 2 | 0, 1 | 0, 1 |
| 1 | 0, 4 | 16, 17 | 0, 2 |
| 3 | 5 | 32 | 2 |

Expert 2 takes no tile. The padding rows contain zeros and never scatter. Row 16 reads token 0 and writes route 0. Row 17 reads token 2 and writes route 4. Each wave owns 16 padded rows × 16 channels for a single expert.

![Route 4 uses expert 1 at padded row 17 and writes back to token 2, slot 0.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/01-routed-matmul/restore.svg)

## Three scales, three locations

1. For each token compute `a = max(abs(x)) / 448`, using 1 for an all-zero row. Convert `x / a` to E4M3FN once before gathering routes.
2. Each half-wave supplies eight consecutive K values. Multiply two FP8 fragments with FP32 accumulation. Clear the partial before every K16 dot, multiply that partial by its channel’s block scale and add it to the running total.
3. When restoring slots, multiply the total by the expert factor and token scale. Both are constant across K.

In the first fixture, token 0 contains ones. Its FP8 entries are 448 and its scale is 1/448. Expert 1, channel 0 has 32 unit weights with block scales 1 and 1.5. After restoring the token scale and applying the expert factor 0.5, the output is **(16 + 24) × 0.5 = 20**. Applying the final block scale to both groups would give 24.

## Practice

Fill in `contribution` in [practice.py](practice.py). Which two values belong to just the current K16 group? Keep earlier groups intact. Run from the repository root and compare with [solution.py](solution.py).

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/01-routed-matmul
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

The CPU check visits the original slots directly and reconstructs weights from checkpoint nibbles. It includes the activation rounding step. The fixtures cover a zero token, duplicate slots, an entirely invalid batch, a subnormal scale and an expert crossing the 16-row boundary.

[W8A8](../README.md) · [Next · Pair gate and up](../02-gate-up/README.md)
