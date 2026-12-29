# 02 · Pair gate and up channels

[The first projection](../01-routed-matmul/README.md) restores a separate FP32 vector for each router slot. For a gate/up projection the first I entries feed a nonlinear activation and the next I supply the corresponding multipliers. What can one wave produce if it owns both halves?

```python
mid = gate_up(x, ids, packed, scales, factors, activation="silu")
```

The checkpoint has shape [E, 2I, H/2]. Each expert’s first I rows contain the gate. The remaining I rows contain up. The block scales have shape [E, 2I, H/16] and one FP32 factor serves both halves of an expert. The [solution](solution.py) takes BF16 tokens [T, H] and int32 router IDs [T, S]. It returns BF16 [T, S, I]. Use contiguous, 16-byte aligned ROCm tensors and widths H and I divisible by 64.

## Follow two slots

For three tokens with IDs `[[1,2],[2,1],[1,-1]]`, the live routes for expert 1 are 0, 3 and 4. A GPU histogram gives each route a distinct rank. An exclusive prefix sum over experts assigns storage for a compact list of route IDs and a list of tiles. Each tile holds the expert number, first position and live row count. The order within an expert can change with the order in which lanes arrive.

For route 3, integer division by S = 2 gives token 1. The wave reads this token’s FP8 row once for both halves of a K16 step. Channel n uses weight rows n and I+n, each with its own block scale. Each projection restores the expert and token multipliers before rounding to BF16. The wave writes only the activated product to `mid[1,1,n]`. The missing route for token 2 stays zero.

![The wave reuses token 1 for the gate and up rows of expert 1.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/02-gate-up/paired.svg)

| Activation | BF16 channel computation |
| --- | --- |
| `"silu"` | Round SiLU(gate), multiply by up and round again. |
| `"gelu_tanh"` | Round the tanh approximation of GELU, multiply by up and round again. |
| `("situ", 7.0, 7.0)` | Soft-cap gate and up with 7 × tanh(x / 7), multiply by sigmoid of the original gate and round the product once. |

## Measured gain

The [full-layer comparison](../../../../../../../experiments/nvfp4-moe-rdna4/progression.csv) uses 512 hidden channels, 256 intermediate channels, 16 experts and two slots. For each of the three activations at M = 1, 32 and 257, both paths include the same down projection and weighted sum. Paired gate/up won all 24 rounds in each case against tuned lesson 01. Median paired savings ranged from 23.05% to 25.97% in eager execution.

## Practice

Complete the sigmoid in [practice.py](practice.py). For SiLU, `arg` is the gate itself. For GELU it is the argument obtained by writing (1 + tanh(z)) / 2 as sigmoid(2z). Use the identity exp(x) = 2 raised to x × log₂(e). Where does the minus sign go?

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/02-gate-up
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

[Full-layer comparison](../../../../../../../experiments/nvfp4-moe-rdna4/README.md) · [Next · Down and reduction](../03-down-reduction/README.md)
