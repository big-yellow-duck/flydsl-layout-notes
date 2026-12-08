# 02 · Decode NVFP4, then multiply

Decode checkpoint-native weights into dense BF16 `W[N,K]` using the [tuned standalone decoder](../../../format/05-scale-reuse/README.md). Then launch BF16 matmul. Both this lesson and the fused lesson start from the same packed weights and scales.

## Follow the scale boundary through both launches

Use `(M,N,K) = (2,2,32)`. Both checkpoint channels store 16 bytes of `0x22`, so every FP4 code represents 1. Channel 0 uses scale bytes `0x38` and `0x3c`, which decode to 1 and 1.5. Channel 1 uses `0x38` for both blocks. The tensor multiplier is 0.5.

![Decode writes W with shape (2,32). BF16 matmul consumes its transposed view and writes C.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/02-dequant-matmul/decode-then-matmul.svg)

The first launch writes `W[0,15] = 0.5` and `W[0,16] = 0.75` on either side of the scale boundary. The next launch contracts K in `A[M,K] @ W.T[K,N]`. Activation row 0 selects K=16, and row 1 sums K=15 and K=16. The output has shape `(2,2)`, with `C[0,0] = 0.75` and `C[1,0] = 1.25`.

The wrapper accepts E4M3FN scale bytes and an FP32 multiplier. For a compressed-tensors checkpoint, pass the stored `weight_global_scale` with `scale_is_divisor=True`. The decoder chooses its configuration by device and shape. Its dense workspace has shape `(N,K)` and can be supplied for repeated calls or graph capture. [Measured comparison](../results/README.md#checkpoint-native-fused-versus-unfused)

## Practice

Fill `right_operand` in [practice.py](practice.py) to put K first in the right operand. The [solution](solution.py) checks the full BF16 workspace and the output for both a divisor and a multiplier. The checkpoint is **`C[0,0] = 0.75, C[1,0] = 1.25`**.

```bash
nvfp4=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16
pixi run python "$nvfp4/02-dequant-matmul/practice.py"
pixi run python "$nvfp4/02-dequant-matmul/solution.py"
```

## Revision question

Does `W.T` allocate a second dense weight matrix?

<details>
<summary>Answer</summary>

It changes the axes and strides of the tensor view. The BF16 matmul reads the same dense storage that the decode launch wrote.

</details>

[Previous · Decode repacked weights to BF16](../../../format/06-repacked-weights/README.md) · [NVFP4 W4A16](../README.md) · [Next · Fuse decode into matmul](../03-fused-dequant-matmul/README.md)
