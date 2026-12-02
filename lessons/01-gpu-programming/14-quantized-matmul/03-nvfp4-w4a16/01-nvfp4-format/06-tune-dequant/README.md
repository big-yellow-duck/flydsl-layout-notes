# 06 · Tune the complete NVFP4 decoder

Tune the path from the original packed checkpoint rows to the complete BF16 output. Keep the independent BF16 reference and the original inputs fixed while varying the arithmetic, work per lane, and block size.

## Count the bytes and handle the last group

![A full group reads eight packed bytes and one scale byte, then writes 32 BF16 bytes.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format/06-tune-dequant/decoder-traffic.svg)

Each full group moves 41 logical bytes. Add the shared FP32 tensor-scale word once per matrix. The streaming control touches the same logical inputs and output and uses simple arithmetic in place of the decode. Divide the logical byte count by measured time to get effective bandwidth.

Each configuration sets the K tile width from its thread count and weights per lane. `fx.idx2crd` maps the flat block ID to the channel and K tile shared by the packed, scale, and output views. The lane slices those block views and defines its register fragments and copy atoms inline.

Follow the two 16-weight lanes in a row with K of 17. Lane 0 can copy its eight packed bytes and sixteen outputs as full spans. Lane 1 copies byte 8 and stores weight 16. The launcher chooses transfer sizes that respect the row stride and allocation alignment. The kernel checks individual bytes and stores at the partial group.

## Try an exact packed multiply

The finite E2M1 and E4M3FN values have an exactly representable FP16 product, including signed zero. Form an FP16 pair from two decoded weights, multiply it by the scale in both slots, and widen the products to FP32 before applying the tensor multiplier. On gfx1151 this can emit `v_pk_mul_f16`. The final cast rounds to BF16. [RDNA 3.5 instruction set](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna35_instruction_set_architecture.pdf)

Multiplication order is part of the check. FP4 value 3, block byte `0x5b` (scale 22), and FP32 tensor multiplier `0.10961173474788666` give BF16 bits `0x40e7`. Rounding the product of the two scales to FP32 first produces `0x40e8`.

## Practice

Fill `products` in [practice.py](practice.py) using the two-lane FP16 vectors `values` and `half_scale`. The [solution](solution.py) checks the odd tail and offset output, plus all 4,096 code–scale combinations with the midpoint-sensitive multiplier and with a checkpoint scale divisor. Use the benchmark to see where packed multiplication or another lane configuration changes the runtime.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format
pixi run python "$format/06-tune-dequant/practice.py"
pixi run python "$format/06-tune-dequant/solution.py"
pixi run python "$format/benchmark.py" --output /tmp/nvfp4-dequant.json
```

[Timing, ISA, and checkpoint reproduction](../results/README.md)

## Revision question

Why does moving more work into one lane sometimes make a large shape slower?

<details>
<summary>Answer</summary>

It reduces the number of lanes and blocks for the same shape and can keep more live registers per lane. The saved scale work can be smaller than the loss in throughput.

</details>

[Previous · Reuse the scale](../05-scale-reuse/README.md) · [Format](../README.md) · [Next · Decode and run BF16 matmul](../../02-scalar-dequant/README.md)
