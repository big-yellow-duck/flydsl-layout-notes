# 06 · Tune the complete NVFP4 decoder

Tune the path from the original packed checkpoint rows to the complete BF16 output. Start with `weights_per_lane` and `block_threads`. Compare eight and 16 outputs per lane with the LUT and E4M3FN bit decoder, then sweep the number of threads per block. A 16-weight lane owns a full scale group and decodes its scale once. Keep the inputs and independent BF16 reference fixed across runs.

## Count the bytes and handle the last group

![A full group reads eight packed bytes and one scale byte, then writes 32 BF16 bytes.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format/06-tune-dequant/decoder-traffic.svg)

Each full group moves 41 logical bytes. Add the shared FP32 tensor-scale word once per matrix. The streaming control touches the same logical inputs and output and uses simple arithmetic in place of the decode. Divide the logical byte count by measured time to get effective bandwidth.

Each configuration sets the K tile width from its thread count and weights per lane. `fx.idx2crd` maps the flat block ID to the channel and K tile shared by the packed, scale, and output views. The lane slices those block views and defines its register fragments and copy atoms inline.

Follow the two active lanes in a row with K of 17 and 16 weights per lane. Lane 0 reads bytes 0–7 and writes weights 0–15. Lane 1 reads byte 8 and writes weight 16. For this row the launcher selects byte loads and scalar BF16 stores, and the kernel checks each position against K.

## Compare packed FP16 multiplication

Set `packed_multiply=True` to try the packed path. Each lane puts its block scale in both FP16 elements of `half_scale` once before the word loop. The loop multiplies each pair of decoded FP4 weights by `half_scale`, then widens the products to FP32 before applying the tensor multiplier. The finite E2M1 and E4M3FN products are exact in FP16, including signed zero. On gfx1151 the pairwise multiply can emit `v_pk_mul_f16`. The final cast rounds to BF16. [RDNA 3.5 instruction set](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna35_instruction_set_architecture.pdf)

In the archived gfx1151 sweep, enabling packed multiply on the 16-weight, 128-thread layout took the odd `(1025,8193)` shape from 53.30 to 52.84 µs. Compare both paths at the same lane width and block size to measure the multiply itself. [Standalone timings](../results/README.md)

Multiplication order is part of the check. FP4 value 3, block byte `0x5b` (scale 22), and FP32 tensor multiplier `0.10961173474788666` give BF16 bits `0x40e7`. Rounding the product of the two scales to FP32 first produces `0x40e8`.

## Practice

Fill `products` in [practice.py](practice.py) using the two-element FP16 vectors `values` and `half_scale`. The [solution](solution.py) checks the odd tail and offset output, plus all 4,096 code–scale combinations with the midpoint-sensitive multiplier and with a checkpoint scale divisor. Use the benchmark to compare lane configurations and the packed multiply on the same inputs.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format
pixi run python "$format/06-tune-dequant/practice.py"
pixi run python "$format/06-tune-dequant/solution.py"
pixi run python "$format/benchmark.py" --output /tmp/nvfp4-dequant.json
```

[Full timing table](timings.md) · [ISA and checkpoint reproduction](../results/README.md)

## Revision question

Why does moving more work into one lane sometimes make a large shape slower?

<details>
<summary>Answer</summary>

It reduces the number of lanes and blocks for the same shape and can keep more live registers per lane. The saved scale work can be smaller than the loss in throughput.

</details>

[Previous · Reuse the scale](../05-scale-reuse/README.md) · [Format](../README.md) · [Next · Decode and run BF16 matmul](../../02-scalar-dequant/README.md)
