# 06 · Tune the complete NVFP4 decoder

Tune the path from the original packed checkpoint rows to the complete BF16 output. Start with `weights_per_lane` and `block_threads`. Compare eight and 16 outputs per lane with the LUT and E4M3FN bit decoder, then sweep the number of threads per block. A 16-weight lane owns a full scale group and decodes its scale once. Keep the inputs and independent BF16 reference fixed across runs.

## Count the bytes in a complete scale block

![A full group reads eight packed bytes and one scale byte, then writes 32 BF16 bytes.](../../../../../../assets/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format/06-tune-dequant/decoder-traffic.svg)

Each NVFP4 scale block has 16 E2M1 weights packed into eight bytes and one E4M3FN scale byte. Decoding writes 32 BF16 bytes per block, for 41 logical bytes of traffic. The shared FP32 tensor-scale word adds four bytes per matrix, so the total is `41 × N × (K/16) + 4` with K divisible by 16. The streaming control touches the same logical inputs and output and uses simple arithmetic in place of the decode. Divide the logical byte count by measured time to get effective bandwidth.

Each configuration sets the K tile width from its thread count and weights per lane. `fx.idx2crd` maps the flat block ID to the channel and K tile shared by the packed, scale, and output views. The lane slices those block views and defines its register fragments and copy atoms inline.

Follow the two active lanes in a row with K of 32 and 16 weights per lane. Lane 0 reads bytes 0–7 and writes weights 0–15. Lane 1 reads bytes 8–15 and writes weights 16–31. Each lane uses its own E4M3FN scale. With aligned buffers and wide copies enabled, each lane uses one 64-bit packed load and two 128-bit BF16 stores. The last launch tile can have inactive lanes even when every stored scale block is full.

## Compare packed FP16 multiplication

Set `packed_multiply=True` to try the packed path. Each lane puts its block scale in both FP16 elements of `half_scale` once before the word loop. The loop multiplies each pair of decoded FP4 weights by `half_scale`, then widens the products to FP32 before applying the tensor multiplier. The finite E2M1 and E4M3FN products are exact in FP16, including signed zero. On gfx1151 the pairwise multiply can emit `v_pk_mul_f16`. The final cast rounds to BF16. [RDNA 3.5 instruction set](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna35_instruction_set_architecture.pdf)

In the full-block gfx1151 sweep at `(N,K) = (1025,8208)`, the 16-weight, 128-thread layout took 36.04 µs with FP32 multiplication and 38.84 µs with packed FP16. This comparison holds lane width and block size fixed. [Standalone timings](timings.md)

Multiplication order is part of the check. FP4 value 3, block byte `0x5b` (scale 22), and FP32 tensor multiplier `0.10961173474788666` give BF16 bits `0x40e7`. Rounding the product of the two scales to FP32 first produces `0x40e8`.

## Practice

Fill `products` in [practice.py](practice.py) using the two-element FP16 vectors `values` and `half_scale`. The [solution](solution.py) checks two complete scale blocks per row with an offset output, plus all 4,096 code–scale combinations with the midpoint-sensitive multiplier and with a checkpoint scale divisor. Use the benchmark to compare lane configurations and the packed multiply on the same inputs.

```bash
format=lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/01-nvfp4-format
pixi run python "$format/06-tune-dequant/practice.py"
pixi run python "$format/06-tune-dequant/solution.py"
pixi run python "$format/benchmark.py" --output /tmp/nvfp4-dequant.json
```

The default synthetic sweep uses `(N,K) = (2,32)`, `(256,3072)`, and `(1025,8208)`. The large case has 513 complete scale blocks per row and ends partway through a launch tile. Use one `--shape N K` per case when selecting a custom set, with K divisible by 16. [Full timing table](timings.md) · [ISA and checkpoint reproduction](../results/README.md)

## Revision question

Why does moving more work into one lane sometimes make a large shape slower?

<details>
<summary>Answer</summary>

It reduces the number of lanes and blocks for the same shape and can keep more live registers per lane. The saved scale work can be smaller than the loss in throughput.

</details>

## Carry the LUT and scale reuse into fused matmul

Start the medium and Qwen fused matmuls with the fused LUT and decoded-scale reuse path, staging B through LDS. In the standalone decoder, each lane decodes a chunk along K and can write eight BF16 weights to global memory with a 128-bit copy. The fused checkpoint path also decodes along K. Each lane reads one 16-weight group from an original checkpoint row, reuses its decoded scale across two eight-weight LUT words, and publishes each eight-value chunk with a 128-bit LDS copy. WMMA then consumes the staged tile without materializing a dense BF16 weight matrix in global memory. Choose the block size with the fused tile and wave layout. [Fused checkpoint inputs](../../03-fused-dequant-matmul/README.md#read-checkpoint-native-b)

On gfx1151, the fused sweep with the earlier K-major inputs measured 51.97 µs for LUT with scale reuse and 62.82 µs for arithmetic at `M×N×K = 16×1024×8192`, both with B in LDS. The earlier standalone checkpoint sweep selected 128-thread arithmetic for the Qwen projections. The 256-thread LUT led on the current flat launch with synthetic weights of the same shapes. For the fused Qwen comparison, measure both decoders from the same packed checkpoint inputs through the final matmul output at the target `M` values, using `(N,K) = (5120,17408)` for down and `(17408,5120)` for gate. Include any layout conversion required by either path in its timed run. [Standalone timings](timings.md#choose-a-configuration-for-production-shapes) · [Fused tuning results](../../results/README.md)

[Previous · Reuse the scale](../05-scale-reuse/README.md) · [Format](../README.md) · [Next · Decode and run BF16 matmul](../../02-dequant-matmul/README.md)
