# 06 · Repack NVFP4 weights once for fused inference

[Lesson 05](../05-lds-bank-conflicts/README.md) reads packed checkpoint rows and applies the tensor scale inside each matmul. When inference uses the same weights and tensor scale across forwards, lesson 06 can prepare both once. The kernel keeps lesson 05's WMMA pipeline, register routes, and three B staging modes. It selects the decode from the prepared tensor's rank and derives the LDS layout from the tile dimensions and `b_lds_mode`.

## Prepare a layer with a fixed tensor scale

```python
weights = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
out = matmul_nvfp4_repacked(a, weights)  # Reuse for every M
```

The repacker rearranges the checkpoint into blocks of 64 channels by 64 K positions. Each of the four K16 groups in a channel retains its eight weight bytes and one E4M3FN scale byte. A lane reads a complete group with a 64-bit weight load. The two physical tensor shapes are `[ceil(N/64),ceil(K/64),64,32]` for weights and `[ceil(N/64),ceil(K/64),64,4]` for scales. Both have contiguous last axes. The repacker pads the final tiles with zero-filled channels and whole K16 groups.

The third tensor is a shared **4 KiB lookup table**. Each of the 256 possible scale bytes selects a 16-byte row containing eight BF16 values, one per E2M1 magnitude. Preparation multiplies the magnitude by the decoded block scale in FP32, applies the tensor multiplier (or reciprocal divisor), then rounds to BF16. The table stores the eight low bytes together and the eight high bytes together. A lane uses byte permutations to look up eight values at a time, applies their sign bits, and publishes contiguous BF16 values to LDS. Padding and swizzling now act on the **channel rows** of the staging tile. [Standalone repack and decode walkthrough](../../../format/06-repacked-weights/README.md)

![Channel 0 at K=16 uses scale 0x3c and magnitude code 2 to select BF16 0.75.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/06-repacked-weights/fixed-scale-lookup.svg)

In the worked example, channel 0 at K=16 reads the low nibble of `weights.packed[0,0,0,8]`. Code 2 means 1.0. Its scale byte at `weights.scales[0,0,0,1]` is `0x3c` (1.5). With divisor 2, table row 60, entry 2 gives 0.75. Channel 1 gives 1.0 for the same activation. An activation selecting just K=16 produces `[0.75, 1.0]`.

The prepared tensors own their storage. Rebuild them if the weights, block scales, or bound tensor scale change. Both Qwen projections need 47.8125 MiB for the packed bytes and block scales, plus 4096 bytes for the table. One prepared copy serves every row bucket.

## Keep the tensor scale as a forward input

The two-argument repacker keeps the original channel-pair path available when the tensor scale varies between calls. Start with the same `[2,32]` activations and checkpoint fixture as lesson 05. Channel 0 starts with byte `0x22`, and channel 1 starts with `0x44`. At K=0 the two low nibbles become byte `0x42`. At K=1 the two high nibbles also become `0x42`. The checker exercises distinct low and high nibbles separately across nine channels.

![Two checkpoint channel rows are regrouped into one byte per K position for the first two channels.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/06-repacked-weights/channel-pairs.svg)

| Operand | Checkpoint storage | Prepared storage |
|---|---|---|
| E2M1 weight bytes | `[N,K/2]`, two successive K values per byte | `[K,padded_N/2]`, two successive channels per byte |
| E4M3FN scale bytes | `[N,K/16]` | `[K/16,padded_N]` |
| FP32 tensor scale or divisor | Scalar or length one | Passed directly to each fused call |

`padded_N` rounds N up to eight so a lane can load a complete word. Any added channels contain zeros. The logical output still has N columns. Both measured Qwen widths are already multiples of eight, so each prepared projection uses the same 47.8125 MiB for weights and block scales as its checkpoint representation. Keeping both copies resident costs another 47.8125 MiB per projection.

```python
weights = repack_nvfp4_weights(packed, scales)  # Once when loading the layer
out = matmul_nvfp4_repacked(a, weights, divisor, scale_is_divisor=True)
```

For the `16×64×32` trace, a 32-thread workgroup assigns eight lanes across N and four along K. Lane 0 loads K=0, channels 0–7 from `weights.packed[0,0:4]`. Lane 8 loads the same channels at K=1. The kernel reuses each scale over its 16 K positions and publishes vectors of eight decoded channels to LDS. Here the physical LDS rows run along N, so the three B modes from lesson 05 change the pitch or permutation of **K rows**. The WMMA fragment reads logical `(N,K)` coordinates in every mode. With divisor 2 the final result is again `[[0.75, 1.0], [1.25, 2.0]]`.

## Measured inference and preparation cost

On Radeon 8060S, prepared lesson 06 reduced latency by more than 2% on both held-out seeds at 19 of 19 tested down and gate shapes. The paired reductions ranged from 10.3% at gate M=128 to 41.3% at down M=1. At gate M=128, lesson 05 took 0.795 ms. The prepared kernel took 0.779 ms with that schedule and 0.714 ms with its own. One-time preparation took 0.686 ms for down and 0.684 ms for gate. Its estimated break-even was 2–9 forwards depending on shape.

The [retuning report](../../../../../../../experiments/nvfp4-staging/lesson06-retune.md) compares the installed fixed-scale forward with the installed checkpoint-native lesson 05 and the earlier channel-paired lesson 06. It includes separate timings for one-time preparation and for a complete graph that prepares the layer on every replay. Both scripts include gfx1151 defaults for the fixed-scale and runtime-scale paths and use updated JSON schedules when present. [Fixed-scale settings](tuned-fixed-scale-gfx1151.json) · [Channel-pair settings](tuned-gfx1151.json) · [Original fixed-geometry comparison](../../../../../../../experiments/nvfp4-staging/fused-lessons.md)

The Lesson 05-based rewrite used the same Qwen checkpoint tensors and installed schedules as commit `9228fea` on Radeon 8060S. Across 19 shapes per format, the median paired prepared-forward latency changed by −0.17% to +0.48% for fixed scale and −1.08% to +0.64% for runtime scale. The 12 prepare-plus-forward comparisons were within 0.80%. All compared outputs matched bit for bit.

## Practice

1. In `practice.py`, set `low_k` by placing the even channel's low nibble in bits 0–3 and the odd channel's low nibble in bits 4–7.
2. Set `high_k` for the next K position using the upper nibbles of those same source bytes. The scaffold interleaves K rows, transposes the scale bytes, and checks every original nibble and scale plus zero-filled tail channels.
3. Set `channel_threads` from the number of eight-channel words across the tile. The fixed-scale layout and table builder are supplied. The checker exercises both layouts, all three staging modes and a split-K case with odd N and a partial K stage. It also checks the padded swizzle at stage K16 and K64.

[Full practice](practice.py) · [CPU-only practice for steps 1 and 2](practice-repack.py) · [Worked solution](solution.py)

```bash
nv=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16
pixi run --locked python "$nv/06-repacked-weights/practice-repack.py"
pixi run --locked python "$nv/06-repacked-weights/practice.py"
pixi run --locked python "$nv/06-repacked-weights/solution.py"
```

**Revision question.** At K=16, which scale byte belongs to output channel 1?

<details><summary>Answer</summary>

The kernel reads `weights.scales[1,1]`. Scale row 1 covers K=16–31. In the fixture its byte is `0x38` (1.0) and the FP32 divisor is 2. The E2M1 channel-1 weight of 2.0 contributes 1.0 for a unit activation.

</details>

[NVIDIA Transformer Engine NVFP4 format](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) · [Previous · B staging in LDS](../05-lds-bank-conflicts/README.md) · [NVFP4 W4A16](../README.md) · [Next · BF16 MoE](../../../../../15-bf16-moe/README.md)
