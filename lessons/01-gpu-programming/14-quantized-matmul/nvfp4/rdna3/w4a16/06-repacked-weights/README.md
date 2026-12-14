# 06 · Repack NVFP4 weights once for fused inference

[Lesson 05](../05-lds-bank-conflicts/README.md) reads checkpoint rows. Here we bind the layer scale and prepare the same split-nibble panels as the [standalone decoder](../../../format/07-dequant-lookup/README.md) and [packed-dot kernel](../07-packed-dot-gemv/README.md). The WMMA kernel decodes values inside the K loop. It never writes a dense weight matrix to global memory.

## Prepare once per layer

```python
weights = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
out = matmul_nvfp4_repacked(a, weights)
```

For every eight weights, the four low nibbles carry K0–K3 and the four high nibbles carry K4–K7. Checkpoint bytes `10 32 54 76` become `40 51 62 73` in hex. A K16 group contains two such words and shares one E4M3FN scale byte.

| Tensor | Shape | Contents |
| --- | --- | --- |
| `weights.packed` | `[ceil(N/64),ceil(K/64),64,32]` | Split-nibble weight bytes |
| `weights.scales` | `[ceil(N/64),ceil(K/64),64,4]` | Four scale bytes per row of a panel |
| `weights.tables` | `[2,256,4]` | One 4 KiB table each for BF16 and FP16 |

Padding fills incomplete panels with zeros. Preparation multiplies each block scale by the layer multiplier in FP32, then multiplies by each of the eight E2M1 magnitudes and rounds to the output dtype. Rebuild the panels and tables if a weight or scale changes.

![Channel 0 at K=16 uses scale 0x3c and magnitude code 2 to select BF16 0.75.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/06-repacked-weights/fixed-scale-lookup.svg)

In the worked example, channel 0 at K=16 reads the low nibble of `weights.packed[0,0,0,8]`. Code 2 means 1.0. Its scale byte at `weights.scales[0,0,0,1]` is `0x3c` (1.5). With divisor 2, table row 60, entry 2 gives 0.75. Channel 1 gives 1.0 for the same activation. An activation selecting just K=16 produces `[0.75, 1.0]`.

## Follow the WMMA kernel

The kernel builds `b_global_view` and `scale_global_view` directly over the packed buffers with `fx.make_view`. The first two axes map a channel and a group of K positions into a 64 × 64 panel. The last axis holds the bytes for one load.

| Groups per load | Weight atom | Scale atom | Loads per channel in K64 |
| ---: | ---: | ---: | ---: |
| 1 | 64 bits | 8 bits | 4 |
| 2 | 128 bits | 16 bits | 2 |

The stored panel always covers 64 channels and 64 K positions. The WMMA schedule can vary the output tile and K stage independently. For a K64 stage with one group per load, four lanes each read eight packed bytes from one channel. The next four lanes start at the next channel, just 32 bytes later. A wave of 32 lanes can therefore read 256 consecutive weight bytes across eight channels.

The launcher uses a one-dimensional grid of `blocks_m * blocks_n * SPLIT_K` blocks. `fx.idx2crd` maps the X index to a K split, a tile within a row group and the row group itself. Within the last group, the layout uses the actual number of remaining rows of tiles. For five tile rows, two tile columns and a group width of four, the final two tiles cover row four, columns zero and one.

After `fx.flat_divide` selects the tile dimensions, `weight_plan` and `scale_plan` share the same `b_thread_layout`. Each plan uses its own value layout and copy atom. `get_slice` selects an owner, `partition_S` finds its source and `retile` describes its register destination. The register path maps the WMMA column and scale slot to that owner with `fx.crd2idx`. The staged path distributes successive loads over the wave group and uses `partition_D` to place each decoded K8 word in LDS.

The kernel fetches the 16-byte table row once per K16 group. `decode_palette_word` applies the sign bits and places K0–K3 before K4–K7. The resulting pairs already follow K order.

The selected schedule can keep weights in registers or stage decoded channel rows in LDS for reuse. Some schedules load adjacent K16 groups together or cache the table in LDS. Workgroups can reduce several K slices locally. When separate workgroups split K, the launcher allocates FP32 partials and arrival counters for that call.

The standalone example always exercises WMMA. The full backend can also choose packed dot or standalone decode followed by matmul. The two fused lessons matched the corresponding vLLM outputs bit for bit for all 228 [recorded small-batch cases](../results/gfx1151-vllm-pr-ready.json.gz) with seeded BF16 inputs on gfx1151. WMMA covered 120 of them.

## Practice

1. Pack K0 and K4 into `first_byte` using the low nibbles of `b0` and `b2`.
2. Pack K1 and K5 into `second_byte` using their high nibbles.
3. Move the K-tile axis ahead of the local channel axis. The resulting weight and scale panels share the same first three axes.

The CPU exercise checks both words, signed codes and padding. The full exercise also checks the worked example and six shapes in BF16 and FP16.

[Full practice](practice.py) · [CPU-only practice for steps 1 and 2](practice-repack.py) · [Worked solution](solution.py)

```bash
nv=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16
pixi run --locked python "$nv/06-repacked-weights/practice-repack.py"
pixi run --locked python "$nv/06-repacked-weights/practice.py"
pixi run --locked python "$nv/06-repacked-weights/solution.py"
```

**Revision question.** At K=16, which scale byte belongs to output channel 1?

<details><summary>Answer</summary>

Channel 1 uses `weights.scales[0,0,1,1]`. The byte `0x38` represents 1.0. With a divisor of 2, its weight of 2.0 contributes 1.0 for a unit activation.

</details>

[Historical tuning results](../../../../../../../experiments/nvfp4-staging/lesson06-retune.md) cover the earlier fixed-scale and channel-pair kernels. The two JSON files here record those schedules. The current lesson selects its schedule in Python.

[NVIDIA Transformer Engine NVFP4 format](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) · [Previous · B staging in LDS](../05-lds-bank-conflicts/README.md) · [NVFP4 W4A16](../README.md) · [Next · Packed BF16 pair dots](../07-packed-dot-gemv/README.md)
