# 06 · Repack MXFP4 weights once for inference

A loaded linear layer uses the same weights for many activation batches. Its checkpoint stores a contiguous K row per output channel. Lesson 05 reads that layout directly. Here the loader rearranges the weights once. In the worked 64-channel tile, a wave can then read eight K weights from each of 32 neighboring channels in one contiguous 128-byte span. The loader also rearranges the nibbles within each word so the kernel can look up scaled BF16 bytes directly. The kernel uses BF16 WMMA, FP32 accumulation, split-K support, and three LDS layouts. [Lesson 05](../05-lds-bank-conflicts/README.md) · [Scaled BF16 lookup](../../../format/06-scaled-bf16-lut/README.md)

```python
# Once when the layer loads, on the same device as its activations.
prepared = repack_mxfp4_weights(checkpoint_weight, checkpoint_scale)

# For each forward pass, with a new BF16 activation matrix.
out = matmul_mxfp4_repacked(a, prepared)
```

With `config` omitted, the launcher looks up the measured `(M,N,K)` on the Radeon 8060S (gfx1151, 20 PyTorch multiprocessors). Other shapes or supported devices use the padded walkthrough tile. To experiment with a fixed schedule, pass an explicit `Config`. Its `b_lds_mode` accepts `baseline`, `padding` or `padding_swizzle`. These modes control the physical LDS rows used by staging stores and WMMA loads. The prepared global-memory format works with all three.

## Choose a layout for the consumer

| Tensor | Checkpoint layout | Prepared layout | What stays together |
| --- | --- | --- | --- |
| E2M1 weight bytes | `[N, K/2]` | `[K/8, N, 4]` | Eight consecutive K weights in one channel, with K0–3 in the low nibbles and K4–7 in the high nibbles |
| E8M0 scale bytes | `[N, K/32]` | `[K/32, N]` | The scales of neighboring channels at the same K group |

Both buffers are contiguous and own their storage. Each eight-weight word still occupies four bytes. The one-time preparation makes the global loads contiguous across channels and arranges the nibbles so the two lookup passes address consecutive runs of K values. A forward reads the prepared word with `BufferCopy32b` and its scale with `BufferCopy8b`. E8M0 bytes 2–252 use the scaled BF16 byte tables. The arithmetic decoder handles subnormals, overflow, and NaN scales. [Scaled BF16 lookup](../../../format/06-scaled-bf16-lut/README.md)

## Trace lane 1

Use `N=67`, `K=96` and a `32×64×32` group tile with four wave32s. The exercise uses 33 activation rows for its second forward, giving two M tiles and two N tiles. Follow slot 0 of lane 1 in the first N tile, at the start of the second K stage (`first_k=32`).

![Offsets for channels 0–3 at K=32 before and after repacking. Channel 1 is highlighted.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/06-repacked-weights/word-major.svg)

1. **Group the checkpoint bytes.** Channel 1 starts at byte 48. K=32 advances by 16 packed bytes, so offsets 64–67 contain the four byte values `[64,65,66,67]` in this fixture. Reshape the weight to `[N,K/8,4]`. Repack the nibbles from `40 41 42 43` to `20 44 31 44` in hex, then exchange the first two axes and copy into contiguous storage.
2. **Find the word in prepared storage.** K=32 selects word group 4. Lane 1 owns channel 1, so the first byte offset is `(4*67 + 1)*4 = 1076`. Lanes 0, 1, 2 and 3 issue four-byte reads at offsets 1072, 1076, 1080 and 1084. Scale group 1 for channel 1 is at byte `1*67 + 1 = 68` in the separate scale buffer.
3. **Decode and publish.** The low nibbles of the prepared word are `0, 4, 1, 4` for K32–35. With scale byte 127, code 4 for K33 gives 2. The identity activation selects that weight, so `C[33,1] = 2`. Lane 1 publishes the eight decoded values into logical LDS row 1 at local K=0–7. The configured LDS mode controls the physical row address. A padded channel at the right edge is redirected beyond the buffer so it cannot read the following K group.

```python
# Both the global load and the LDS store use this lane ownership.
word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
local_channel = word % GROUP_TILE_N
word_in_row = word // GROUP_TILE_N
first_k = stage_first_k + 8 * word_in_row
```

## Historical word-major timings on gfx1151

These measurements predate the split-nibble decoder. The launch presets come from those runs. [Split-nibble decoder experiment](../../../../../../../experiments/mxfp4-w4a16-optimization/results/split-nibble-lut-gfx1151.md)

These GPU-event medians use layer-zero Quark checkpoint weights on a Radeon 8060S with FlyDSL 0.4.1. Each row holds the tile, waves, K splits and LDS mode fixed at the earlier lesson 05 selection. Down uses `(N,K)=(5120,17408)`, gate/up uses `(34816,5120)`. Each graph produced one BF16 output per replay, with 15 shuffled batches of three replays after warmup.

| Projection | M | Lesson 05 from checkpoint (ms) | Repack + lesson 06 on every call (ms) | Lesson 06 with weights ready (ms) |
| --- | ---: | ---: | ---: | ---: |
| Down | 1 | 0.439 | 2.069 | 0.293 |
| Down | 512 | 2.582 | 4.381 | 2.647 |
| Gate/up | 1 | 0.694 | 6.834 | 0.620 |
| Gate/up | 512 | 5.260 | 11.496 | 5.171 |

At M=1, preparing once lowered forward latency by 33% on down and 11% on gate/up. At M=512 the prepared down forward took 2.5% longer, and gate/up took 1.7% less time. Paying for the conversion on every call made all four cases slower. These four matched schedules measure the layout change. The per-shape tuning results below use the repacked kernel to choose the schedule. [Timing harness](../../../../../../../experiments/mxfp4-w4a16-optimization/benchmark_lesson06_repack.py) · [Configurations and samples](../../../../../../../experiments/mxfp4-w4a16-optimization/results/lesson06-repack-gfx1151.json)

## Tune for repeated forwards

On the 22 down and gate/up shapes, the tuner timed 537 legal configurations with prepared weights. It selected padding alone for 12 shapes and padding plus swizzle for 10. Baseline was eligible throughout. Thirteen selected schedules differed from the inherited lesson 05 settings. The largest held-out change was down at M=16, from 0.669 ms to 0.313 ms. These are the fastest candidates retained by this search and its 1% near-tie rule. [Per-shape tuning and full-graph results](../../../../../../../experiments/mxfp4-w4a16-optimization/results/lesson06-tuned-gfx1151.md) · [Launcher configurations](tuned-gfx1151.json)

The inference comparison runs the selected lesson 05, lesson 06 and AITER PR schedules together on the same GPU. With weights ready, lesson 06 had the lowest median on 19 of 22 shapes. Lesson 05 led on two and AITER on one. Preparing lesson 06 weights cost 2.016 ms for down and 6.180 ms for gate/up, once per layer. [Three-way inference timings](../../../../../../../experiments/mxfp4-w4a16-optimization/results/tuned-inference-gfx1151.md)

## Decode B directly into WMMA registers

Set `right_in_registers=True` to have each WMMA lane load its own words from the same prepared buffer. The lane builds BF16 byte tables once per scale slot and reuses them for its words. Special scale bytes select corrected table entries for subnormals, overflow, and NaN. With A in registers too, the forward allocates no LDS and uses no LDS barriers. [Matched placement benchmarks](../../../../../../../experiments/mxfp4-w4a16-optimization/results/right-in-registers-gfx1151.md)

## Practice

- [practice-repack.py](practice-repack.py) runs on CPU. Fill in `split_words` and `scale_major`. The checker reconstructs every checkpoint row from the prepared buffers and checks the example word and scale.
- The standalone [practice.py](practice.py) supplies the completed repack so you can focus on lane ownership. Fill in `local_channel` and `word_in_row` in the shared lane mapping. Both the prefetch and the LDS store use it.
- [solution.py](solution.py) contains the complete repack and GPU kernel. The checker prepares once and overwrites the source buffers. It first uses identity activations to expose every decoded weight, then checks a 33-row forward against an independent CPU FP32 product. It exercises all three staging modes, a partial K64 stage with two splits, partial output tiles, and output guard bytes.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/06-repacked-weights
pixi run --locked python "$lesson/practice-repack.py"
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

## Revision question

At K=40, which weight and scale bytes does the same channel read?

<details>
<summary>Answer</summary>

Word group 5 for channel 1 starts at byte `(5*67 + 1)*4 = 1344`. Both K=32 and K=40 belong to the same group of 32 weights, so the scale stays at byte 68.

</details>

[Previous · Remove LDS bank conflicts](../05-lds-bank-conflicts/README.md) · [MXFP4 W4A16](../README.md) · [Next · Double-buffer the LDS stage](../07-double-buffered-lds/README.md)
