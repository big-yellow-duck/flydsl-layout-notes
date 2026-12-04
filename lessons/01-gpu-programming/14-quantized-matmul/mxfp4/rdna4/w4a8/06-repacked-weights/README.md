# 06 · Repack weights for repeated forwards

Lesson 06 adds zero configuration parameters to lesson 05. The kernel always reads word-major weights. It inherits the same A/B register placement, three B LDS layouts, and grouped FP32 scaling.

Prepare `words[K/8,N,4]` from checkpoint rows `packed[N,K/2]` and `scales[K/32,N]` from `scales[N,K/32]`. Four adjacent bytes still encode eight consecutive K positions for one channel. In the trace with N=67, channel 1 and K=32 select `words[4,1,:]` at byte offset `(4*67+1)*4=1076`. Its bytes are `[64,65,66,67]`. The forward decodes the eight unscaled E2M1 values into exact E4M3FN operands.

Complete [the preparation exercise](practice-repack.py) first. In its two TODOs, compute `word_major` and `scale_major` by permuting the channel and K-group axes. In the forward exercise, fill `local_channel` and `word_in_row` by splitting a linear word index with the tile's channel count. For a 64-channel tile, word 65 selects channel 1 and word 1.

Repack the checkpoint once, then reuse the prepared weights for each activation batch. Only the forward belongs in the timed region.

```python
weights = repack_mxfp4_weights(packed, scales)  # Once, before timing
out = matmul_mxfp4_repacked(a, weights)
```

For the R9700 gate/up projection at M=1, the default schedule uses one wave per workgroup, places both operands in registers, and covers one K32 scale group per stage. Each half-wave prefetches one eight-weight word per lane and K16 step. B stays compressed until the lane expands the word into its WMMA fragment. With `right_in_registers=False`, neighboring lanes instead stage the decoded words through the selected B LDS layout.

The checker clears the original checkpoint after preparation, runs two activation batches against the same prepared weights, and checks the full BF16 outputs.

## Apply the scale after WMMA

For code 1 and scale byte 117 the checkpoint represents `0.5 × 2⁻¹⁰ = 2⁻¹¹`. Casting this weight directly to E4M3FN would produce zero. The fixed LUT instead emits the byte `0x30` for 0.5. Two K16 WMMAs accumulate one K32 dot product in FP32. Each output slot loads its channel’s scale, applies `ldexp(group_sum, scale_byte - 127)`, and adds that partial to the running total. A 16-wide stage scales each K16 partial separately. Scale byte 255 propagates NaN.

The E4M3FN decoder uses two permutations with eight magnitude bytes `00 30 38 3c 40 44 48 4c`. An identity activation checks every one of the 4,096 code/scale pairs against a BF16-rounded MXFP4 value.

For the ten measured R9700 shapes, the launcher selects the winning workgroup tile, K stage, split count and operand placement. Other shapes use lesson 05’s schedule selection. The benchmark uses real layer-0 Quark checkpoint weights and validates changed-activation graph replay. [Both registers versus B in LDS and FlyDSL PR 1374](../results/repacked-registers-vs-pr1374.md)

The follow-up experiment feeds lane-packed weights and folded E5M2 operands through this same prefetch loop. [WMMA feed experiment](../../../../../../../experiments/rdna4-w4a8-prefetch/README.md)

[Practice](practice.py) · [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/06-repacked-weights/practice-repack.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/06-repacked-weights/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/06-repacked-weights/solution.py
```

Which axis is contiguous inside a word?

<details><summary>Answer</summary>

The four checkpoint bytes for eight consecutive K positions.

</details>

[Previous](../05-lds-bank-conflicts/README.md) · [Next · WMMA lane order](../07-wmma-lane-weights/README.md) · [RDNA 4 W4A8](../README.md) · [Measurements](../results/README.md)
