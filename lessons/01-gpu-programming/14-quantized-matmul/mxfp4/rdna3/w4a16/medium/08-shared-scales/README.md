# 08 · Reuse one scale across four words

**M = 80, N = K = 5120 on gfx1151.** One wave owns an 80 × 32 output tile. With 80 live rows the wave can use five
16-row WMMA fragments. Keep A in registers and stage the decoded B tile once
for all five. The grid has 160 workgroups and needs no split-K reduction.

### Trace lane 7

In a K32 stage, each lane loads four K8 words from a single channel. Lane 7
gets word indices 7, 39, 71 and 103 within the tile. Dividing each by 32 gives
the K8 position. The remainder always gives channel 7. Only the first slot
loads the scale.

Follow `publish_b_to_lds`. For ordinary exponents the lane builds one pair of
lookup tables and uses them for all four words. The edge path handles unusual
exponents separately. A padded row contains 40 BF16 elements, so 32 channels
occupy 2,560 bytes in LDS. Two K16 WMMA steps consume the stage.

### Exercise

Complete `_word_slot` in the publication loop. The registers hold consecutive
channels for each K8 position. For one channel per lane, K8 position 3 reads
slot 3. For two channels per lane, position 3 would use slots 6 and 7.

### Run the example

[Practice](practice.py) · [Solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/medium/08-shared-scales
export PATH="$PWD/.pixi/envs/default/bin:$PATH"
export ROCM_PATH="$(rocm-sdk path --root)"
export PATH="$ROCM_PATH/lib/llvm/bin:$ROCM_PATH/bin:$PATH"
export FLYDSL_GPU_ARCH=gfx1151
python "$lesson/practice.py"
python "$lesson/solution.py"
```

The starter stops at the missing expression. The completed exercise checks
the index calculation and compares the GPU output with an independent
reference decoded from the checkpoint bytes. Use contiguous aligned tensors
and a separate output buffer. The launch is specialized for this exact shape.

[Previous · Double-buffer the LDS stage](../../07-double-buffered-lds/README.md) · [All branches](../../README.md) · [Measurements](../../results/dense-branches.md)
