# 08 · Decode ahead of WMMA

**M = 256, N = K = 5120 on gfx1151.** A 256 × 128 output tile spans two waves along M and four along N.
The waves share A and B in LDS. Each workgroup covers 128 columns, giving
40 workgroups for this projection. The K loop has 80 stages of 64 weights.

### Trace the next stage

A B stage has 128 × 8 packed words. Across 256 lanes, each lane gets four
words. Lane 5 reads K8 positions 0, 2, 4 and 6 of channel 5. Lane 133 gets
positions 1, 3, 5 and 7. Each lane uses one scale for its first two words
and another for its last two.

Read `advance` in order. Fetch the next stage and decode its B words into
registers. Run the four K16 WMMA steps using the current LDS contents. Wait
for every wave to finish reading, then publish the decoded words. The final
iteration consumes the last stage without fetching another one.

A uses 256 × 72 × 2 bytes, including padding. B uses 128 × 64 × 2 bytes.
Together they take 52 KiB. Two such slots would exceed 64 KiB. The producer
permutes eight-element vectors in B and the WMMA reader uses the matching
`SwizzleType.get(3, 3, 3)` layout.

### Exercise

Complete `_b_offset` in BF16 elements. XOR the K8 position with the low
three bits of the channel. Channel 5, position 2 goes to vector 7 and
element offset 5 × 64 + 7 × 8 = 376. Why multiply by eight after the XOR?
All eight values in a vector must remain adjacent for a 16-byte copy.

### Run the example

[Practice](practice.py) · [Solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/large/08-prefetched-words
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
