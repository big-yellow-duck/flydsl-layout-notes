# 08 · Four waves for one row

**M = 1, N = K = 5120 on gfx1151.** A 16-row WMMA tile has only one useful row here. Give each of 32 lanes a
column and let four waves work on different parts of its reduction. There are
160 workgroups across N. Each produces 32 BF16 values.

### Trace column 7

Lane 7 of workgroup zero reads column 7 in all four waves. K contains 160
groups of 32 weights. At iteration zero the waves take groups 0, 1, 2 and 3.
At iteration one they take groups 4, 5, 6 and 7. Wave 2 therefore takes group
14 at iteration 3, covering K indices 448 through 479.

Each group supplies one scale and four packed words. Each word yields eight
BF16 values. Four `v_dot2_f32_bf16` instructions consume the eight pairs of
activation and weight values. Every lane in a wave reads the same A slice.
Wave zero keeps its FP32 sum in registers while the other three waves write
3 × 32 × 4 = 384 bytes to LDS. A barrier precedes the final sum and BF16 store.

### Exercise

Complete `_scale_group`. Use the wave number as the first group and advance
by the number of waves. Check that wave 3 ends at group 159 after 40 iterations.

### Run the example

[Practice](practice.py) · [Solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/small/08-packed-dots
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
