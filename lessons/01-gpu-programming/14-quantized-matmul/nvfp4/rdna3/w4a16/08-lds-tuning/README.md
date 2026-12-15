# 08 · LDS tuning

How can a kernel use less shared memory, eliminate bank conflicts and still lose a race? Return to the [repacked WMMA kernel](../06-repacked-weights/README.md) and change where it stores each decoded tile in local data share (LDS). Keep the packed weights, math and WMMA fragment order fixed.

[Practice](practice.py) · [Solution](solution.py) · [Earlier B-only experiment](../05-lds-bank-conflicts/README.md)

## Run the experiment

From the repository root on a Radeon 8060S, run the solution first. Then fill the three TODOs in the practice file. Each file includes the repacker, kernel and launch code.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/08-lds-tuning
FLYDSL_GPU_ARCH=gfx1151 pixi run python "$lesson/solution.py"
FLYDSL_GPU_ARCH=gfx1151 pixi run python "$lesson/practice.py"
```

The fixture multiplies BF16 activations by repacked NVFP4 weights with **M = 256, N = 128, K = 1040**. The last 16 elements exercise a partial tile at every stage width. Two waves share a 32 × 64 output tile. Both A and B use LDS. Two buffers let the kernel publish the next tile while retaining the current one. The unroll factor is two.

## Follow one element through a stage

Read `_create_staging_views`, then `_slice_stage`. The A view has logical shape `(stages, M_tile, stage_k)` and the B view has `(stages, N_tile, stage_k)` after selecting a wave group. The stage stride covers every group in one slot. With one group, the stride in elements is simply `rows × pitch`.

```python
view = fx.slice(staging_view, (stage, None, None))
```

The slice selects the buffer. Any XOR then acts on offsets within that two-dimensional view. Both the producer and the WMMA reader address the same logical element. For B, `_b_word_view` computes the start of each decoded eight-element vector using the tile layout. Explicit 128-bit copies keep the eight BF16 elements together.

| Shared `lds_mode` | Stage K32 | Stage K64 | Stage K128 |
| --- | --- | --- | --- |
| `baseline` | Pitch 32 | Pitch 64 | Pitch 128 |
| `padding` | Pitch 40 | Pitch 72 | Pitch 136 |
| `swizzle` | Pitch 40 and permuted rows | Pitch 64 and XOR | Pitch 128 and XOR plus B lane remap |

The pitch counts BF16 elements. For K64 with padding, A occupies `2 × 32 × 72 × 2 = 9216` bytes and B occupies `2 × 64 × 72 × 2 = 18432` bytes. Together they use 27 KiB. Compact XOR brings the total to 24 KiB. This exercise loads palette entries directly without allocating an LDS palette.

## Practice the mapping

1. **A at K32.** Four lanes write one row. Split the logical row index into bits 0, 1, 2 and the remaining high bits. Exchange bits 0 and 2. The first eight logical rows should land at physical rows `0 4 2 6 1 5 3 7`. Return the nested row shape and strides in elements.
2. **B at K32.** Two lanes write one row with unpaired loads. Exchange bits 1 and 2 instead. The first eight rows become `0 1 4 5 2 3 6 7`. Both operands use the same mode, but the lane groups differ.
3. **Compact XOR.** A 16-byte chunk spans eight BF16 values. Leave the low three element bits untouched. XOR the low three row bits into the chunk index. Choose the shift in `fx.SwizzleType.get(3, 3, shift)` so the first row bit lands on bit 3. K64 starts its row bits at bit 6 and K128 at bit 7.

For example, K64 row 3, column 16 starts at chunk 2. The stored chunk is `2 ^ 3 = 1`, so the offset is `3 × 64 + 8 = 200` elements. In A slot 1 the address relative to the start of A is `2048 + 200 = 2248`. Repeating the same XOR recovers chunk 2.

K128 also changes which producer lane owns each B vector. Look for `b_lane` in the kernel. The global load and LDS store use the same remapped lane. Changing just one of them would associate the decoded word with the wrong logical coordinates.

## Compare the nine runs

Local Radeon 8060S (gfx1151), Python 3.12, PyTorch 2.13.0+rocm10.1.0 and FlyDSL 0.4.1. These measurements use the lesson's fixed tile. The production selector varies tile geometry and staging routes.

| Stage K | Mode | LDS (KiB) | VGPRs | Conflict ratio | Median (µs) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | baseline | 12 | 248 | 70.27% | 15.257 |
| 32 | padding | 15 | 248 | 21.43% | 13.005 |
| 32 | swizzle | 15 | 248 | 0% | **12.841** |
| 64 | baseline | 24 | 248 | 84.06% | 23.600 |
| 64 | padding | 27 | 248 | 0% | **13.994** |
| 64 | swizzle | 24 | 256 | 0% | 24.353 |
| 128 | baseline | 48 | 248 | 84.06% | 24.611 |
| 128 | padding | 51 | 256 | 15.38% | **15.349** |
| 128 | swizzle | 48 | 248 | 0% | 16.945 |

**K64 is the useful surprise.** Padding and XOR both eliminate measured bank conflicts. XOR saves 3 KiB, uses eight more VGPRs and takes 10.36 µs longer here. The counters alone cannot establish the cause. Compare the generated address instructions and register use before attributing the gap to occupancy. At K128 even the padded layout with residual conflicts wins.

The solution checks every output against an independent PyTorch decode and matmul. For each width it also requires bitwise agreement with the baseline. It compiles before graph capture, warms up, then alternates forward and reverse order for 16 timed rounds. Each sample uses synchronized wall time for 32 calls divided by 32. The same inputs are reused throughout.

### Collect counters separately

Run the following from the same shell with `lesson` set as above. This profiles three eager launches per mode in table order. In the counter CSV, take the second dispatch of each triple and calculate `100 × SQC_LDS_BANK_CONFLICT / SQC_LDS_IDX_ACTIVE`. Read LDS and VGPR use from `LDS_Block_Size` (bytes) and `VGPR_Count`. Keep the profiler disabled when measuring latency.

```bash
FLYDSL_GPU_ARCH=gfx1151 pixi run rocprofv3 -d /tmp/nvfp4-lds -f csv \
  --kernel-include-regex '.*nvfp4_wmma.*' \
  --pmc SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE SQ_INSTS_LDS \
  -- python - "$lesson/solution.py" <<'PY'
import runpy
import sys

s = runpy.run_path(sys.argv[1])
x, packed, scales, scale = s["_fixture"](256, 128, 1040, 8)
w = s["repack_nvfp4_weights"](packed, scales, scale)
out = x.new_empty((256, 128))
for width in (32, 64, 128):
    for mode in ("baseline", "padding", "swizzle"):
        cfg = s["NvFp4GemmConfig"](stage_k=width, lds_mode=mode)
        for _ in range(3):
            s["packed_wmma"](x, w.packed, w.scales, w.tables[0], out, cfg)
        s["torch"].cuda.synchronize()
PY
```

## Transfer the result to a selector

The [vLLM implementation](https://github.com/vllm-project/vllm/blob/ee4e49efb4bba4bc58af3eb46130e62040e3e842/vllm/model_executor/kernels/linear/nvfp4/rdna3/wmma.py) uses the same stage-local layout algebra. Its [RDNA 3.5 selector](https://github.com/vllm-project/vllm/blob/ee4e49efb4bba4bc58af3eb46130e62040e3e842/vllm/model_executor/kernels/linear/nvfp4/rdna3/selectors/rdna35.py) chooses modes by workload.

- On 15 large K64 cases with a 128 × 128 tile and one stage, compact XOR with unroll two matched padding with unroll four (1.001× geometric mean) while reducing LDS from 36 to 32 KiB. Both the layout and unroll changed.
- On 141 small-M K128 cases with B staged in LDS, compact XOR plus lane remapping beat padding in 120 cases (1.022× geometric mean). Eight-way split-K retained padding after slowdowns at N = 832 and K = 9472.

Try changing only `k_unroll` to three. With two buffers, the first slot of each loop iteration now alternates. Compare the same modes again. An equivalent address calculation can change the compiler's instruction scheduling even when the physical layout and bank-conflict ratio stay identical.

[Previous · Packed BF16 pair dots](../07-packed-dot-gemv/README.md) · [NVFP4 W4A16](../README.md)
