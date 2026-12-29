# Layout algebra: quick revision

| Concept | Remember | Tiny example |
| --- | --- | --- |
| Shape | Valid coordinate extents | `(3,4)` has 12 positions |
| Stride | Offset increment per axis, in elements | `(4,1)` means row +4, col +1 |
| Layout | Coordinate → offset | `(3,4):(4,1)` maps `(2,1)` to 9 |
| Scalar coordinate | Expand by shape, first mode fastest | For shape `(2,4)`, 5 means `(1,2)` |
| Nested mode | Keep hierarchy in the blueprint | `((2,2),3)` has rank 2, size 12 |
| Tensor view | Base pointer + layout | Same storage can have several views |
| Composition | B picks logical positions in A | `R(c) = A(B(c))` |
| Coverage | Application choice, not required for composition | B can select a subset of A |
| Coalesce | Preserve scalar-coordinate offset sequence | `(2,4):(1,2)` → `8:1` |
| Logical divide | Expose within-tile and tile-number modes | `16:1 / 4:1` → `(4,4):(1,4)` |
| Partial 1-D tile | Divide rounds up; predicate guards data accesses | `19:1 / 8:1` → `(8,3):(1,8)`; valid if index < 19 |
| Slice | Fix a coordinate; keep `None` modes | `(None,2)` selects tile 2 |

## Three calculations to remember

```text
offset = sum(coordinate_leaf * stride_leaf)
composition(A,B)(c) = A(B(c))
contiguous 1-D tiling: original_index = within + tile_size*tile_number
```

## Two-dimensional divide grouping

For original `(M,N)` tiled by `(TM,TN)`; `RM=M/TM`, `RN=N/TN` here:

| Divide | Result shape |
| --- | --- |
| Logical | `((TM,RM),(TN,RN))` |
| Zipped | `((TM,TN),(RM,RN))` |
| Tiled | `((TM,TN),RM,RN)` |
| Flat | `(TM,TN,RM,RN)` |

## Common confusions

- Shape says how many positions, not how storage is ordered.
- A scalar logical coordinate is not generally a memory offset.
- Coalescing preserves an ordered mapping, not just an offset set.
- Neither composition nor division physically copies values.
- Logical divide's nested pairs are not four top-level modes.
- A layout tiler and a tuple of per-mode tilers have different semantics.
- Valid layout arithmetic does not automatically guarantee bounds-safe GPU memory access.

For a refresh, recompute composition at `(2,1)` in [lesson 03](lessons/00-layout-algebra/03-composition/README.md), then the selected tile offset in [lesson 05](lessons/00-layout-algebra/05-logical-divide/README.md).

## Native API reminders

Inside a FlyDSL kernel, construct with `fx.make_layout(shape, stride)` and map with `fx.crd2idx(coord, layout)`. Use `fx.size(layout)` and `fx.cosize(layout)` for count and span, and `fx.get_scalar(...)` to store a scalar integer-tuple result.

To assign threads in first-mode-fastest order for a flat 2-D shape, use `fx.idx2crd(q, fx.make_ordered_layout(shape, (0,1)))`. `idx2crd` uses the supplied layout's strides; it is not a shape-only expansion when passed the data layout. Nested shapes need a matching nested order, as in lesson 02.

Run `pixi run lessons-check` for the lesson solutions and focused divide tutorials or `pixi run gpu-check` for additional mapping and sliced-view checks.

A thread layout maps coordinates to thread IDs; invert it with `fx.idx2crd(thread_id, thread_layout)`, then map that coordinate through the data layout. The launch can remain one-dimensional. With `make_ordered_layout`, order entries are speed ranks per axis (0 fastest), not explicit strides or an axis permutation list. Lesson 05 uses `(1,0,3,2)` for axes `(local_row,local_column,tile_row,tile_column)`.

## BF16 matmul reminders

For the [1024³ matmul series](lessons/01-gpu-programming/13-matmul/README.md), flat row-major element offsets are `A: row*K+inner`, `B: inner*N+column`, `C: row*N+column`. Widen BF16 loads before scalar FP32 arithmetic; round once when storing BF16 output.

### MXFP4 W4A16 weights

[Lesson 14.1](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/README.md) stores two E2M1 values per byte, with the even K position in the low nibble. The fused LUT kernel decodes B tiles to BF16 in LDS or directly in gfx11 WMMA registers. E8M0 uses `2^(b_scale_byte - 127)` for finite scales. Byte `255` supplies a NaN scale. For checkpoint weight `W[n,k]`, read `b_packed[n,k // 2]` with shift `4 * (k % 2)` and use `b_scales[n,k // 32]`. The unfused lesson uses the register LUT to decode checkpoint-style `W[N,K]` and passes the dense weights to `F.linear`. [Unfused dequantization and BF16 linear](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/02-dequant-matmul/README.md) · [Standalone 2D register lookup](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/03-register-lut/README.md) · [Eight-value register lookup](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/README.md)

For standalone scale reuse, lane `t` owns one aligned group of 32 K values, so it reads scale slot `t` within the tile once. Its four LUT words start at byte offsets `0, 4, 8, 12` within the lane's packed fragment. [One scale per lane](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/05-scale-reuse/README.md)

Split-nibble packing puts the first four codes of a word in the low nibbles and the next four in the high nibbles. For scale bytes 2–252, two byte tables provide scaled BF16 encodings. Put the nibble's sign in bit 7 of its BF16 high byte, then interleave the two byte planes. [Scaled BF16 LUT](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/06-scaled-bf16-lut/README.md)

For repeated MXFP4 forwards, group each channel’s packed K row into four-byte words, then store the words contiguously as `[K/8,N,4]` and the scales as `[K/32,N]`. The word for channel `n` at K position `k` starts at byte `((k//8)*N+n)*4`. [Repack MXFP4 weights once](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/06-repacked-weights/README.md)

The repacked W4A16 kernel selects each shared operand's slot with `relative_tile % lds_buffers`. A second slot removes the barrier before overwriting the current slot and doubles the padded LDS allocation. [Double-buffer the LDS stage](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/07-double-buffered-lds/README.md)

### MXFP4 W4A8 on RDNA 4

Each lane supplies eight E4M3FN values per operand for a 16×16×16 WMMA. Lanes 0 and 16 supply successive eight-position K slices for the same channel. Accumulation uses FP32 and the output uses BF16. [FP8 fragment example](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/03-fused-dequant-matmul/README.md)

For exact checkpoint weights, scale each K32 WMMA partial in FP32 (lessons 03–09), or fold group exponents into E5M2 and restore a common factor per output channel (lessons 10–12). [Lossless folded weights](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/10-folded-scales/README.md)

### NVFP4 weights and K16 scaling

[RDNA 4 NVFP4 decode](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/README.md) uses E4M3FN magnitude bytes `00 30 38 3c 40 44 48 4c`. Move the nibble sign to bit 7. For [scaled BF16](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/09-scaled-dequant/README.md), multiply each decoded value by the group scale and tensor multiplier before rounding. For [FP8 WMMA](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/10-fp8-wmma/README.md), start each K16 partial at zero and accumulate `partial * scale[n,g] * multiplier` in FP32.

For [W4A8](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/README.md), prepare weight and scale panels together with `weights = repack_nvfp4_weights(packed, scales, tensor_scale)`, then call `matmul_nvfp4_repacked(a, weights)`. Each lane supplies two 32-bit registers per FP8 operand and holds eight FP32 outputs per WMMA atom.

[Automatic weight loads](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/README.md#automatic-weight-loads) use 32 bits per register lane. For LDS, count `group_tile_n * (stage_k // 32)` pairs and `32 * waves_per_group_m * waves_per_group_n` threads. Use 128-bit loads on measured tiles with complete rounds and aligned N and K. Other LDS tiles use 64 bits.

For checkpoint rows `W[N,K]`, read the nibble of `packed[n, k // 2]` and the E4M3FN byte at `scales[n, k // 16]`. Apply the block scale before the FP32 tensor multiplier. A full group reads nine bytes of weights and scales and writes 32 bytes of BF16 output. [Standalone NVFP4 format](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format/README.md)

The unfused matmul contracts K through the transposed view of dense BF16 `W`. The fused matmul reuses one decoded scale across two LUT words and feeds the tile directly to WMMA. [NVFP4 W4A16 matmul](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/README.md)

For fused NVFP4 inference, checkpoint rows can use an eight-BF16 LDS pad or a padded row swizzle. Both RDNA 3 standalone panel decoders use split-nibble 4D panels covering 64 × 64 weights by default. Lesson 06 takes a runtime multiplier with `dequantize_repacked_weights(prepared, tensor_scale)`. Lesson 07 binds it during preparation and calls `dequantize_lookup(prepared)` with a 4 KiB table per dtype. [NVFP4 LDS staging](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/05-lds-bank-conflicts/README.md) · [NVFP4 repacked weights](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/06-repacked-weights/README.md) · [Repacked weights](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/06-repacked-weights/README.md) · [Dequant lookup](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/07-dequant-lookup/README.md)

On gfx1201, [packed FP8 dot GEMV](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/02-packed-dot-gemv/README.md) decodes eight packed bytes into four FP8 words. Chain four `llvm.amdgcn.dot4.f32.fp8.fp8` calls starting at FP32 zero. Multiply the partial by its K16 scale before adding to the running sum. Reduce across K lanes, then apply the tensor multiplier once.

For [RDNA 4 column scaling](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/04-column-scaling/README.md), compute one 16-column WMMA fragment for the current K16 group. Each lane updates `slot = col * slots_per_column + item` with an FP32 FMA using its channel scale. Reuse the partial registers for the next fragment. Apply the tensor scale once at the store.

For [double-buffered NVFP4 WMMA](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/05-double-buffered-lds/README.md), use `slot = i % lds_buffers` with K tile index `i` relative to the split. Keep staged A, decoded B and K16 scales in sync. Prefetch into registers and synchronize waves before reading the published slot. [Tune K32 and K64](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/06-tune-stages/README.md) with both slot counts.

### FP8 W8A16 with a K-independent scale

[expand_fp8(b)](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/01-half-bridge/solution.py) returns unscaled BF16 rows. [repack_fp8(b)](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/02-repack-panels/solution.py) moves byte `b[n,k]` to `packed[n//4,k//64,n%4,k%64]`. Use the [panel reader](experiments/fp8-w8a16-rdna3/format/README.md) for that layout.

For [ordinary E4M3FN](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/README.md), A is BF16 `[M,K]`, B is one byte per weight `[N,K]` and the FP32 multiplier is shared or indexed by N. A 128-bit copy carries eight A values or sixteen B codes. Expand B exactly into BF16, accumulate into FP32 and compute `C[m,n] = bf16(acc[m,n] * scale[n])`. A tensor scale uses index zero everywhere.

[Packed conversion](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/02-packed-decode/README.md) uses `fx.rocdl.perm_b32` to repair subnormals and interleave BF16 bytes. [Dispatch](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md) uses `fx.rocdl.fdot2_f32_bf16_` with wave shuffles for up to eight rows when K is a multiple of 1024. The WMMA paths can share B in LDS and sum four K parts within one block.

Each preset names the block dimensions, waves, K split, traversal and staging settings. One [`lds_mode`](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md#choose-one-lds-layout-for-a-and-b) sets the row layout for both A and decoded B. A single K16 thread/value layout maps one FP8 load to two BF16 LDS stores. `fx.make_tiled_copy_A` and `fx.make_tiled_copy_B` read those panels using WMMA ownership. `thread_mma.partition_C` identifies the channel for scaling and `fx.make_tiled_copy_C` writes the result. [Trace thread 4](assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/copies.svg).

### MXFP8 block scales

Both A and B use one E4M3FN code per byte. With `Q = ceil(K/32)`, A's scale tensor is `(M,Q)` and B's is `(Q,N)`. For K coordinate `k`, read `a_scales[m,k//32]` and `b_scales[k//32,n]`. Shifting E4M3 into FP16 fields gives the original value multiplied by `2⁻⁸`. In FP32, `ldexp(value, scale_byte - 119)` corrects the exponent bias and applies E8M0. Handle element and scale NaNs explicitly before storing BF16. [Vector MXFP8 decoder](lessons/01-gpu-programming/14-quantized-matmul/mxfp8/format/02-vector-dequant/README.md)

`fx.make_rmem_tensor(layout, fx.Float32)` allocates private accumulator slots; initialize them with `fill(0)`. Declare named `fx.Array` fields in an `@fx.struct` storage type, then use `lds = fx.SharedAllocator().allocate(SharedStorage).peek()` inside the kernel and `lds.a.view(layout)` to create a workgroup LDS view (see [matmul lesson 03](lessons/01-gpu-programming/13-matmul/03-shared-memory/README.md#2-declare-shared-storage-and-create-row-major-lds-views)). Use `fx.gpu.barrier()` both after cooperative staging and before overwriting a tile still in use.

On the series' gfx11 wave32 targets, `fx.rocdl.WMMA(16,16,16,fx.BFloat16,fx.Float32)` describes one matrix operation; `fx.make_mma_atom`, `fx.make_tiled_mma`, and `fx.make_tiled_copy_A/B/C` derive its fragments and copies. MMA B uses logical `(N,K)`: row-major physical `(K,N)` storage has operand strides `(1,N)`. This is a view, not a transpose allocation. See [stage 05](lessons/01-gpu-programming/13-matmul/05-matrix-instructions/README.md) for the target-specific lane convention. Its A/B/C plans use full block thread IDs (wave group plus lane), `partition_S` for operand LDS views, `retile` for MMA register fragments, and `partition_D` for the output block view; generic `make_tiled_copy` still handles global-to-LDS staging.

Native matmul windows follow `*_global_view -> *_tiled_view -> *_block_view -> *_thread_view`. With `flat_divide`, two-dimensional tiles expose `(local_row,local_col,tile_row,tile_col)`. A `(4,1)` tiler over the `(16,16)` output block yields shape `(4,1,4,16)`; slicing the last two modes selects four output rows for one thread. The resulting `(4,1)` view has row stride 1024 and a canonical singleton-column stride of 0. Stages 00–02 use full-K input windows; stages 03–04 tile K by 16 before staging into LDS.

Stage 01 packs B as `b_gpu.t().contiguous().t()` before launching, preserving logical shape `(K,N)` and values with physical strides `(1,K)`. Its native B global view must use those same strides. Both a row of row-major A and a column of column-major B then have K stride 1. This per-thread property does not establish coalescing across lanes; the per-layout GPU PyTorch baselines use identical packed inputs and exclude packing time. Stages 00/02/03/04 continue to expect row-major B.

### Vectorized BF16 matmul staging

[Matmul stage 04](lessons/01-gpu-programming/13-matmul/04-vectorized-copy/README.md) combines `make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)` with a thread/value copy plan. Eight adjacent BF16 elements occupy 128 bits. Use `get_slice(tid)`, `partition_S(global_block_view)`, and `partition_D(lds_view)`, then copy through `make_fragment_like` storage. Keep aligned chunk boundaries and a barrier before shared reads and before LDS reuse. Copy ownership is separate from the 4×4 compute ownership.

Stage 04 keeps both operands row-major in LDS and uses 128-bit global loads and LDS staging stores. Compute fragments reuse four A rows and four B columns: A has strided reads; B's contiguous four-BF16 group uses `UniversalCopy64b`. Bank conflicts depend on the wave's instruction access pattern; instruction width and count also matter.

Stage 05 uses `make_layout((2,2,1), (1,2,0))` for four wave32 groups and a natural MMA footprint of 32×32×16. With `BLOCK_M = BLOCK_N = BLOCK_K = 64` and 128 threads, an explicit inner loop processes four 16-wide K slices per LDS stage. The staged K extent and the MMA atom K extent are separate.

### Measured LDS layouts

[Stage 06](lessons/01-gpu-programming/13-matmul/06-lds-swizzle/README.md) composes `fx.static(fx.SwizzleType.get(3,3,3))` with a packed layout using `fx.make_composed_layout(swizzle, 0, base)`. It maps element offsets as `e ^ ((e & 0x1c0) >> 3)`, preserving aligned eight-BF16 chunks. Stage with the composed LDS destination and retain it for MMA source partitioning. Compare padded `(64,64):(72,1)` A storage as a separate variant with an enlarged allocation. Collect raw LDS conflict counters and inspect load widths: the tested swizzle reduced conflicts but scalarized A loads; aligned padding preserved vector loads and gave the better host-timed result. A conflict reduction is not automatically a speedup.

### Interleaved global loads and WMMA

[Stage 07](lessons/01-gpu-programming/13-matmul/07-interleaved-loads/README.md) stages tile 0, then prefetches global tile `t+1` into private staging registers while MMA uses LDS tile `t`. Finish current readers with a block barrier before overwriting LDS, and barrier again after publishing future values. Drain the final tile without fetching a nonexistent successor. The 16-stage workload uses 15 steady-state iterations; a one-stage workload uses zero. Inspect generated global loads, WMMA, VMEM waits, and LDS stores before claiming a useful schedule. The captured gfx1151 VMEM wait follows all sixteen main-loop WMMA instructions; LDS stays at 17408 bytes while profiler-reported VGPR use rises from 200 to 208. Instruction order permits overlap but does not measure overlapped cycles.

### Block and register reuse tuning

[Stage 07a](lessons/01-gpu-programming/13-matmul/07a-buffer-access/README.md) keeps the 64×64×64 prefetch tile and shared staging plan while introducing `fx.rocdl.make_buffer_tensor`, `BufferCopy128b` for global loads, and `BufferCopy16b` for output. Ordinary LDS pointers retain universal-copy atoms.

[Stage 07b](lessons/01-gpu-programming/13-matmul/07b-operand-staging/README.md) then derives A's staging thread shape from `(threads//(BK//8), BK//8)` and B's from `(threads//(BN//8), BN//8)`, each with `(1,8)` values. Both are `(16,8)` at BK=BN=64. These are separate ownership plans, not a different execution schedule for A and B. Buffer resources, staging ownership, and LDS physical layouts serve separate roles.

[Stage 08](lessons/01-gpu-programming/13-matmul/08-parameter-tuning/README.md) derives `32*WM*WN` threads and `8*(BM//(16*WM))*(BN//(16*WN))` FP32 accumulators per thread. Enlarging M/N repeats the instruction's ownership across a bigger output view; the WMMA atom stays 16×16×16. Derive A and B staging plans from their distinct contiguous extents K and N. Keep one LDS tile per operand, with a reader barrier before overwriting it and a ready barrier after publication. Stage 32 K values in LDS but consume 16-wide operand fragments to control their live storage. Use `fx.rocdl.make_buffer_tensor` with `BufferCopy128b` for native global loads and `BufferCopy16b` for BF16 output; keep LDS copies on ordinary pointers. Group nearby output blocks along M to reuse B bands. The selected 128×128×32, 1×4-wave tile passed all 18 fresh direct-launch rounds against GPU PyTorch and met graph parity on gfx1151. Select parameters on training inputs, lock them, and retain every held-out paired result, including failures.

[Stage 07c](lessons/01-gpu-programming/13-matmul/07c-grouped-traversal/README.md) launches `(tiles_m*tiles_n,1,1)` and uses `flat_block_id=fx.block_idx.x` for grouped block selection with a native layout. Set `g=min(2,tiles_m)` and `block_tile_order=fx.make_layout((g,tiles_n,tiles_m//g),(tiles_n,1,g*tiles_n))`. Then `fx.crd2idx(flat_block_id,block_tile_order)` gives a row-major output-tile offset, and `fx.idx2crd` with `(tiles_m,tiles_n):(tiles_n,1)` recovers the tile row/column. IDs 0 and 1 read the same B band. Each block retains its own LDS, K reduction, and prefetch pipeline. Complete two-row groups or a one-row grid are supported; larger odd row counts need additional handling.

Stage 08 selects locked configurations with `CONFIGS_BY_SHAPE[(M,N,K)]`: the 1024³ workload uses `traversal_group_m=8`; `(1024,4096,2048)` uses `traversal_group_m=2`. Both use 128×128×32 tiles and 1×4 waves. Run its solution with `--shape 1024 4096 2048`, or pass the same shape to `tune.py` for a separate search/verification. The standard series benchmark stays 1024³.


[Stage 09](lessons/01-gpu-programming/13-matmul/09-split-k/README.md) adds `Config.split_k` in `(1,2,4)`. A 1D grid has `tiles_m*tiles_n*split_k` blocks; native layout algebra decodes an output tile ID and split ID. Each block computes `K/split_k` values using the same single-stage prefetch pipeline. For split counts above one, each thread stores disjoint FP32 partials, then uses `fx.atomic_add(..., ordering=fx.AtomicOrdering.AcqRel, syncscope=fx.rocdl.SyncScope.Agent)`. The peer receiving `split_k-1` reduces its corresponding fragments and writes BF16 output, then resets the counter. One kernel includes the reduction and reset. Initialize workspace once and serialize its reuse on one stream; overlapping calls need separate workspaces.


[Stage 10](lessons/01-gpu-programming/13-matmul/10-wave-local-tiles/README.md) uses `GROUP_TILE_M/N` for one compute group's output and `STAGE_K` for the staged K extent. The physical block covers `BLOCK_M=GROUP_TILE_M*WAVE_GROUPS_M` rows and `BLOCK_N=GROUP_TILE_N*WAVE_GROUPS_N` columns. A/B/C views select the whole block, divide it into group tiles, then slice `(group_row,group_col)` before applying thread ownership. Separate layouts decode the physical block's `(row_in_group,split_id,block_col,m_group_id)` and the group's `(group_row,group_col)` coordinates. Copy/MMA plans use `thread_id_in_wave_group`; LDS views already carry the group base. `traversal_group_m` orders physical block rows, and all groups within a block use the same K split. Stages 10a–12 narrow handoffs to subgroup scope for independent one-wave tiles. The host fields `group_tile_m`, `group_tile_n`, and `stage_k` supply the group tile and stage dimensions.

[Stage 10a](lessons/01-gpu-programming/13-matmul/10a-synchronization-scope/README.md) uses `fx.barrier(address_spaces=ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")]), scope=barrier_scope)`. The address space selects LDS ordering; execution scope selects participating threads. Independent single-wave groups can use `gpu.BarrierScope.Subgroup`; cooperating multiwave tiles keep workgroup scope. Global split-K publication retains agent-scope acquire/release atomics.

[Stage 10b](lessons/01-gpu-programming/13-matmul/10b-cache-policy/README.md) constructs `fx.make_copy_atom(fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.BFloat16)`. Policies 0 and 2 retain identical addresses and ownership; 2 emits SLC on the measured gfx11 target. Hardware manages cache contents; LDS remains explicitly allocated shared storage. One 128-bit transfer is eight BF16 values, while the wide tile's B staging fragment contains 32 BF16 values per thread.

[Stage 10c](lessons/01-gpu-programming/13-matmul/10c-k-unrolling/README.md) groups `tiles_per_split-1` steady steps into a rolled full-group loop containing `fx.range_constexpr(K_UNROLL)`, then handles the remainder and drains once. It reuses one logical next-tile fragment. Physical VGPR allocation can change with compiler scheduling; multiplying copy width by unroll does not predict it.

[Stage 11](lessons/01-gpu-programming/13-matmul/11-lds-buffer-stages/README.md) selects the LDS slot with `relative_tile % lds_buffer_stages`. Add `slot * slot_stride` in elements to the selected group's LDS view while retaining its layout. Each slot holds all groups' tiles. With two slots the publish barrier also protects reuse of the previous slot. Operands staged directly in registers use no LDS slots.

[Stage 12](lessons/01-gpu-programming/13-matmul/12-operand-paths/README.md) can bypass A LDS staging with `fx.make_tiled_copy_A(fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache), fx.BFloat16), mma).get_slice(thread_id_in_wave_group)`. Partition the selected group's global A view with `partition_S`, and retile its destination WMMA fragment. Keep current and next A fragments private; select K=16 register slices for computation. B can retain a different cooperative global/LDS copy plan. Compare `left_in_registers=True/False` per shape: avoiding LDS can increase repeated global requests and register pressure. L0/L1/L2 remain hardware managed; the cache modifier supplies an instruction policy hint.

[Stage 13](lessons/01-gpu-programming/13-matmul/13-edge-safety/README.md) divides exact-shaped matrix views and matching `fx.make_identity_layout((rows,columns))` coordinate views. Partition both with the same copy plan. For an atom moving `width` adjacent BF16 values, predicate `(row < rows) & (column + width <= columns)`; also require a real K stage for empty split-K work. Initialize masked input fragments to zero before every load; a false `fx.copy(..., pred=predicate)` load preserves its destination. Use one boolean per atom, with leading predicate mode `(1,values//width)`. Use 128-bit A/B global loads, automatically narrowed to a width dividing the actual row extent (1/2/4/8 BF16), rebuild the global copy plan with that atom, and retile its staging destination. C uses scalar predicates. Byte-buffer bounds alone cannot reject a column that aliases the next row. LDS publication stays 128-bit and MMA operand copies stay 16-bit. Always predicate the copies. The lesson fixes these choices because width tuning selected 128 bits and full-tile branching did not consistently improve the vector workloads; the README links the retained studies.

[Stage 14](lessons/01-gpu-programming/13-matmul/14-targeted-guards/README.md) uses exact byte bounds for extra M rows and B’s extra K rows. Mask A’s K columns only on the last partial stage and C’s N columns only on incomplete output groups. Check `tile_k < REAL_K_STAGES` before slicing either input when split-K schedules empty slots.

[Stage 15](lessons/01-gpu-programming/13-matmul/15-edge-load-widths/README.md) uses a 128-bit atom for full groups of eight BF16 elements, then selects 64/32/16-bit atoms from the remainder. Match the narrow plans to the same lane ownership and restrict each atom to its own interval. B uses the guarded suffix near the end of the physical buffer.

In [BF16 matmul stage 16](lessons/01-gpu-programming/13-matmul/16-right-register-staging/README.md), `right_in_registers=True` gathers one B column per WMMA lane with bounded 16-bit loads. Each lane keeps the K values in a fragment shaped by `thread_mma.make_fragment_B`.

[Stage 17](lessons/01-gpu-programming/13-matmul/17-native-transposed-b/README.md) passes a contiguous checkpoint weight to the kernel as `(N,K)` with strides `(K,1)`. For `C = A @ W.T`, divide W by `(BN,BK)` and select `(None,None,block,step)`. LDS padding changes only the local pitch.

[Stage 18](lessons/01-gpu-programming/13-matmul/18-wave-dot/README.md) loads eight BF16 elements per lane with `BufferCopy128b`, reinterprets the bits as four pairs, and accumulates with `fx.rocdl.fdot2_f32_bf16_`. Use `fx.gpu.shuffle_xor(total, mask, 32)` for power-of-two masks below the lane group size. Only lane zero in each group stores.

[Wave specialization and semaphore handoffs](experiments/wave-specialization/README.md) remain archived research. The main path retains all-wave prefetch; [12 explains the measured choice](lessons/01-gpu-programming/13-matmul/12-operand-paths/README.md#why-the-course-keeps-prefetch).

### Routed expert tiles

[BF16 MoE](lessons/01-gpu-programming/15-bf16-moe/README.md) uses the same tiled-copy plan to partition the LDS destination and its identity coordinate view. The coordinate selects a worklist row and K position. Look up the original route ID to find the token row to gather, then use `flat_divide` and `slice` to select the K chunk. B's expert view keeps its physical row stride when split into gate and up views. In [decode](lessons/01-gpu-programming/15-bf16-moe/03-decode/README.md), adjacent lanes share a dot. For four K lanes, use `fx.shuffle_xor(value, distance, 32)` at distances 1 and 2 and let K lane zero store the sum.

For direct GEMV, decode a thread with `idx2crd` on the `(wave, K lane, column)` layout. With four K lanes and eight columns per wave, `fx.shuffle_xor` with offsets 8 and 16 joins the four partial dots while preserving each lane's column.

In [route ranks](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/README.md), `mbcnt_lo` counts matches below the current wave32 lane. Add the number of matches from earlier steps. With `R` rows per batch and `S` stripes, rank `q` goes to stripe `q // R % S` at local row `q // (R * S) * R + q % R`.

[Workgroup scheduling](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/README.md) gives expert `e` exactly `ceil(count[e] / rows)` batches. A prefix sum gives each expert its first task. Worker `w` processes `w, w + stride, …` while the task number is below the live total. Keep the whole workgroup on the same task until its down projection finishes.

[Tile dispatch](lessons/01-gpu-programming/15-bf16-moe/prefil/medium/01-tile-dispatch/README.md) assigns short row tiles to fused workgroups. Every wave in a workgroup resolves the same task ID and advances by the grid size. With `SPACING = 16`, only `task % 16 == 0` can own a record. Apply the complementary row test after the grouped tile permutation.

[Valid routes](lessons/01-gpu-programming/15-bf16-moe/prefil/05-valid-routes/README.md) uses `tile_count[1] == T * TOP_K` to prove that every contribution row was written. The first entry counts row tiles and cannot establish this property.

In [prefill](lessons/01-gpu-programming/15-bf16-moe/prefil/README.md), `fx.make_layout((ROW_WAVES, BN // 16, 1), (1, ROW_WAVES, 0))` assigns consecutive wave IDs down the row dimension. Store weighted down results as BF16, widen each contribution to FP32 for summation and round the final token row once. [Sorted weights](lessons/01-gpu-programming/15-bf16-moe/prefil/04-sorted-weights/README.md) copies each FP32 coefficient to the same position as its route ID. Down reads both arrays at `start + row` and stores the contribution at the original route number.

### NVFP4 routed projections

[NVFP4 expert palettes](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/08-expert-palettes/README.md) use `palette[expert, scale_byte, :]` for the 16-byte memory load. In registers, `codes & 0x07070707` selects the low and high bytes of four BF16 values. XOR the high bytes with `(codes << 4) & 0x80808080` to apply the FP4 signs.

[Expert decoding](lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/README.md) takes a byte at `(e, n, k // 2)`, shifts by `4 * (k % 2)` and uses the scale at `(e, n, k // 16)`. Widen the expert coordinate before slicing. Write by route ID. A [route palette](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/06-route-palettes/README.md) stores 256 rows × 8 magnitudes × 2 bytes = 4 KiB for each route.

For [W4A16 MoE on RDNA 3](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/README.md), let `r = token × S + slot`. Route `r` selects expert `e`. Reconstruct each BF16 weight in register from the appropriate nibble, its K16 scale and the expert's FP32 multiplier. Gate and up use rows `j` and `I + j` of the same expert.

- A sorted row `p` holds route `r = sorted_ids[p]`. Read `x[r // S]`, write `activated[p]`, then scatter down to `parts[r]` with the router coefficient applied once. Keep duplicate slots separate.
- Count rows and tiles separately. One expert with 21 routes needs six four-row gate/up tiles and two sixteen-row down tiles. Both lists address the same compact activation.
- At K = 256 a four-lane dot group covers 64 values per lane. For WMMA, lanes `l` and `l XOR 16` can exchange packed windows before decoding into duplicated operands.
- Include scheduling, scale preparation, both projections, activation, weighting and reduction in the [captured graph](experiments/nvfp4-moe-rdna3/README.md).

[Tuned dispatch](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/12-tuned-dispatch/README.md) preserves the six schedules. In MEDIUM, each descriptor holds up to 48 rows. A wave uses `ceil(live / 16)` WMMA row bands. For LONG, compare `T × S` to `128 × E` once before capture. At or below the threshold, stage 128 gate rows in four 32-row groups. Above it, stage 96 in two 48-row groups. Size scratch with the same lesson’s `_workspace_spec`.

### MoE graph selection

Both [BF16](lessons/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/solution.py) and [NVFP4](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py) accept an optional `config=` member from their own `Config` enum. Omit it to use `select_config(T,H,E,I,S)`. Use `_workspace_spec((T,H,E,I,S), config)` with the same preset for preallocation. Count tokens before expanding slots.

| At `H=2048, E=256, I=512, S=8` | Inclusive upper bounds in tokens |
| --- | --- |
| [BF16](lessons/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/README.md) | `COUNTED` 128, `MIXED` 512, `SORTED` 1,023, then `VALID`. |
| [NVFP4 W4A16](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md) | `DIRECT` 3, `STRIPS` 12, `BATCHED` 128, `MIXED` 512, `MEDIUM` 1,536, then `LONG`. |

Within a captured `MIXED` graph, BF16 fuses tiles with at most 16 live rows. NVFP4 uses gate/up dots for experts with at most four rows. [One changed ID](experiments/moe-integrated-dispatch/README.md) can flip either decision.

### Attention decode

| Operation | Coordinate or reduction to track |
| --- | --- |
| Gated DeltaNet | A value row of `(slot, value_head, V, K)` keeps its K channels through decay, `state @ k`, the rank-one correction, and `state @ q`. |
| Paged K/V | Logical token `t` reads `table[request, t // page_size]` at row `t % page_size`. |
| Online softmax | For a new maximum `m`, multiply the old denominator and numerator by `exp2(old_m - m)`. |
| Split-KV | Keep each split's maximum, denominator, and numerator. Rescale them to a common maximum before summing. |
| Inkling local attention | The distance `query_position - key_position` chooses a projection column. The sink adds a logit paired with a zero value vector. |

[Attention examples](lessons/01-gpu-programming/16-attention/README.md)

For the RDNA 4 W4A8 prefetch pipeline, `lds_buffers=2` alternates the slot for every shared operand using the K tile index within the split. Keep the publication barrier and omit the overwrite barrier between tiles. [Double-buffered LDS](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/13-double-buffered-lds/README.md)

For [RDNA 4 NVFP4 LDS tuning](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/08-lds-tuning/README.md), use `lds_mode="swizzle"` to keep each FP8 K8 contiguous. Compose `fx.SwizzleType.get(bits, 3, 4)` with the slot-local layout before partitioning producer and WMMA copies. Use three bits for K64 and four for K128. K32 uses padded row permutations. Compare against `padding` and test `lanes` for paired K64 producers.
