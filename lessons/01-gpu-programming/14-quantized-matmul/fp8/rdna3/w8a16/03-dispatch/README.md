# 03 · Choose how waves share a projection

[Lesson 02](../02-packed-decode/README.md) gives each wave a 16 × 16 output tile. That leaves many rows unused during decode and repeats the FP8 conversion for every 16 rows during prefill. This lesson changes who loads a vector, who consumes it and who writes the result. The input remains a BF16 matrix A and an E4M3FN checkpoint matrix B in `[N,K]` order.

## Read the launch from the tile

The caller supplies `matmul_fp8(a, b, scales, out=c)`. In the [solution](solution.py), `_select_tile` picks a complete `Config` from M, N and K. Each preset names every setting. For the first exercise, `(M, N, K) = (17, 64, 64)` selects

```python
_SHORT = Config(
    name="short",
    block_m=32,
    block_n=16,
    stage_k=64,
    waves_m=1,
    waves_n=1,
    split_k=1,
    group_m=1,
    lds_buffer_stages=2,
    lds_mode="padding",
    overlap=False,
    stagger_k=0,
    dot=False,
)
```

One wave owns a 32 × 16 tile of C. The preset alternates between two padded LDS slots when K spans several panels. Here K = 64 fits in the first slot. Four blocks cover the 64 channels. Following [matmul lesson 16](../../../../../13-matmul/16-right-register-staging/README.md), `_compile_tile` passes each field by name to the JIT bridge. For example, `BLOCK_M=config.block_m` and `LDS_MODE=config.lds_mode` are compile-time arguments.

```python
THREADS_PER_SPLIT = WAVE_SIZE * WAVES_M * WAVES_N
THREADS_PER_BLOCK = THREADS_PER_SPLIT * SPLIT_K
grid = (n // BLOCK_N * GROUP_M, fx.ceildiv(m, BLOCK_M * GROUP_M), 1)
block = (THREADS_PER_BLOCK, 1, 1)
```

Here `grid = (4, 1, 1)` and `block = (32, 1, 1)`. The bridge passes the copy and WMMA settings to the kernel as explicit `fx.Constexpr` arguments. N, K and the scale count come from the static tensor shapes. Only A and C have a dynamic row extent. The compiled call is `fn(a, b, scales, c, stream)`. Reusing the same tile at M = 18 reuses the compiled code.

<details><summary>Which arguments reach the GPU?</summary>

The stream selects the launch queue. The host chooses the tile before compilation. The [ISA checker](../inspect_isa.py) verifies this 44-byte kernel argument layout for every dispatcher specialization on gfx1100 and gfx1151.

| Byte offset | Size in bytes | Value |
| ---: | ---: | --- |
| 0 | 8 | A pointer |
| 8 | 4 | Live row count of A |
| 12 | 4 | Alignment padding |
| 16 | 8 | B pointer |
| 24 | 8 | Scale pointer |
| 32 | 8 | C pointer |
| 40 | 4 | Live row count of C |

Both row counts come from tensor views. The wrapper checks their equality. The caller never supplies a schedule ID, wave count or a separate set of matrix dimensions.

</details>

## Follow a vector from global memory to C

The [BF16 matmul lesson](../../../../../13-matmul/05-matrix-instructions/README.md) separates staging copies from WMMA operand copies. Here the checkpoint already stores one contiguous K row per output channel. We can tile A and B along the same K axis without transposing B.

```python
a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))
b_block_tiles = fx.flat_divide(b_global_view, (BLOCK_N, STAGE_K))
c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
```

`fx.slice` selects the block and panel while preserving the global strides. The copy atom specifies one instruction's width and type. The thread and value layouts specify which elements each thread moves. A 128-bit load holds eight BF16 activations or sixteen FP8 weights.

| Operand | Thread layout | Values per thread per copy | Copy tile | Repeats in the panel |
| --- | --- | --- | --- | --- |
| A | 4 × 8 | 1 × 8 BF16 | 4 × 64 | 8 along M |
| B | 8 × 4 | 1 × 16 FP8 | 8 × 64 | 2 along N |

For B, the K coordinate varies fastest. Here `THREADS_PER_SPLIT = 32`, so all 32 threads own distinct B vectors. One layout maps the 32 threads to the input bytes and to their decoded positions in workgroup memory (LDS).

```python
b_gmem_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
lds_store = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

B_COPY_THREADS = min(THREADS_PER_SPLIT, BLOCK_N * STAGE_K // 16)
b_thread = thread % B_COPY_THREADS
b_staging_thread_layout = fx.make_ordered_layout(
    (B_COPY_THREADS // (STAGE_K // 16), STAGE_K // 16), (1, 0)
)
b_staging_value_layout = fx.make_ordered_layout((1, 16), (1, 0))
b_staging_copy_tile, b_staging_copy_tv = fx.make_layout_tv(
    b_staging_thread_layout, b_staging_value_layout
)
b_global_copy_plan = fx.make_tiled_copy(
    b_gmem_load, b_staging_copy_tv, b_staging_copy_tile
)
b_global_thread_copy = b_global_copy_plan.get_slice(b_thread)
b_staging_copy_plan = fx.make_tiled_copy(
    lds_store, b_staging_copy_tv, b_staging_copy_tile
)
b_thread_staging_copy = b_staging_copy_plan.get_slice(b_thread)
```

`partition_S` selects the source bytes and `partition_D` selects the LDS destination. A keeps its element type, so the global copy can `retile` its staging fragment. B needs separate byte and BF16 fragments. A model tile supplies the static shape for the register allocation. The live block and panel select the data at each step.

```python
b_block_model = fx.slice(b_block_tiles, (None, None, 0, 0))
b_thread_model = b_global_thread_copy.partition_S(b_block_model)
b_code_fragment = fx.make_fragment_like(b_thread_model)
b_lds_destination = b_thread_staging_copy.partition_D(b_lds_view)
b_staging_fragment = fx.make_fragment_like(b_lds_destination)

# Inside load_stage
b_block_view = fx.slice(b_block_tiles, (None, None, block_col, panel))
b_global_source = b_global_thread_copy.partition_S(b_block_view)
fx.copy(b_gmem_load, b_global_source, b_code_fragment)
```

`decode_half` expands eight codes at a time into `b_staging_fragment`. Each K16 load becomes two 128-bit LDS stores.

![Thread 4 loads different K ranges from A and B. Lanes 1 and 17 consume its decoded B vector.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/copies.svg)

Follow block `(0, 0)` of the first exercise. The scale is 0.5. Each matrix has strides `(64, 1)` in its own elements.

1. Thread 0 loads `A[0, 0:8]` beginning with 2 and −1. Thread 4 loads `A[0, 32:40]` and `B[1, 0:16]`. The B bytes begin at offset 64 with `3C C0`. Its next B vector belongs to row 9.
2. Thread 4 decodes 1.5 and −2 into the first two BF16 slots of B row 1. Each LDS row reserves 64 values and eight padding slots, so that row starts at element 72.
3. After the barrier, `fx.make_tiled_copy_A` and `fx.make_tiled_copy_B` use the tiled MMA's ownership. Each copy partitions a K16 slice and writes a retiled WMMA fragment. Lanes 1 and 17 both read B row 1. Each K16 step issues two [BF16 WMMA operations](https://gpuopen.com/learn/wmma_on_rdna3/), one per 16-row subtile. Buffer bounds protect the missing rows in the second subtile.
4. The first K16 contributes `2 × 1.5 + (−1) × (−2) = 5` to `C[0, 1]`. The other three steps contribute zero. Lane 1 scales the sum by 0.5 and stores **2.5** at BF16 offset 1.

The thread that decodes B can differ from the lane that uses it. The WMMA copy plan selects the consumer. For this example, each iteration takes a 16 × 16 slice named `b_step` from the decoded B panel.

```python
b_lds2reg_copy_plan = fx.make_tiled_copy_B(lds_load, mma)
b_lds2reg_thread_copy = b_lds2reg_copy_plan.get_slice(thread)
b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

# Inside the K16 loop
b_r_source = b_lds2reg_thread_copy.partition_S(b_step)
fx.copy(lds_load, b_r_source, b_r_destination)
```

For per-channel scales, `thread_mma.partition_C` applied to the identity layout reveals the first channel owned by this lane. This view produces coordinates only, without reading C. The accumulator shape gives the number of channel repeats. The final copy follows the same WMMA layout.

```python
c_store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
c_store_copy_plan = fx.make_tiled_copy_C(c_store, mma)
c_store_thread_copy = c_store_copy_plan.get_slice(thread)
c_register_source = c_store_thread_copy.retile(c_registers)
c_global_destination = c_store_thread_copy.partition_D(c_block_view)
fx.copy(c_store, c_register_source, c_global_destination)
```

## Split K inside one block

![One wave walks four K16 steps. Four waves each walk two K128 panels.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/ownership.svg)

The second fixture, `(32, 256, 1024)`, selects `split32`. A block still owns 32 rows and 16 columns. The grid is `(16, 1, 1)`. Its 128 threads form four waves, each with a private pair of LDS panels. Each wave uses the same 32 local thread numbers for its copy plans.

```python
split_id = fx.thread_idx.x // THREADS_PER_SPLIT
thread = fx.thread_idx.x % THREADS_PER_SPLIT
panel = stage * SPLIT_K + split_id
```

Here `THREADS_PER_SPLIT = 32` and `SPLIT_K = 4`. Thread 32 starts part 1. Its panels are 1 and 5, covering K positions 128–255 and 640–767. Together the four parts visit all eight panels exactly once.

Each lane owns `32 × 16 / 32 = 16` FP32 accumulator entries. The exchange copy places these entries in register order in an LDS view shaped `(4, 32, 16)` for part, local thread and value. The view `part_view` selects one part. The thread slice of the exchange plan gives a destination for exactly one lane. The source view keeps the lane’s FP32 registers in their original order.

```python
part_thread_copy = part_copy_plan.get_slice(thread)
part_view = fx.slice(partials, (split_id, None, None))
part_destination = part_thread_copy.partition_D(part_view)
# Preserve register order across all M repeats of this lane's fragment.
part_source = fx.make_view(fx.get_iter(c_accum), part_destination.layout)
fx.copy(exchange, part_source, part_destination)
```

After a barrier, part 0 reads the other three matching rows, reduces them and applies the scale once. The operand panels use 49,152 bytes and the partial sums use 8,192 bytes. All work fits in one launch.

![LDS vector positions for row 1 and block order for two row tiles](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/layouts.svg)

### Choose one LDS layout for A and B

As in [NVFP4 LDS tuning](../../../../nvfp4/rdna3/w4a16/08-lds-tuning/README.md), `_create_staging_views` uses one `LDS_MODE` for A and decoded B. Both panels have contiguous BF16 values along K. A has `BLOCK_M` rows and B has `BLOCK_N` rows. The row pitch is measured in BF16 elements.

| `lds_mode` | Pitch | Address of row 1, K = 0 at stage K128 |
| --- | --- | --- |
| `"baseline"` | `STAGE_K` | 128, a plain row used in the layout check |
| `"padding"` | `STAGE_K + 8` | 136, after eight padding elements |
| `"swizzle"` | `STAGE_K` | 136, after moving the first vector to slot 1 |
| `"none"` | — | Dot waves keep both inputs in registers |

The top half of the diagram shows the swizzle. After selecting the split and slot, a composed layout applies `p XOR (row & 7)` to logical K8 vector `p`. The first vector in row 1 starts at `1 × 128 + 1 × 8 = 136`. The next starts at 128, while padding places it at 144. The low three element bits stay fixed. Producers and consumers partition the same view. [The GPU check](../verify.py) compares all three WMMA layouts on a K64 two-slot block and a K128 split-K block.

## Choose the work per wave

These are the paths for the [measured projections](../results/README.md). The first two columns describe the inputs. Tile sizes are block M × block N × stage K. The wave counts include all K parts.

| M | Projection | Schedule | Tile | Waves | Ownership |
| --- | --- | --- | --- | ---: | --- |
| 1–4 or 5–8 | All | `dot4` or `dot8` | 4 or 8 × 4 × 512 | 4 | One column per wave |
| 9–16 | All | `split16` | 16 × 16 × 128 | 4 | One K part per wave |
| 17–32 | Output | `split32` | 32 × 16 × 128 | 4 | One K part per wave |
| 17–32 | QKV, QKVZ | `pair` | 32 × 16 × 128 | 2 | Two row subtiles share B |
| 33–64 | Output | `split64` | 64 × 16 × 64 | 4 | One K part per wave |
| 33–64 | QKV, QKVZ | `batch` | 64 × 128 × 128 | 4 | 2 × 2 wave layout |
| 65 and above | All | `wide` | 128 × 128 × 128 | 8 | 4 × 2 waves when the 128-row tile count is odd |
| 129 and above | All | `tall` | 256 × 128 × 64 | 8 | 4 × 2 waves when the 128-row tile count is even |

The dot path uses a K16 value layout. All waves read the same A panel. Wave `w` reads B row `w` within its block. Lane `l` visits K16 chunks `l` and `l + 32` in each K1024 iteration. Five XOR shuffles reduce the FP32 pair sums. Lane 0 of each wave writes its column. The other shapes use WMMA.

### Same output tile, different owners

At M = 32, both `split32` and `pair` compute a 32 × 16 block of C in K128 stages. Follow **thread 32** through the first stage of block (0, 0).

| | Output projection | QKV projection |
| --- | --- | --- |
| N × K | 5,120 × 6,144 | 14,336 × 5,120 |
| Tile | `split32` | `pair` |
| Grid and block | `(320, 1, 1)`, `(128, 1, 1)` | `(896, 1, 1)`, `(64, 1, 1)` |
| Waves per part × K parts | 1 × 4 | 2 × 1 |
| `(split_id, thread)` | `(1, 0)` | `(0, 32)` |
| First A and B loads | `A[0, 128:136]`, `B[0, 128:144]` | `A[2, 0:8]`, `B[4, 0:16]` |
| Accumulators | Partial sums for `C[0:32:2, 0]` | Complete sums for `C[16:32:2, 0]` |
| Who stores these entries? | Thread 0 after reducing all four parts | Thread 32 after scaling |

The MMA layout places waves along M first. The split selects which K panels feed the layout. The local thread number selects which entries of C the wave accumulates.

```python
mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, MMA_K, fx.BFloat16, fx.Float32))
mma = fx.make_tiled_mma(
    mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
)
thread_mma = mma.thr_slice(thread)
c_accum = thread_mma.make_fragment_C(c_block_view)
```

For `pair`, the 64 threads split each K128 row into 16 vectors of A or eight of B. Dividing 32 by those vector counts gives rows 2 and 4. Both remainders are zero, so both loads start at K = 0. Wave 0 consumes the A vector for row 2. Both waves consume the decoded B vector for column 4. Thread 32 itself accumulates even rows of column 0 in wave 1. For `split32`, the local thread number resets to zero in part 1. Its first K panel begins at 128.

The [coordinate probe](../../../../../../../experiments/fp8-w8a16-rdna3/README.md#explicit-copy-ownership) runs these partitions on identity tensors. It checks the first load of each operand and every accumulator coordinate for all 128 threads in `split32` and all 64 in `pair`.

<details><summary>How do other N16 and K16 alignments select a tile?</summary>

Read the branches in `_select_tile` in order. The first match wins.

1. K values that do not fill a K32 or K64 stage use `edge` (K16) or `compact` (K32), respectively.
2. With K divisible by 1,024, up to eight rows use `dot4` or `dot8`. Otherwise up to 16 rows with full K128 panels use `split16` for full K512 groups or `thin` for the remaining cases.
3. With N ≤ 5,120 and K divisible by 512, up to 64 rows use the applicable split tile. This covers the narrower output projection.
4. Remaining incomplete K128 groups use `short` (K64). Up to 32 rows with full K128 panels use `pair`.
5. For more rows, incomplete N64 groups use `short`. Up to 64 rows use `square` (N64) or `batch` (N128). Above 64 rows, incomplete N128 groups use `narrow` (N64). Full groups use `wide` or `tall` as in the table.

`select_schedule(m, n, k)` reports the selected name and row grouping. All 15 named tiles and all three `tall` groupings appear in the [launch audit](../results/gfx1151-isa.json).

</details>

At `(512, 14336, 5120)`, the selector chooses `_TALL2`. Its `group_m=2` places two row tiles in each group. The `(224, 1, 1)` grid has 256 threads per block. Adjacent blocks 0 and 1 reuse B channels 0–127 for different rows, as in the lower half of the diagram. Block 2 begins channels 128–255. With `stagger_k=128`, neighboring column tiles shift their K start by 128 elements when K can hold all 16 starting positions. This changes the order of FP32 additions. A zero stagger always starts at K = 0.

WMMA blocks issue the next global loads before computing the current panel. With `overlap=True`, the K16 loop also decodes chunks of the next B panel between WMMA operations. With `overlap=False`, it finishes the current panel before decoding the next. `fx.rocdl.sched_barrier(0)` constrains compiler instruction order. The workgroup barrier protects LDS visibility and reuse. With one slot, the waves must finish reading it before any thread overwrites it. See the [generated ISA counts](../results/gfx1151-isa.json) and the [scheduling experiments](../../../../../../../experiments/fp8-w8a16-rdna3/README.md).

## Measure the change

On the Radeon 8060S, the QKV matrix at M = 64, N = 14,336 and K = 5,120 took 2,512 µs with lesson 02 and 380 µs with the four-wave 64 × 128 block. Across the 27 primary cases, lesson 03's paired median speedup over lesson 02 ranged from 1.81× to 6.58×. At M = 1,024 the same QKV projection took 4,815 µs fused, 5,306 µs with separate FlyDSL decode and BF16 matmul, and 4,439 µs with a resident BF16 matrix. The resident matrix takes twice the weight bytes. See [all cases and timing boundaries](../results/README.md).

## Practice

The [starter](practice.py) provides the kernels, tiled copies and launches. Complete two assignments, then compare with the [solution](solution.py).

1. Set `group` to the largest of 4, 2 and 1 that divides `rows`. This selects a complete tall preset from `_TALL_BY_GROUP`. M = 256 gives one tall tile, M = 512 gives two and M = 1,024 gives four. M = 257 takes the earlier `_WIDE` branch.
2. In `_swizzle_shift`, set `shift` to the number of index bits for a K8 vector within a row. A K64 panel has eight vectors per row. A K128 panel has sixteen. Check that `8 << shift` equals `stage_k`.

From the repository root run

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch
pixi run --locked python "$lesson/practice.py"
pixi run --locked python "$lesson/solution.py"
```

The checker verifies the grouping and swizzle, the 2.5 checkpoint, every output and both guard rows. Identity activations isolate the finite FP8 codes. Additional cases cover dot, split-K and prefill. [Run the broader checks](../README.md#verification) to exercise each tile and every K position.

**Revision.** Why can thread 4 load a B vector that lanes 1 and 17 use to write column 1?

<details><summary>Answer</summary>

The load plan groups bytes into coalesced K16 vectors. Thread 4 publishes its converted vector into a shared LDS panel. After the barrier the MMA plan assigns the same vector to both lanes. Lane 1 owns even output rows and lane 17 owns odd rows. The final store inherits those coordinates from the MMA.

</details>

[Previous · Packed decode](../02-packed-decode/README.md) · [Results](../results/README.md) · [FP8 W8A16](../README.md)
