# 10 · Give independent waves their own output tiles

A physical block can contain two waves without making them cooperate on one matrix tile. Give each wave its own output tile, accumulator, and LDS region. This changes the grouping of work while keeping the prefetched K reduction from [split-K](../09-split-k/README.md).

This lesson changes wave ownership only. It keeps the ordinary B cache policy, a rolled K loop, and full-workgroup handoff barriers. [10a](../10a-synchronization-scope/README.md) will narrow those barriers after the independent storage is established.

The fields `wave_groups_m` and `wave_groups_n` place independent tiles along M
and N. The fields `waves_per_group_m` and `waves_per_group_n` arrange
cooperating waves **inside one compute tile**. The physical block covers
`(BLOCK_M, BLOCK_N)` output values, where
`BLOCK_M=GROUP_TILE_M*WAVE_GROUPS_M` and
`BLOCK_N=GROUP_TILE_N*WAVE_GROUPS_N`. Each group computes
`GROUP_TILE_M × GROUP_TILE_N` outputs using `STAGE_K`-wide K stages.
The host fields `group_tile_m`, `group_tile_n`, and `stage_k` supply
`GROUP_TILE_M`, `GROUP_TILE_N`, and `STAGE_K`. The four tuning
arrangements are `(1,1)`, `(1,2)`, `(2,1)`, and `(2,2)`.

For the historical `16×4096×8192` comparison on Radeon 8060S, two independent waves with the full-workgroup barrier took 350.91 µs versus 293.30 µs for one wave per block. The full-block rendezvous still couples the waves. The next stage changes that synchronization scope. [Controlled measurements](../10c-k-unrolling/results/README.md#controlled-wide-shape-comparisons)

## Follow physical block 2

Use `(M,N,K)=(16,4096,8192)`, row-major BF16 A/B/C, and FP32 accumulation. Each wave32 computes a 16×64 output tile using 16-wide K chunks. `(wave_groups_m,wave_groups_n)=(1,2)` puts two such waves in each physical block. With `split_k=1`, 64 logical output tiles fit into 32 physical blocks of 64 threads.

![Physical block 2 assigns wave 0 to logical tile 4, columns 256–319, and wave 1 to tile 5, columns 320–383. Their A and B LDS regions are disjoint.](../../../../assets/01-gpu-programming/13-matmul/10-wave-local-tiles/wave-tiles.svg)

Read the wave's output columns first, then follow its private LDS region. Equal A input rows do not imply shared LDS storage.

The walkthrough selects `(1,2)`. The tuned wide CLI default uses `(1,1)` because this lesson retains full-workgroup barriers; its benchmark also measures `(1,2)`. Lesson 10a introduces subgroup scope, where the two-wave selection remains useful. The [sweep results](results/20261116-2d-wave-groups/README.md) separate the teaching configuration from measured defaults.

## Select the physical block before the wave

The [native solution](solution.py) uses two layouts: one for groups within a
physical block, and one for physical-block traversal. For the walkthrough,
`GROUP_TILE_M=16`, `GROUP_TILE_N=64`, `STAGE_K=16`,
`WAVE_GROUPS_M=1`, `WAVE_GROUPS_N=2`, `traversal_group_m=1`, and `split_k=1`.
Thus `BLOCK_M=16`, `BLOCK_N=128`, and each group has 32 threads.

```python
wave_group = floordiv(fx.thread_idx.x, THREADS_PER_GROUP)
thread_id_in_wave_group = fx.thread_idx.x % THREADS_PER_GROUP
group_layout = fx.make_layout((WAVE_GROUPS_M, WAVE_GROUPS_N), (WAVE_GROUPS_N, 1))
group_coords = fx.idx2crd(wave_group, group_layout)
group_row = fx.get_scalar(group_coords[0])
group_col = fx.get_scalar(group_coords[1])
```

The layout has shape `(1,2)` and strides `(2,1)`. Physical threads 0–31
select group `(0,0)`; threads 32–63 select `(0,1)`, reusing local thread IDs
0–31. These coordinates do not change the block's K split.

The block layout counts output blocks, rather than matrix elements:

```python
blocks_m = floordiv(m, BLOCK_M)
blocks_n = floordiv(n, BLOCK_N)
group_m_width = min(GROUP_M, blocks_m)
split_block_layout = fx.make_ordered_layout(
    (group_m_width, SPLIT_K, blocks_n, floordiv(blocks_m, group_m_width)),
    (0, 1, 2, 3),
)
block_coords = fx.idx2crd(fx.block_idx.x, split_block_layout)
```

Its axes are `(row_in_group, split_id, block_col, m_group_id)`, fastest first.
The equivalent strides are `(1, group_m_width, group_m_width*SPLIT_K,
group_m_width*SPLIT_K*blocks_n)`. Reconstruct the output block row as
`block_row=m_group_id*group_m_width+row_in_group`. In the walkthrough the
shape is `(1,1,32,1)`: block 2 selects row 0, column 2, split 0 for both groups.

First select the whole physical block's **16×128** output view, then each
group's **16×64** view. These expressions describe addresses without loading
or copying values:

```python
c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
c_group_view = fx.slice(c_group_tiles, (None, None, group_row, group_col))
```

Block 2 owns C rows 0–15, columns 256–383. Group 0 slices columns 256–319;
group 1 slices columns 320–383. Copy/MMA plans use `thread_id_in_wave_group`,
and the accumulator/output plans consume `c_group_view`. Each group has a
separate accumulator.

## Select global operands through the same hierarchy

At `tile_k=0`, block 2 needs A rows 0–15, K=0–15, and B rows 0–15,
columns 256–383. Expose block tiles for one K stage:

```python
a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))
b_block_tiles = fx.flat_divide(b_global_view, (STAGE_K, BLOCK_N))

# Inside gmem2reg_load_tile(tile_k):
a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
b_block_view = fx.slice(b_block_tiles, (None, None, tile_k, block_col))
a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
b_group_tiles = fx.flat_divide(b_block_view, (STAGE_K, GROUP_TILE_N))
a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
b_group_view = fx.slice(b_group_tiles, (None, None, 0, group_col))
```

A's group windows have shape `(16,16,1,1)`; B's have shape `(16,64,1,2)`.
The final A view retains global strides `(8192,1)`, and B retains `(4096,1)`.
Neighbors along N load the same A tile and different B columns; neighbors
along M load different A rows and the same B tile. Each group stages its own
copies into its own LDS region.

For local thread 3 in block 2, the first 128-bit vectors follow these paths.
All offsets count BF16 elements; A/B LDS offsets are relative to their separate arrays.

| Group | A global offsets | A LDS offsets | B global offsets | B LDS offsets |
| --- | --- | --- | --- | --- |
| 0 | 8200–8207 | 32–39 | 280–287 | 24–31 |
| 1 | 8200–8207 | 416–423 | 344–351 | 1048–1055 |

A uses one eight-value vector per thread. B uses four: thread 3 covers local
rows 0,4,8,12 at columns 24–31. The shared staging copy plan partitions each
group's global source and LDS destination with the same local ownership.
`gmem2reg_load_tile` fills private fragments; `reg2lds_copy_tile` publishes
those fragments to the preselected LDS destinations. Neither step adds the
group's base offset a second time. Later K stages change the global source
while reusing the same LDS regions after their readers finish.

## Arrange four wave tiles in two dimensions

For `(M,N,K)=(64,256,8192)`, per-wave tiles 16×64, and a `(2,2)` wave-group
shape, each 128-thread physical block owns a **32×128** output region.

![A physical 32×128 output region contains a 2×2 arrangement of independent 16×64 wave tiles, each with its own A/B LDS region. Grouped traversal visits physical block rows before advancing the K split and physical block column.](../../../../assets/01-gpu-programming/13-matmul/10-wave-local-tiles/wave-grid-2d.svg)

Read wave columns first, then wave rows. Wave IDs 0,1,2,3 select coordinates
`(0,0),(0,1),(1,0),(1,1)`. With `traversal_group_m=2` and split-K enabled, blocks visit the
two physical M rows at the same split and physical N column before advancing
the split. **All four waves within one block process the same split.** This
keeps the physical block's C region explicit for every split count.

`traversal_group_m` counts physical block rows, each
32 elements tall in this example. A/B LDS and prefetch registers grow with the
number of independent wave tiles per block; logical staging per thread stays
fixed. Full physical tiles are required here. An M=16 workload cannot fit two
16-row wave tiles along M; the tuner records that exclusion rather than using
the second wave row for another K split. Lesson 12 later bounds partial M rows.

## When does M traversal still matter?

`wave_groups_m` and `traversal_group_m` act at successive levels. The first packs M-neighbor
wave tiles into one physical block. The second visits M-neighbor physical blocks
before advancing to the next K split or physical N column. Both can bring
requests for the same B values closer together, while every wave retains its
own staging copies and LDS region.

For per-wave height `GROUP_TILE_M`, the number of physical M rows is
`floordiv(M, GROUP_TILE_M * wave_groups_m)` in this full-tile lesson. With one physical row,
`min(traversal_group_m, blocks_m)` always gives one. For example, M=32 with 16-row waves and `wave_groups_m=2`
already fits all M work in one physical row. With M=256, the same packing
leaves eight physical rows. `traversal_group_m=4` then places four blocks with the same
B columns and K split at neighboring launch positions, covering 128 output
rows across eight independent M wave tiles.

That locality opportunity does not guarantee an L2 hit. Scheduling, cache policy,
capacity and competing traffic determine where repeated reads are served.
Changing `traversal_group_m` leaves per-block threads, fragment shapes and LDS allocation fixed;
changing wave packing also changes block resources and grid size. The
[lesson-12 benchmark study](../12-operand-paths/results/20261117-group-m/README.md)
tests both levels on skinny, square and rectangular GEMMs, with matched
traversal controls and separately tuned configurations.

## Slice the shared views by group

The allocator reserves one A tile and one B tile per group. Describe the full allocation with two leading group dimensions, then slice those dimensions to select each group's tile:

```python
a_lds_all = lds.a.view(
    fx.make_layout(
        (WAVE_GROUPS_M, WAVE_GROUPS_N, GROUP_TILE_M, STAGE_K),
        (WAVE_GROUPS_N * GROUP_TILE_M * (STAGE_K + 8),
         GROUP_TILE_M * (STAGE_K + 8), STAGE_K + 8, 1),
    )
)
b_lds_all = lds.b.view(
    fx.make_layout(
        (WAVE_GROUPS_M, WAVE_GROUPS_N, STAGE_K, GROUP_TILE_N),
        (WAVE_GROUPS_N * STAGE_K * GROUP_TILE_N, STAGE_K * GROUP_TILE_N, GROUP_TILE_N, 1),
    )
)
a_group_lds_view = fx.slice(a_lds_all, (group_row, group_col, None, None))
b_group_lds_view = fx.slice(b_lds_all, (group_row, group_col, None, None))
```

A's full view has coordinates `(group_row,group_col,row,k)`; B's has
`(group_row,group_col,k,column)`. Adjacent wave columns are separated by one
private tile; adjacent wave rows by `WAVE_GROUPS_N` private tiles. Slicing the
two group axes leaves the 2D operand tile expected by the copy/MMA plans.

For the `(1,2)` walkthrough, wave column 1 starts A at element 384, a 768-byte displacement, and B at element 1024, a 2048-byte displacement. A and B are separate arrays; their relative offsets cannot be compared as one flat address space. Both wave tiles together allocate **5632 LDS bytes**.

Slicing carries the selected group's base offset into the tile view. It allocates no additional storage and copies no values. Subsequent thread partitions use local tile coordinates without adding the group offset again.

## Keep the existing pipeline

Every wave loads its next A/B chunk into private registers while WMMA consumes its current LDS chunk. The handoffs still call `fx.barrier()` for the entire physical block. All groups execute the same number of K steps, so each reaches the same barriers. This is deliberately a conservative synchronization baseline for the next lesson.

With `K=48`, one split, and the same `STAGE_K=16`, set A's three K chunks to `[1,2,4]` and B to 1. Every output must be `16*(1+2+4)=112`. Tile 0 is prepared in the prologue, two steady steps advance the pipeline, and the drain consumes tile 2 without another global read.

The two narrow workload configurations use two cooperating waves per tile and a `(1,1)` group shape. The new grouping comparison matters on the wide workload, whose tiles need only one wave each. For the wide shape, the benchmark compares valid wave-group shapes while preserving per-tile arithmetic, cache policy, and the K loop. The full 2D tuner also tests one-wave 16-row tiles on the narrow workloads, keeping K chunks and split counts fixed. The existing cooperating configuration remains a control.

## Practice and checking

[practice.py](practice.py) supplies the global views, copy/MMA ownership, prefetch pipeline, single-kernel split-K finalizer, launch, and independent host checker. Fill only these two expressions:

1. `group_coords`: decode `wave_group` using the two-dimensional `group_layout`.
2. `b_group_lds_view`: slice B's full LDS view at `(group_row,group_col)`, keeping both tile axes.

The default full-size checkpoint is **`[8,5,2,-1]`**, the first four BF16 output values in row 0 of the wide workload. Both narrow shape selectors return `[7,4,1,-2]`. The tile-tag traces above use different inputs to isolate pipeline boundaries.

The checker compares the entire output with CPU FP32 arithmetic on the quantized BF16 inputs, rounded to BF16. It checks structured/random inputs, changed signs across workspace reuse, NaN output replacement, output/workspace sentinels, reset arrival counters, and exact tagged FP32 partials. Random tolerances are `rtol=0.016, atol=0.03125`. Course checking covers all three shapes with split counts 1,2,4. Contiguous storage, complete tiles, and equal K partitions are required.

Each GEMM remains **one kernel**, including partial reduction and counter reset. Reuse of one workspace is serialized on a single stream.

## Revision question

Why does wave 1 use local thread IDs 0–31 even though its physical threads are 32–63?

<details><summary>Answer</summary>

Its copy and MMA layouts describe one wave. The group base selects its output tile and LDS region; the local thread ID then selects ownership within that tile. These are different selections.

</details>

Run from the repository root:

```bash
pixi run python lessons/01-gpu-programming/13-matmul/10-wave-local-tiles/practice.py --check-only
pixi run python lessons/01-gpu-programming/13-matmul/10-wave-local-tiles/solution.py
pixi run python lessons/01-gpu-programming/13-matmul/10-wave-local-tiles/tune.py --output /tmp/stage-10-comparison.json
pixi run python lessons/01-gpu-programming/13-matmul/10-wave-local-tiles/inspect_kernel.py --output /tmp/stage-10-isa
pixi run python tools/tune_wave_group_shapes.py --output /tmp/wave-group-sweep
pixi run gpu-check
```

The unfinished starter reports `Practice not finished:`; the [worked solution](solution.py) reports `Exercise passed:` before its controlled timing table. Add `--shape 32 1024 8192` to select a narrow workload. Benchmarks use validated 32-node graph replay and synchronized host timing; `--timing direct-host` measures ordinary dispatch separately. Use fresh output paths for instruction captures.

See the [2D wave-group sweep](results/20261116-2d-wave-groups/README.md) and the [focused sequence's historical validation and controlled measurements](../10c-k-unrolling/results/README.md). These are gfx1151 observations with FlyDSL 0.4.1, not a guaranteed speedup on every shape or GPU.

[Previous: skinny split-K](../09-split-k/README.md) · [Matmul series](../README.md) · [Next: synchronization scope](../10a-synchronization-scope/README.md)
