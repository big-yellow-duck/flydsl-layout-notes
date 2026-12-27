# 01 · Group routes into expert WMMA tiles

Several tokens can select the same expert. Put those routes in neighboring rows so a WMMA tile uses one expert's weights for all its valid rows. This adds GPU worklist construction and lets each projection share its B tile across routes.

The [full reference](../00-naive/reference.py) explains how the router chooses the experts. Here the PyTorch reference and FlyDSL launcher receive the same preselected IDs and weights. [vLLM handoff](../00-naive/README.md#match-the-steps-to-vllm)

![Expert worklist for the six routes with three active experts and one empty expert](../../../../assets/01-gpu-programming/15-bf16-moe/01-grouped-wmma/expert-worklist.svg)

## Build the worklist on the GPU

For the [three-token example](../00-naive/README.md), the expert loads are `[3, 2, 1, 0]`. A histogram counts routes, an exclusive prefix sum assigns each expert a compact row range and a tile range, and atomic scatter fills `sorted_ids` with original route IDs. Expert 0's rows `[0, 3)` contain routes 0, 3, and 4 in an order chosen by scatter.

Each tile descriptor holds its expert, compact start row, valid row count, and the bounds of the expert's tile run. Tile 0 has 3 valid rows out of 16, so 13 A rows load zeros and skip stores. The launch grid uses a capacity derived from `T * top_k` and `E`. Workgroups test the actual tile count on the device, which lets the graph replay with changed routing values.

## Follow a block through both projections

The [naive lesson](../00-naive/README.md) assigns a block to one route and a channel tile. Here a projection block owns up to `BM` routes for **one expert** and `BN` output channels. The same kernel runs twice. The launcher sets `PAIR=True` for gate/up and `PAIR=False` for down.

| View | Gate/up | Down |
| --- | --- | --- |
| A | Tokens `(T, H)` | Compact activations `(R, I)` |
| B | Expert weights `(E, 2 * I, H)` | Expert weights `(E, H, I)` |
| C | Compact pairs `(R, 2 * I)` in BF16 | Contributions `(T, TOP_K, H)` in FP32 |
| Reduction width K | `H` | `I` |
| Channels N per projection | `I` | `H` |

Here `R = T * TOP_K` reserves one row per route. Only the first `tile_count[1]` compact rows contain valid routes. The default block layout varies the channel tile fastest.

```python
N_TILES = fx.ceildiv(N, BN)
block_layout = fx.make_ordered_layout((CAPACITY, N_TILES), (1, 0))
block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
tile = fx.get_scalar(block_coords[0])
column_tile = fx.get_scalar(block_coords[1])
```

For `I = 512` and `BN = 32`, gate/up has 16 channel tiles. With the default traversal, block 18 selects descriptor 1 and channel tile 2, covering channels 64 through 95. The descriptor supplies the expert ID, the first compact row and the valid row count. Every row in that block uses the same expert weight tile.

## Stage inputs and compute with WMMA

Gate/up decodes `sorted_ids[start + row]` with `fx.idx2crd` on the `(T, TOP_K)` route layout and gathers the corresponding token row. For B, slice the expert axis of the `[E, 2I, H]` tensor, split its output rows into projection halves, and divide each half into `(BN, BK)` tiles. K stays contiguous in each weight row. Down projection starts from `[E, H, I]` and uses the same tile order.

Build separate `fx.make_layout_tv` plans for contiguous K chunks of A and B. In the aligned default `16×32×32` tile, A's thread layout is `(16, 4):(4, 1)` and its value layout is `(1, 8)`. Thread 5 owns row 1 and K positions 8–15. Partition both the A LDS view and its identity coordinate view with that plan. The coordinate gives the compact row to gather and the K position inside the selected token row. For B, partition the selected global tile with the same plan used by its `(BN, BK)` LDS destination.

The launcher selects the widest aligned 128-, 64-, 32-, or 16-bit copy for each operand. Out-of-range rows and K/N coordinates stay zero. WMMA copy plans read 16 K values at a time from padded LDS. With prefetch enabled, the next global stage loads into registers while WMMA consumes the current LDS stage.

Gate/up rounds its FP32 projection pairs to BF16 and stores them in compact row order. The activation kernel keeps that order, giving down projection contiguous BF16 rows. Down converts each compact row back into the original route ID, so the final reduction still follows top-k slot order. The optional M traversal groups neighboring row tiles at a fixed output column **within one expert**. A short final group uses its actual height to decode the block ID. [BF16 WMMA staging and tails](../../13-matmul/15-edge-load-widths/README.md)

## Restore token and slot ownership

WMMA assigns each lane several accumulator elements. The kernel partitions an identity coordinate view with the C copy plan to find each element’s local row and channel. It checks both coordinates before storing. In gate/up, the destination row is `start + row`. The separate SwiGLU kernel keeps this compact order.

For down, suppose the worklist entry at `start + row` contains route 3. With `TOP_K = 2`, the route layout recovers token 1 and slot 1, regardless of where the scatter placed that route.

```python
route = sorted_ids[start + row]
route_coords = fx.idx2crd(route, route_layout)
token = fx.get_scalar(route_coords[0])
route_slot = fx.get_scalar(route_coords[1])
```

The fixed trace stores `7.03125` in `contributions[1, 1, 0]`. A preallocated contribution buffer must use FP32 and shape `(T, TOP_K, H)`. As in the naive lesson, each combine thread reads four channels per valid slot, multiplies by the slot weight, rounds each product to BF16 and accumulates in FP32. It stores four BF16 results with a mask for the last partial tile.

## Practice

In [practice.py](practice.py), complete TODO 1 for `route` in the grouped down epilogue. The checker compares outputs with the expert-only Torch reference and checks the fixed-route trace from the naive stage. It also checks the worklist's counts and route coverage when all 111 tokens choose experts 0, 1 and 2, exercising a short final M traversal group.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/01-grouped-wmma/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/01-grouped-wmma/solution.py
```

The starter reports `Practice not finished` until the route expression is filled. The [solution](solution.py) prints the two-token output and the fixed-route column `[0.73046875, 5.28125, 4.28125]`. See the [seven-lesson comparison](../results/README.md#seven-lesson-comparison) for the cost of grouping and fusion.

## Revision question

Why can two launches scatter the routes in different orders and still produce the same token sums?

<details><summary>Answer</summary>

Both projections follow the worklist built for that launch. Down projection writes to the original route ID, and the final kernel reads each contribution in the same top-k slot order.

</details>

[Previous · Naive MoE](../00-naive/README.md) · [Next · Fused MoE](../02-fused/README.md)
