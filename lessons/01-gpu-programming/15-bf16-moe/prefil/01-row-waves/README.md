# 01 · Divide a prompt tile across row waves

With 2,048 tokens selecting eight of 256 experts evenly, each expert receives 64 rows. [Route ranks](../../expert-ownership/07-route-ranks/README.md) revisits the same weights across several batches. Here we return to the [grouped prefill scheduler](../../05-expert-scheduling/README.md). Its workgroups can share a weight tile in LDS. Splitting the row axis across waves lets us use larger blocks without assigning all their rows to each wave.

## Find sorted row 50

Use `_row_example()` in [solution.py](solution.py). It gives every token the same inputs so the trace works for any order of the scatter atomics. All tensors are contiguous with unit stride along the last axis.

| Input | Shape | Contents |
| --- | --- | --- |
| BF16 tokens | `(70, 256)` | Column 0 contains 2. The remaining columns are zero. |
| BF16 gate/up | `(2, 128, 256)` | Expert 0 has 1 at `[0, 0]` and 2 at `[64, 0]`. Other entries are zero. |
| BF16 down | `(2, 256, 64)` | Only `[0, 83, 0]` is nonzero. Its value is 1. |
| FP32 coefficients | `(70, 2)` | Every row is `[0.75, 0.25]`. |
| Int32 IDs | `(70, 2)` | Every row is `[0, 1]`. |

Four kernels clear counts, count the routes, compute offsets and scatter route IDs. Both experts receive 70 rows, split into 64 and 6. A tile record holds the expert, starting row, number of valid rows, first tile for that expert and number of tiles for that expert. Tile 0 is `[0, 0, 64, 0, 2]`.

Set `r = sorted_ids[50]`. This is an even route ID for slot 0. The source token is `r // 2`. Its first BF16 element is at offset `(r // 2) * 256`. The gate and up dots give 2 and 4. Rounding SiLU to BF16 gives 1.7578125, so the product at `activated[50, 0]` is 7.03125.

## Map the down tile to waves

Use `Config(block_m=64, block_n=32, stage_k=128, row_waves=4)`. Four row tiles and two groups of gate/up columns give eight workgroups. Down has eight column groups, giving 32 workgroups. Within each expert the scheduler varies the row tile first. Down workgroup 4 selects expert 0's first row tile and column group 2, which begins at channel 64.

![Wave 7 owns the bottom right 16 by 16 tile. It includes sorted row 50 and channel 83.](../../../../../assets/01-gpu-programming/15-bf16-moe/prefil/01-row-waves/prefill.svg)

```python
wave_layout = fx.make_layout((ROW_WAVES, BN // MMA, 1), (1, ROW_WAVES, 0))
mma = fx.make_tiled_mma(mma_atom, wave_layout)
thread_mma = mma.thr_slice(thread)
```

The wave layout has shape `(4, 2, 1)` and stride `(1, 4, 0)`. Four row waves times two column waves give eight wave32s, or 256 threads. For row 50 and channel 83, the wave coordinate is `(3, 1, 0)`. Wave 7 handles local row 2 and column 3 inside its WMMA tile.

Down reads the 64 real intermediate channels and pads the remainder of its 128-wide K stage with zeros. Weight 1 leaves 7.03125 unchanged. Applying 0.75 and rounding to BF16 gives 5.28125. Store the widened value at FP32 offset `r * 256 + 83`. The seventh launch adds slot 1's zero and writes **5.28125** to channel 83 of every token.

## Measure the wave layout

The only new setting is `row_waves`. Each wave needs an integer number of 16-row fragments. A 128-row block with four row waves gives each wave two fragments. The launcher checks the thread count and padded LDS allocation. The default tile sizes are in the [prefill index](../README.md).

On Radeon 8060S, 2,048 balanced tokens took 13.17 ms versus 20.11 ms for route ranks. In the [matched control](../results/controls.json), the same grouped kernel at fixed tile sizes fell from 18.39 to 13.17 ms when the row-wave count changed from one to four. The earlier grouped lesson at `32 × 64 × 64` took 15.94 ms. These are complete replays including worklist preparation and reduction. At 512 balanced tokens the two-launch route kernel was faster in [screening](../../../../../experiments/bf16-expert-ownership/README.md).

## Practice

In [practice.py](practice.py), complete TODO 1 for `wave_layout`. The scaffold supplies the WMMA extent, block width and row-wave count. Put consecutive wave IDs on consecutive groups of 16 rows. Check that coordinate `(3, 1, 0)` gives wave 7.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/prefil/01-row-waves/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/prefil/01-row-waves/solution.py
```

The starter reports `Practice not finished`. The completed program checks the four tile sizes `[64, 6, 64, 6]`, the activation and channel 83 against Torch. It also tests invalid configurations, multiple fragments per wave, duplicate and invalid choices, odd widths, misaligned inputs and output bounds.

## Review

Can we assume sorted row 50 belongs to token 50?

<details><summary>Answer</summary>

The atomic scatter decides the order within each expert. Decode the actual ID at `sorted_ids[50]`. The checker follows that ID to its weighted output.

</details>

[AMD WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous](../../expert-ownership/07-route-ranks/README.md) · [Track](../README.md) · [Next](../02-bf16-contributions/README.md)
