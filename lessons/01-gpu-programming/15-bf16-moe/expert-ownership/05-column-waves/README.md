# 05 · Share an expert's columns across waves

[Register gather](../04-register-gather/README.md) gives each expert-window pair one wave. When a single token picks eight experts, just eight waves do the matrix work. Each one must visit all 128 down tiles at hidden width 2048. Give the workgroup more waves and let each wave take a different set of columns.

## Find one output column

Use `_column_example()` in [solution.py](solution.py). It embeds the small [route trace](../README.md#a-route-through-the-layer) in full WMMA tiles. All tensors are row major. The last axis has unit stride.

| Input | Shape | Values to follow |
| --- | --- | --- |
| BF16 tokens | `(3, 128)` | Column 0 is `[1, 2, 3]`. The rest are zero. |
| BF16 gate/up | `(4, 128, 128)` | Expert 0 has 1 at `[0, 0]` and 2 at `[64, 0]`. All other gate rows are zero. |
| BF16 down | `(4, 128, 64)` | Expert 0 has 1 at `[83, 0]`. All other channels are zero. |
| Int32 IDs | `(3, 2)` | `[[0, 1], [1, 0], [0, 2]]` |
| FP32 coefficients | `(3, 2)` | `[[0.5, 0.5], [0.25, 0.75], [0.25, 0.75]]` |

The six routes fit in one window. Launch four workgroups of 128 threads, one group per expert. Group 0 marks matching routes and thread 0 packs `[0, 3, 4]` in LDS. Route 3 is now compact row 1. The route layout decodes it to token 1, slot 1.

```python
wave = fx.thread_idx.x // THREADS
lane = fx.thread_idx.x % THREADS
```

`THREADS` is 32. Each wave still passes its local lane number to `mma.thr_slice(lane)`. The four waves cover the four 16-column tiles of the gate and up projections. Wave 0 gets gate 2 and up 4 for the first intermediate channel. BF16 SiLU gives 1.7578125. The product 7.03125 goes into `activated[1, 0]`. Every wave reaches the barrier before down reads this tile.

![Four waves cover down tiles 0 through 7. Wave 1 covers 16–31 and 80–95.](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/05-column-waves/ownership.svg)

```python
for group in range(fx.ceildiv(H, MMA * WAVES)):
    down_tile = group * WAVES + wave
    n_base = down_tile * MMA
```

For group 1 and wave 1, tile 5 starts at channel 80. Channel 83 is column 3 inside that tile. Its dot product is 7.03125. Multiplication by 0.75 and BF16 rounding give **5.28125**. Store this value as FP32 at `contributions[1, 1, 83]`, element offset `3 * 128 + 83 = 467`. The other slot contributes zero. The second launch sums slots and returns `out[:, 83] = [0.73046875, 5.28125, 4.28125]`.

## Choose the wave count

The only new argument is `waves=`. The default starts at four waves for up to 32 routes and two for larger batches. It halves the count until the widths divide evenly into groups of 16 columns per wave. Matrix tails use one wave because their staging tiles are shared. For more than 32 routes and `H >= 4 * I`, wave 0 handles gate/up and the others join for down. The activation barrier stays outside that branch.

On the Radeon 8060S, the [one-token graph](../results/README.md) fell from 1,375.9 to 589.9 µs. The profiler reported 128 threads per projection workgroup and 200 VGPRs per lane, up from 32 threads and down from 248 VGPRs. Both calls fetched about 49,240 KiB. The gain here comes from spreading the same columns over more waves.

At 64 tokens, two routes select each expert. The tuned schedule also widens the existing route window from 128 to 512 for this model above 256 routes. That keeps both matches in the same batch. In the [fixed-window comparison](../../../../../experiments/bf16-expert-ownership/README.md), the wave split alone reduced 17.08 to 15.20 ms at 128 routes per window and 10.53 to 10.25 ms at 512. Most of the combined gain at this size came from the window choice.

## Practice

In [practice.py](practice.py), complete TODO 1 for `down_tile`. The scaffold supplies the group, wave index and wave count. Compute the zero-based tile number before multiplying by 16. Check group 1, wave 1 against tile 5.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/05-column-waves/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/05-column-waves/solution.py
```

The starter reports `Practice not finished`. A completed run checks one, two and four waves against Torch, invalid wave counts, odd widths, misaligned tokens, duplicate routes, invalid IDs, multiple windows and output bounds. Look for the `column_83` checkpoint above.

## Review

Why must wave 1 wait for wave 0 if they write different down columns?

<details><summary>Answer</summary>

Every down dot reduces over all intermediate channels. In the example, the only nonzero activation needed by wave 1 came from wave 0.

</details>

[AMD's wave32 WMMA layout](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous](../04-register-gather/README.md) · [Track](../README.md) · [Next](../06-clamped-gather/README.md)
