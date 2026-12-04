# 07 · Pack weights in WMMA lane order

Lesson 06 stores a four-byte word at `[K//8, N]`. The new preparation groups 16 output channels into a panel. Within that panel the axes are K16 step, half-wave, and channel. For K=64 and N=19, the prepared word tensor has shape `[2,4,2,16]`. Unused channels in the last panel are padded.

On the direct-to-register path, for channel 0 and K0–7 the word offset is 0. Lane 1 reads offset 1 for channel 1. Lane 16 reads offset 16 for channel 0 and K8–15. The first word of the next K16 step sits at offset 32. The four bytes `10 32 54 76` still form the little-endian word `0x76543210`. The grouped decoder interleaves the even and odd values. The scale buffer uses `[N16 panel, K32 group, channel]`. The prefetch loop and the FP32 scale per K32 partial come from lesson 06.

![Word addresses for the two half-waves](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/07-wmma-lane-weights/layout.svg)

With the original scalar staging loads at fixed lesson 06 geometry on the R9700, hot gate/up M=256 measured 718.4 → 741.9 µs from lesson 06 to 07. Down M=64 measured 126.1 → 128.8 µs. [Matched forward timings](../results/feed-steps.md)

The word address in the prepared view can be traced in units of 32-bit words.

```python
panel, channel_in_panel = divmod(channel, 16)
k_step, half_wave = divmod(first_k // 8, 2)
word = weights.words[panel, k_step, half_wave, channel_in_panel]
```

### Cooperative loads for B in LDS

When B goes through LDS, the lanes cooperate to fetch the tile. One packed word holds eight weights, so each wave group needs `group_tile_n * (stage_k // 8)` words. Divide by `32 * waves_per_group_m * waves_per_group_n` to get the words per lane. For a single N16 panel the kernel takes `gcd(words_per_lane, 4)` as the load width. For row layouts spanning several panels it uses a two-word load when a lane owns exactly two words, and scalar loads otherwise. Wider loads also change which lanes write each LDS row. Measurements on the R9700 favored the original scalar ownership for several multi-panel tiles. Lesson 09 enables the full width across panels for its fragment LDS layout. [Matched load-width benchmark](../../../../../../../experiments/rdna4-w4a8-prefetch/aiter8835-gfx1201/vector-b-loads.md) Output tile height and the number of independent groups in the block do not enter this calculation. Each group stages its own B tile.

For a 16-channel tile, K stage 256 and two waves, each lane owns eight words. It issues two four-word loads. In the first load, lane 0 takes channels 0–3 and lane 1 takes channels 4–7, all at K0–7. Each load stays inside one aligned N16 panel. When the lane publishes to LDS it uses those same word coordinates, so each WMMA lane receives its expected fragment. Single-panel tiles with six words per lane use two-word loads, and tiles with three use scalar loads.

## Practice

For TODO 1, fill `lane_words` to permute the five axes of `panels` so channel is immediately before the four-byte axis. The checker restores all valid checkpoint words from the prepared panels and runs all four operand placements.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/07-wmma-lane-weights
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

Where is channel 16, K0–7 for this example?

<details><summary>Answer</summary>

Panel 1 starts at word offset 128. Channel 16 is its first word.

</details>

[Previous](../06-repacked-weights/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../08-split-nibble-decode/README.md)
