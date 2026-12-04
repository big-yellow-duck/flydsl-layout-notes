# 09 · Stage B in WMMA fragment order

A hybrid tile shares B through LDS so waves computing different output rows can reuse decoded weights. Lesson 08 stores B by channel row. Set `b_lds_layout="fragment"` to lay it out by K16 step and half-wave. For a single N16 panel, lane 0 publishes K0–7 in 64-bit slot 0 and lane 16 publishes K8–15 of that channel in slot 17. Each half-wave occupies 16 slots plus one padding slot. The next K16 slice begins at slot 34.

The cooperative weight load assigns adjacent lanes to adjacent words within the panel. Publication and WMMA reads agree on the padded layout. One 64-bit LDS copy supplies a lane’s B fragment. The three row layouts and the direct-register route remain available through the inherited config. The solution exercises the fragment option explicitly.

![Lane numbers and physical 64-bit LDS slots](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/09-fragment-lds/layout.svg)

Select the new B layout at the same geometry and keep A in registers.

```python
cfg = Config(left_in_registers=True, right_in_registers=False, b_lds_layout="fragment")
out = matmul_mxfp4_lanes(a, weights, config=cfg)
```

With the original scalar staging loads at fixed lesson 06 geometry on the R9700, hot gate/up M=256 measured 733.7 → 741.4 µs from lesson 08 to 09. Down M=64 measured 121.6 → 124.1 µs. [Matched forward timings](../results/feed-steps.md)

With fragment LDS, the cooperative load width from lesson 07 can extend across a tile with multiple N16 panels. Each lane still loads consecutive channels within a single panel. The width is the largest of 1, 2 and 4 that divides its packed-word count.

## Practice

For TODO 1, fill `padding_per_row` to compute the extra storage per logical channel for the full K stage. Each group of 16 channels needs two spare eight-byte slots per K16. The checker exercises B in LDS and in registers.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/09-fragment-lds
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

How many extra bytes does one channel need for a 64-wide K stage?

<details><summary>Answer</summary>

Four bytes per channel, or 64 extra bytes across an N16 panel.

</details>

[Previous](../08-split-nibble-decode/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../10-folded-scales/README.md)
