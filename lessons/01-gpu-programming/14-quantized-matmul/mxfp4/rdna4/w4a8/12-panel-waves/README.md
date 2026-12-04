# 12 · Tune wave ownership of output panels

The GEMM already controls where A and B wait for WMMA. This lesson adds `panel_waves`, which chooses the output panels owned by each wave. With two waves along N and four N16 panels, interleaving gives wave 0 panels 0 and 2. Adjacent ownership gives it panels 0 and 1. The same grouping applies along M, and adjacent mode numbers waves along N first.

WMMA operand reads and output stores follow ownership. Direct A and direct B global prefetches also follow it. With shared B the cooperative global B load uses the same lane and slot coordinates in either mode. Both paths keep the same load-next, compute-current, publish-next schedule.

At gate/up M=1024, adjacent ownership reduced hot hybrid latency from 1547 to 1521 µs and vector L0 misses from 34.9M to 27.9M. With both operands in registers the same toggle introduced 168 bytes of scratch per work-item and increased latency from 2338 to 2388 µs. Both hybrid mappings recorded zero LDS conflict cycles. The R9700 defaults select the measured geometry and operand placement by shape. The public launcher also accepts the archived register and hybrid config dictionaries. [Counter profile](../../../../../../../experiments/rdna4-w4a8-prefetch/panel-waves-profile.md) · [Profiled schedules](../results/prefetch-lane-configs-gfx1201.json) · [PR comparison](../results/unified-lane-vs-pr1374-gfx1201.json)

The R9700 selector has measured defaults for 88 checkpoint shapes across six projections. The prepared-forward hot/evicted score improved 1.37× across these shapes compared with the previous defaults. The tuner searches group tiles up to 256 on both axes and up to eight wave32 waves per workgroup. The public launcher accepts an explicit config for other placements or wave layouts. [Per-shape timings, verified configs and tuner](../../../../../../../experiments/rdna4-w4a8-prefetch/aiter8835-gfx1201/README.md)

![Wave ownership across four N16 output panels](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/12-panel-waves/layout.svg)

To compare panel ownership on one tile, change only the boolean on a copy of the same config.

```python
from dataclasses import replace

cfg = default_config(a.shape[0], weights.n, weights.k, weights.folded, a.device)
interleaved = matmul_mxfp4_lanes(a, weights, config=replace(cfg, panel_waves=False))
adjacent = matmul_mxfp4_lanes(a, weights, config=replace(cfg, panel_waves=True))
```

With the original scalar staging loads at fixed lesson 06 geometry on the R9700, hot gate/up M=256 measured 606.6 → 555.9 µs from lesson 11 to 12. Down M=64 measured 110.4 → 110.4 µs. [Matched forward timings](../results/feed-steps.md)

Across the 88 shipped R9700 shapes, 13 use four-word B staging loads, five use two-word loads and 57 retain scalar staging. The other 13 load B directly to registers. At down M=64, the four-word load reduced hot latency from 90.23 to 82.26 µs at fixed geometry. [Load-width measurements](../../../../../../../experiments/rdna4-w4a8-prefetch/aiter8835-gfx1201/vector-b-loads.md)

## Practice

For TODO 1, fill `wave_stride` to compute the distance between neighboring wave origins along one output axis in adjacent mode. The checker runs both ownership settings with B in registers and in LDS.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/12-panel-waves
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

With three repeats per wave, how far apart are adjacent wave origins?

<details><summary>Answer</summary>

48 output elements. Within one wave, successive repeats still start 16 elements apart.

</details>

[Previous](../11-register-magnitudes/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../13-double-buffered-lds/README.md)

Before the deployment sweep, the ten original shape-selected R9700 configs produced the same assembly instructions and bit-identical full BF16 outputs as the tuned kernel before the lesson split. The pinned-PR benchmark compares prepared forwards with output allocation and repacking outside the events. [Benchmark inputs and commands](../results/repacked-vs-pr1374.md#benchmark-inputs-and-commands) · [Comparison runner](compare_pr1374.py)
