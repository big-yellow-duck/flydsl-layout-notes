# Large M on RDNA 4 · Fused FP8 WMMA or BF16 torch.mm?

These raw-input timings use lesson 01’s tensor repack. [Lesson 07](../../../07-single-pass-repack/README.md) replaces it with one GPU pass, so the raw-input crossover below applies only to the original path. In the [updated sweep](../../../../../../../../../experiments/nvfp4-rdna4/README.md#bf16-comparison-after-single-pass-packing), WMMA won all 14 raw-input cases.

**Keep fused FP8 WMMA for reusable RDNA 4 layers through M=8196.** It won every prepared-panel case. Above M=2048 the throughput advantage over decoding to BF16 and calling torch.mm ranged from 1.22× to 1.34× on down and 1.07× to 1.11× on gate. These measurements give no reason to introduce a large-M fallback for these two projections.

For a **single call from raw weights**, the decision changes. Direct BF16 decode won gate throughout the sweep and down through M=4096. Down was close at M=6144, where WMMA led by 1.2% including repacking. WMMA led by 5–10% at the two largest down sizes. The exact crossover between tested sizes is unknown.

## Compare the same work

We ran both paths on an AMD Radeon AI PRO R9700 (gfx1201) with FlyDSL 0.4.1 and PyTorch 2.13.0+rocm10.1.0. Each projection has 89,128,960 weights. Down uses (N,K) = (5120,17408) and gate uses (17408,5120). The input is an M × K FP8 E4M3FN matrix and the result is M × N BF16.

The [RDNA 3 fallback](../../../../../rdna3/w4a16/02-dequant-matmul/README.md) already has BF16 activations. For W4A8 we time the FP8-to-BF16 cast. The [decoder](../../large_decode.py) gives each thread a K16 group, applies both scales and stores BF16 weights. Then `torch.mm(A_bf16, W_bf16.T, out=out)` consumes a transposed view. Both workspaces are preallocated and refilled every call.

- **Prepared panels** model reuse across batches. Both paths start from identical 4D weight and scale panels. The [fused kernel](../../solution.py) decodes inside WMMA tiles, applies the block scale to each K16 partial and applies the tensor multiplier at the store.
- **Raw checkpoint** includes every layout conversion on each graph replay. The WMMA pipeline repacks the weights and scales. The BF16 kernel decodes adjacent nibbles directly, so it can skip repacking.
- **Cached BF16** keeps a dense weight copy across calls and still converts A. The separate `mm_only` measurement starts with both operands in BF16. These diagnostics show how much time is available to save by optimizing conversion.

![Ratios of measured BF16 and fused pipeline times at seven M values.](../../../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/large.svg)

## Timings

All columns below are median milliseconds. Read the first two timing columns together for repeated inference and the next two for a single use of a checkpoint. The [full CSV](comparison.csv) includes microseconds, quartiles, individual stage measurements, effective TFLOP/s, tile configuration and register counts.

| Projection | M | Fused panels | BF16 panels | Fused raw | BF16 raw | Cached BF16 + cast | mm only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 1024 | 1.249 | 1.982 | 2.989 | 1.991 | 1.621 | 1.400 |
| Down | 2048 | 2.565 | 3.276 | 4.357 | 3.284 | 2.968 | 2.580 |
| Down | 3072 | 3.758 | 5.028 | 5.570 | 5.034 | 4.702 | 4.040 |
| Down | 4096 | 5.022 | 6.369 | 6.828 | 6.388 | 6.043 | 5.205 |
| Down | 6144 | 7.584 | 9.387 | 9.287 | 9.400 | 9.108 | 7.888 |
| Down | 8192 | 10.121 | 12.401 | 11.798 | 12.424 | 12.153 | 10.566 |
| Down | 8196 | 10.064 | 12.876 | 11.734 | 12.941 | 12.644 | 11.081 |
| Gate | 1024 | 1.209 | 1.576 | 2.984 | 1.594 | 1.291 | 1.225 |
| Gate | 2048 | 2.577 | 2.918 | 4.420 | 2.954 | 2.672 | 2.529 |
| Gate | 3072 | 3.871 | 4.305 | 5.740 | 4.307 | 4.034 | 3.795 |
| Gate | 4096 | 5.211 | 5.609 | 7.022 | 5.696 | 5.397 | 5.067 |
| Gate | 6144 | 7.831 | 8.625 | 9.593 | 8.612 | 8.411 | 7.881 |
| Gate | 8192 | 10.412 | 11.192 | 12.129 | 11.448 | 11.310 | 10.642 |
| Gate | 8196 | 10.608 | 11.409 | 12.308 | 11.738 | 11.520 | 10.915 |

## Where the work goes

A separate decode exposes 5,570,560 independent K16 groups and writes a **170 MiB** BF16 workspace. At M=8196 casting A also writes 272.13 MiB on down or 80.04 MiB on gate. The dense multiply then reads both operands. Fusing removes those workspaces, but different M tiles can decode the same weight again. With a 256-row tile, 8192 rows require 32 such tiles. These are logical accesses. Cache hits can keep repeated loads off DRAM, and the timings alone cannot isolate the cost of dequantization.

At M=8196 the separate decoder took about 0.39 ms on both projections. Casting A took 1.36 ms on down versus 0.47 ms on gate. BF16 torch.mm alone took 11.08 and 10.91 ms respectively. Fused WMMA finished the entire prepared operation in 10.06 and 10.61 ms. Even keeping a dense BF16 weight copy did not beat WMMA with FP8 activations in these runs.

The tuned down schedule at M=8196 used the 256 × 128 tile for the first 8192 rows and a second launch for four rows. Gate favored one launch with a 128 × 128 tile. The small timing reversal between M=8192 and 8196 on down is within the variation of the runs. A four-row tail need not cost a whole additional row of large tiles.

## Tuning and correctness

Of 363 shape and schedule trials, 314 passed the resource checks and 49 were rejected for spills. All 16 decoder variants passed the spill audit. The [WMMA sweep](../../tune_large.py) screens tile sizes, wave geometry, operand staging, K depth, traversal order, cache modifiers and LDS layout. The [trial log](trials.csv) records three measured replays after six warmups. The selector rejects candidates with SGPR or VGPR spills, private storage or scratch operations. The [comparison](../../compare_large.py) retimes each shape’s three fastest eligible schedules over seven replays with a fresh seed. At M=8196 a fourth candidate splits at 8192 and uses the [audited 16-row schedule](../audit.csv) for the final four rows. The `split_row` column is zero for a single launch. The decoder sweep measures 64, 128, 256 and 512 threads per block separately for each layout. See the [decoder ISA audit](decoder.csv).

Final timing uses HIP events, three warmups and 15 measured graph replays per path, with randomized path order each round. Reported stage times were measured separately and need not sum to pipeline latency. Timings exclude host compilation and allocation. Inputs are seeded synthetic tensors. Each decoder variant is checked against all independently decoded checkpoint weights. Every finalist and final pipeline is checked over the complete output against a BF16 multiply of those weights. Across 14 shapes each path matched 738,287,616 BF16 output values. The fixtures use half-integer activations, scale codes 48–64 and tensor multiplier 0.75. They permit exact BF16 comparisons. Other scales can produce different rounding because the separate path rounds scaled weights before multiplication.

The table records the original large-M trial. The [current tuning pass](../../../../../../../../../experiments/nvfp4-rdna4/auto-width/course/README.md) includes M=1024, 2048, 4096 and 8192. Loading a historical tile now derives the copy width from that geometry, so its timing can change.

## Use a measured schedule

From the lesson directory, pass the exact schedule explicitly. The benchmark helper reads the CSV once per lookup, so keep this step outside the timed loop. It raises `KeyError` for an unmeasured shape.

```python
from compare_large import measured_schedule
from solution import matmul_nvfp4_repacked

config = measured_schedule(a.shape[0], weights.channels, a.shape[1])
out = matmul_nvfp4_repacked(a, weights, config=config)
```

## Reproduce

From the repository root, run the sweeps sequentially with an otherwise idle GPU. The scripts write here and leave lesson defaults unchanged.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul
pixi run --locked python "$lesson/tune_large.py"
pixi run --locked python "$lesson/compare_large.py"
pixi run --locked python "$lesson/audit_decode.py"
python3 tools/draw_nvfp4_large.py
```

[WMMA lesson](../../README.md) · [Original roofline](../README.md)
