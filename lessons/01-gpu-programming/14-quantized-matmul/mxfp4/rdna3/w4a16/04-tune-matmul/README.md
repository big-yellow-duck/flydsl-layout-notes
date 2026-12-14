# 04 · Tune MXFP4 matmul across M

Each fused workgroup decodes the packed B slice it needs for BF16 WMMA. Workgroups covering different rows of A read the same weights. Increasing the M tile lets more rows share one decode. A separate decode can reuse the result across all M rows, at the cost of writing and reading a dense BF16 weight matrix. [Fused B staging](../03-fused-dequant-matmul/README.md) · [Separate decode and matmul](../02-dequant-matmul/README.md)

## Follow one B slice at M=512

Use Quark Qwen down with `(M,N,K) = (512,5120,17408)`. The row-major inputs are BF16 `A[512,17408]`, packed `b_packed[5120,8704]`, and E8M0 `b_scales[5120,544]`. Follow channels 0–63 and K positions 32–63 of logical `W[N,K]`.

![The same B slice is decoded by 32 workgroups with 16-row M tiles and two workgroups with 256-row M tiles.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-tune-matmul/reuse-across-m-tiles.svg)

1. **Select the workgroup.** The `16×64×32` default covers 16 activation rows per workgroup. All 32 M tiles need this B slice. The `256×128×32` tile needs two M tiles, covering rows 0–255 and 256–511. The slice lies in the first N tile and second K stage for both configurations.
2. **Decode and stage B.** For channel 0, the second K stage starts at packed byte `b_packed[0,16]` and uses scale `b_scales[0,1]`. The exercise fills every packed byte with `0x22`, so both nibbles encode 1. Scale byte 128 doubles the weights in this group for every even channel. The tuned block's eight waves cooperate to decode the slice into LDS and use it in WMMA. Each lane stages `128 × 32 / 8 / 256 = 2` eight-weight words, down from `64 × 32 / 8 / 32 = 8` in the default.
3. **Use the slice in the output.** Every A row selects K=32. The second M tile also selects K=31, where scale byte 126 halves the weight. Channel 0 therefore gives `C[0,0] = 2.0` and `C[256,0] = 2.5`. Channel 1 uses scale byte 127 at K=32, so the corresponding outputs are 1.0 and 1.5.

The tuned configuration uses one wave group, `2×4` wave32s, and one K split. The fused launch bridge uses these settings to form an 80-block grid of 256 threads per block. Each block goes through all 544 K stages for its own output tile. [Fused launch bridge](../03-fused-dequant-matmul/solution.py)

```python
# Launch geometry from the fused bridge for one wave group and one K split.
grid = (fx.ceildiv(m, GROUP_TILE_M) * fx.ceildiv(n, GROUP_TILE_N), 1, 1)
block = (32 * WAVES_M * WAVES_N, 1, 1)
```

## Compare tile and pipeline costs

The fused launcher and these timing tables use lesson 03's LDS layout. Lesson 05 applies padding and row swizzling to these launch settings. [LDS bank conflicts](../05-lds-bank-conflicts/README.md)

At M=128, the sweep changes one setting at a time from the `16×64×32`, one-wave, four-split default. A taller M tile reduces the number of workgroups decoding the slice. A larger K stage reduces the number of iterations over K. More waves distribute the stage's work among more lanes. The timings include the entire GEMM.

| Single change at M=128 | Down ms | Gate/up ms |
| --- | ---: | ---: |
| Default | 5.716 | 10.903 |
| M tile 16 → 64 | **1.713** | **3.526** |
| K stage 32 → 64 | 3.496 | 6.777 |
| One wave → four waves along N | 5.910 | 10.149 |

Increasing the M tile made the biggest difference in these controls. At M=512 on down, the eight-wave `256×128×32` schedule took 2.969 ms, compared with 23.007 ms for the default and 3.306 ms for the earlier tuned four-wave `128×128×32` schedule.

For the eight-wave `256×128` tile, K=32 and K=64 use 28 and 52 KiB of LDS per block, respectively. Those totals include the eight BF16 padding elements in each A row and the dense staged B. The schedules were close at M=256. The K=32 schedule won on both projections at M=512, 1024, and 2048.

The sweep uses the original Quark down `(N,K) = (5120,17408)` and merged gate/up `(34816,5120)` weights on Radeon 8060S (`gfx1151`). Each graph starts with the same packed weights, scales, and BF16 activations and runs through BF16 output. The two-launch path runs the lesson 02 decoder then `torch.mm` on every call. Its dense BF16 buffer is 170 MiB for down and 340 MiB for gate/up. The reported times are GPU-event medians from two activation seeds with seven shuffled batches each. Every variant passes a full output check against decoded weights with FP32 accumulation, plus graph replay with packed signs flipped and restored. [Benchmark](../../../../../../../experiments/mxfp4-w4a16-optimization/benchmark_large_tiles.py) · [Raw configs and samples](../../../../../../../experiments/mxfp4-w4a16-optimization/results/large-tiles-gfx1151.json)

| M | Down best fused ms | Down two-launch ms | Gate/up best fused ms | Gate/up two-launch ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **0.415** | 1.845 | **0.885** | 3.570 |
| 16 | **0.427** | 1.891 | **0.922** | 3.653 |
| 32 | **0.453** | 1.917 | **0.940** | 3.670 |
| 64 | **0.522** | 1.939 | **1.053** | 3.718 |
| 128 | **0.805** | 2.074 | **1.794** | 3.969 |
| 256 | **1.581** | 2.772 | **3.345** | 5.110 |
| 512 | **2.969** | 3.508 | **6.230** | 6.735 |
| 513 | 4.514 | **3.878** | 8.498 | **7.625** |
| 768 | 4.865 | 4.875 | 9.423 | **8.912** |
| 1024 | 6.297 | **5.837** | 12.487 | **11.289** |
| 2048 | 12.708 | **10.840** | 25.196 | **21.655** |

Both projections favor fused at M=512 and two launches at M=513. At M=768, down is near parity with about 0.010 ms between the medians. Gate/up still favors two launches.

## Dispatch by activation rows

Use a fused schedule through M=512, then use two launches. The measured points anchor this policy for these two projections on `gfx1151`. `select_config((m,n,k))` returns a fused `Config` or `None` to select the two-launch path. Within the fused range, use the smallest measured power-of-two M bucket that covers `m`, with one bucket for M=1–16.

| M bucket | Down group tile / waves / K splits | Gate/up group tile / waves / K splits |
| ---: | --- | --- |
| ≤16 | `16×64×64` / `1×4` / 2 | `16×128×64` / `1×4` / 2 |
| 32 | `32×64×64` / `1×4` / 2 | `32×64×64` / `1×4` / 2 |
| 64 | `64×32×32` / `1×1` / 1, two groups along N | `64×64×64` / `1×2` / 2 |
| 128 | `128×128×32` / `1×4` / 1 | `128×128×64` / `1×4` / 1 |
| 256, 512 | `256×128×32` / `2×4` / 1 | `256×128×32` / `2×4` / 1 |
| >512 | Two launches | Two launches |

Tile dimensions are M rows × N channels × K values per stage. The wave dimensions are M × N within each group. Down at M=64 uses two independent one-wave groups side by side, so the whole workgroup covers 64 columns. All fused schedules stage B through LDS. Through the M64 bucket, A is staged in registers. The M128 and larger buckets stage both operands in LDS.

## Override B placement

Pass an explicit `config=replace(config, right_in_registers=True)` to `matmul_mxfp4_tuned` to run a fused schedule with direct B. That bypasses bucket selection and works for any shape accepted by the fused launcher. With no override, the existing selection still chooses between a fused schedule and separate decode plus matmul. The practice and solution include both kernels. [Matched placement benchmarks](../../../../../../../experiments/mxfp4-w4a16-optimization/results/right-in-registers-gfx1151.md)

## Practice

Fill in the two assignments in the starter. The schedule table and both launch paths are supplied. [Practice](practice.py) · [Worked solution](solution.py)

1. Set `fused_m_limit` to the last M that the policy assigns to fused matmul, 512.
2. Set `m_bucket` to the smallest power of two at least as large as `m`, with a floor of 16. `1 << (m - 1).bit_length()` computes the power of two. For M=17, use bucket 32.

The checker tests bucket boundaries and compares every BF16 output for down at M=512 and gate/up at M=513. Both fixtures produce `C[0,0] = 2.0` and `C[256,0] = 2.5`. The checker also verifies a guard after the output allocation.

```bash
mxfp4=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16
pixi run python "$mxfp4/04-tune-matmul/practice.py"
pixi run python "$mxfp4/04-tune-matmul/solution.py"
```

To repeat the timing sweep, fetch the checkpoint byte dumps and run the benchmark with the same environment.

```bash
experiment=experiments/mxfp4-w4a16-optimization
pixi run python "$experiment/fetch_qwen38_quark_linears.py" /tmp/qwen38-quark-weights
pixi run python "$experiment/benchmark_large_tiles.py" \
  --weights /tmp/qwen38-quark-weights --output /tmp/mxfp4-tile-sweep.json
```

## Revision question

At M=513, how many M workgroups decode the same B slice with a 256-row tile? How many times does the two-launch path decode the slice?

<details><summary>Answer</summary>

Three M tiles cover rows 0–255, 256–511, and row 512. Each fused workgroup covering the slice decodes it for its own M tile. The separate decoder writes the slice once into global BF16 storage for the matmul to use across all 513 rows.

</details>

[Previous · Fuse MXFP4 decode](../03-fused-dequant-matmul/README.md) · [MXFP4 W4A16](../README.md) · [Next · Remove LDS bank conflicts](../05-lds-bank-conflicts/README.md)
