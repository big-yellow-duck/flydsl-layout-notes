# RDNA 4 NVFP4 · WMMA optimization trials

This is the measurement history for [W4A8 lessons 03–07](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/README.md). Each optimization needs a repeatable benefit over its control to enter the course. A gain for one geometry can justify an option even when another geometry wins the subsequent tuning pass.

## Load width and workgroup size

The [per-lesson sweep](auto-width/course/README.md) applies automatic weight loads from lesson 01 onward. This log retains the earlier timings and reconstructs their original controls with [reproduce.py](reproduce.py).

The [automatic width experiment](auto-width/README.md) keeps lesson 07's panels and removes the paired-load flag. The 14 tuned presets produce the same instructions. For other shapes, N64 K32 offers only 64 paired loads. At M=96 a 128-thread group spilled with that stage. Switching to a 96 × 64 output tile and K64 gave each of the 128 threads a pair and each lane 48 accumulators. The comparison isolates the tile change from the load width change.

[Independent tuning of both LDS load widths](auto-width/retune/README.md) found that 128-bit loads won at M=256, 384, 1024 and 2048 on both projections. The fastest schedules reduced raw time by 1.47–4.38% versus the best 64-bit schedules.

## Wider loads for direct register staging

The [lane layout experiments](lanes/README.md) regrouped two or four K16 words per lane while keeping one weight panel for both staging paths. Four words per lane enabled 128-bit direct loads. After tuning, prepared M=1 and M=16 times were within 0.02% of lesson 07. At gate M=8192, raw checkpoint to output took 4.67% longer. Keep the original layout.

## What we tried

All figures are from Radeon AI PRO R9700 (gfx1201) with FlyDSL 0.4.1. The original kernel already prefetched the next tile into registers. Down denotes (N,K) = (5120,17408) and gate denotes (17408,5120). The changes below were screened independently against lesson 01. Times are µs.

| Trial | Observation | Decision |
| --- | --- | --- |
| [Column-sized partials](patches/column.patch) | At gate M=4096 the prepared median fell from 4849.726 to 4617.804 and the raw pipeline fell from 6655.422 to 6440.181. At down M=4096 prepared time rose from 4851.405 to 5073.246. | Retune the down tile. Lesson 04 uses column scaling for every WMMA configuration. |
| [Explicit FP32 pairs](patches/pairs.patch) | The compiler generated dual scalar FMAs and zero packed FMA instructions. Gate M=4096 improved slightly but column-sized partials won by more. Down M=4096 regressed from raw input. | Archive. The requested vector arithmetic did not force packed ISA. |
| [Decode before current WMMA](patches/early.patch) | Storing the next decoded stage in registers raised VGPRs from 208 to 226 on down M=4096. The prepared median rose to 4924.686. Gate also slowed. | Archive. This tested eager register decode for LDS-staged B. |
| [Double buffering with runtime offsets](patches/double.patch) | On both large geometries the compiler spilled. On down M=128 the prepared timings sometimes improved but raw inputs lost on all three seeds. | Reject these settings. Revisit smaller tiles with compile-time slot rotation. |
| [Explicit packed addressing](patches/offset.patch) | Computing the packed coordinates per lane reduced some addresses to simpler slices. At gate M=8192 it saved five VGPRs but lost on both timings across all three seeds. | Archive. Keep the tiled copies. |
| [Scale cache policy 2](patches/cache2.patch) and [policy 4](patches/cache4.patch) | Changing only scale buffer loads produced mixed results across seeds and projections. Neither policy beat the original consistently on both timings. | Archive. Keep the existing weight policy for scales. |

[Arithmetic trials](results/arithmetic.csv) · [Staging and cache trials](results/staging.csv)

## Can retuning make column scaling win on down projection?

The [paired sweep](column_sweep.py) starts with the archived single-pass kernel and forces its compile-time `narrow` branch on and off. Each version gets the same 24 configurations at N=5120 and K=17408. Workgroups of 256 × 128, 128 × 128 and 128 × 256 use 4 × 2, 2 × 2 and 2 × 4 waves respectively. Each wave still computes 64 × 64 outputs. In the [results](results/column_sweep.csv), `k` is the stage depth, `u` is K unrolling, `t` is M traversal grouping, `s` selects padding with swizzling, `p` enables paired loads and `b` counts LDS buffers. The `solution` row uses the original lesson 07 down preset.

Screen at M=4096 with seed 809. Take each strategy’s two fastest prepared and two fastest raw configurations, then test both strategies on the union at M=4096 and 8192 with seeds 41, 307 and 929. Both strategies use a single output tile per workgroup. This comparison addresses whether to enable column scaling unconditionally. A persistent grid that loops over multiple output tiles would be a separate experiment.

**Retuning changed the winner on down projection.** The original 256 × 128 K64 preset with swizzled padding still slowed down by 4.5–4.9% with column scaling at fixed geometry. The fastest column configuration used 128 × 128 K64, 2 × 2 waves, M traversal group 4, K unroll 1, paired weight loads, plain padding and one LDS slot for both operands. It used 248 VGPRs with zero spills. At the same settings the full-tile kernel spilled one VGPR. Its best spill-free finalist used swizzled padding instead.

| M | Input | Original lesson 07 preset (µs) | Best full tile (µs) | Best column (µs) | Latency reduction vs best full tile |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4096 | Prepared | 5046.047 | 4956.367 | 4800.085 | 3.15% |
| 4096 | Raw | 5187.849 | 5126.128 | 4953.207 | 3.37% |
| 8192 | Prepared | 10118.496 | 10045.736 | 9705.892 | 3.38% |
| 8192 | Raw | 10248.938 | 10171.617 | 9823.335 | 3.42% |

The ranking held on all three confirmation seeds. These are medians across the seeds. The table compares independently tuned schedules, so the difference includes the change to LDS layout. Lessons 04–07 use the following down preset at both sizes. Column scaling is unconditional in each lesson.

```python
config = NvFp4GemmConfig(
    128, 128, 64, 2, 2, traversal_group_m=4, k_unroll=1,
    left_in_registers=False,
)
out = matmul_nvfp4_repacked(a, weights, config=config)
```

## Why keep configurable LDS buffering?

The [original sweep](results/retune.csv) used the [MXFP4-style slot rule](patches/slots.patch) with column scaling restricted to selected tiles. When unrolling covers a whole slot cycle, the slot index is constant for each unrolled step. The name `128x128x32_2` means M128, N128, K32, two LDS slots. Here `solution` denotes the incoming preset with one slot. We screened six geometries and two slot counts per shape with seed 617 and [confirmed finalists](results/confirm.csv) on seeds 73, 121 and 345.

In that original sweep at down M=512, one K32 slot took 682.687 prepared and 2461.146 from raw input. Two took 632.007 and 2396.186 at fixed geometry. Lesson 05 exposes that option. Retuning selected one K64 slot with paired loads at 602.367 and 2367.745. Lesson 06 carries that preset into both M=512 projections. At M=4096 two K32 slots improved the 256 × 128 tile but failed to establish a consistent advantage over the existing K64 winner on both projections.

## Verification with column scaling on every tile

[Matched runs](results/columns.csv) compare the original single-pass kernel (`solution`) with the unconditional column loop (`columns`) on both projections for M = 1, 16, 128, 512, 4096 and 8192. [The benchmark](verify_columns.py) uses seeds 173, 421 and 859. For M=128 this first pass kept the original geometry. The M=1 gate case restores the inherited single-wave preset missing from the archived kernel. All 12 updated shapes matched the complete control output and passed the spill and scratch checks. Each row below reports the median across the seeds in µs.

| Down projection | Original prepared | Updated prepared | Original raw | Updated raw |
| --- | ---: | ---: | ---: | ---: |
| M=4096 | 4995.766 | 4760.444 | 5162.608 | 4903.925 |
| M=8192 | 9923.572 | 9503.968 | 10088.254 | 9643.890 |

The updated down schedules combine column scaling and a new tile. Large gate already used column scaling and its prepared medians changed by less than 0.2%. At M=1 and 16 the short prepared timings varied widely, so we draw no speedup conclusion from those runs. Raw times changed by less than 1%. The separate dot path is unchanged.

At M=512, `previous`, `k32_1`, `k32_2` and `k64_1` use lesson 06’s column loop and the same tensor preparation. On down projection, changing K32 from one to two slots reduced the prepared time from 682.566 to 629.886 µs and the raw pipeline from 2457.303 to 2389.262 µs. K64 with one slot measured 611.966 and 2384.342 µs. The small raw margin over K32 reflects the cost of preparation.

### Retuning M=128

At M=128, switching the gate kernel to column scaling at the original geometry raised its prepared time from 179.601 to 187.082 µs. The [follow-up sweep](results/columns_128.csv) tested 16 schedules per projection with seed 911. The candidate name gives the square tile width, K depth, whether A stays in registers, K unroll and M traversal group. K64 candidates use paired weight loads. Each tile uses 2 × 2 waves. We confirmed the two fastest choices per metric and the controls with seeds 101, 337 and 643.

| Gate at M=128 | Prepared (µs) | Raw (µs) | VGPRs | Spills |
| --- | ---: | ---: | ---: | ---: |
| Archived full tile | 182.962 | 327.203 | 101 | 0 |
| Column scaling with the original tile | 188.443 | 336.604 | 97 | 0 |
| Column scaling with 128 × 128 K64 | 167.761 | 317.204 | 249 | 0 |

Lesson 04 and its successors select `128_k64_reg0_u1_t4` for M=128 gate. It beat the original schedule on both metrics for all three seeds. The `stages_` rows repeat each finalist using lesson 06’s tensor preparation. Down keeps the original 64 × 64 K64 geometry. Its raw medians were 334.163 µs before and 334.404 µs after switching the loop. The other tested geometries showed no consistent advantage on both metrics.

## Original comparison before applying column scaling to every tile

[Final trials](results/final.csv) compare the original lesson 01 kernel (`solution`), the retuned lesson 06 kernel (`narrow`) and lesson 07 (`single`). The last two have identical WMMA code. The new preparation pass combines nibble permutation, panel placement, padding and scale placement for aligned device weights. The raw pipeline includes all preparation on every replay. The prepared graph reuses the same input panels for every method and isolates GEMM performance.

| Projection | M | 01 panels | 06 panels | 07 panels | 01 raw | 06 raw | 07 raw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 128 | 195.842 | 194.562 | 194.762 | 1966.741 | 1971.461 | 333.324 |
| Gate | 128 | 181.322 | 180.242 | 181.482 | 1953.301 | 1957.061 | 326.523 |
| Down | 512 | 683.168 | 620.847 | 617.087 | 2478.066 | 2416.106 | 773.088 |
| Gate | 512 | 643.007 | 598.687 | 600.446 | 2423.826 | 2396.225 | 750.168 |
| Down | 4096 | 4911.011 | 4924.892 | 4916.531 | 6729.310 | 6715.750 | 5065.573 |
| Gate | 4096 | 4869.851 | 4687.249 | 4665.448 | 6689.310 | 6510.348 | 4805.770 |
| Down | 8192 | 9877.143 | 9880.263 | 9885.063 | 11619.322 | 11605.681 | 10035.505 |
| Gate | 8192 | 9977.144 | 9519.180 | 9553.340 | 11647.523 | 11209.957 | 9688.421 |

The largest gains from single-pass packing apply when weights change. Repeated inference can already prepare once. The earlier [large-M comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/results/large/README.md) used the older preparation path. The new sweep below includes single-pass packing.

## Row splitting at M=8196

[The experiment](row_tail.py) compares the default M=8196 split with a single grid using the same bulk tile and with retuned single-grid schedules. The [recorded HIP graph counts and timings](results/row_tail.csv) were measured with explicit slices before the split was made the default. The benchmark now calls the public launcher once and lets it choose the same two schedules. All paths use the same lesson 07 code and identical tensors within a seed.

| Projection | Input | Split 8192 + 4 (ms) | One grid, same tile (ms) | One grid, tuned (ms) | Tuned latency vs split |
| --- | --- | ---: | ---: | ---: | ---: |
| Down | Prepared | 9.582 | 9.792 | 9.752 | +1.78% |
| Gate | Prepared | 9.587 | 9.728 | 9.660 | +0.76% |
| Down | Raw | 9.741 | 9.918 | 9.891 | +1.54% |
| Gate | Raw | 9.743 | 9.867 | 9.801 | +0.60% |

The prepared graphs contain two WMMA kernels for the default split and one for the single-grid alternatives. The raw graphs add one shared preparation step per replay. In the one-grid path, 65 row tiles cover 8196 rows. Only four rows of the last 128-row tile are valid. The output buffer bounds protect the remaining rows, but the waves still issue matrix instructions. The timings include this padded work and therefore cannot isolate dispatch overhead.

We screened ten single-launch configurations per projection on seed 409. We varied traversal grouping, M tile size, LDS layout, K unroll and K32 double buffering. We rechecked the two fastest candidates per metric, the unchanged large tile and the split control on seeds 19, 277 and 673. The table reports the median across these three seeds. Single-launch finalists were close, so small differences between traversal groups may vary by run.

Lessons 04–07 use the M=8192 preset for the first 8192 rows and the M=16 preset for the final four. The bulk tile uses 128 × 128 K64 with traversal group 4 for down and 1 for gate. The skinny WMMA tile covers 16 rows. The tuned alternatives in `SINGLE_LAUNCH_PRESETS` use traversal group 16 for down and 2 for gate. Both bulk and single-grid kernels used 248 VGPRs for down and 249 for gate. The tail kernels used 94 and 92 VGPRs respectively. None spilled or used scratch. Each tested output matched the complete split result and an independent CPU sample. The CSV’s `tail` row records the smaller kernel’s separate ISA audit. The `split` row records the large kernel’s resources and the time for both launches.

Run `row_tail.py --check-only` on the R9700 to check the inherited splits at M=260, 1028 and 2052, one launch at M=8192 and two at M=8196 for both projections. The test also verifies one launch for each explicit M=8196 single-grid override. An additional global split-K case checks that clearing the counters adds a HIP memset node and keeps the graph at one kernel. Each case checks the entire result and guard rows over four replays.

## BF16 comparison after single-pass packing

In the [14-case rerun](results/bf16.csv), fused WMMA won on both projections at M = 1024, 2048, 3072, 4096, 6144, 8192 and 8196, with either prepared panels or raw checkpoints. For example, these are the GPU medians in ms at M=8196.

| Projection | Prepared WMMA | Panel decode + BF16 mm | Raw WMMA | Raw decode + BF16 mm |
| --- | ---: | ---: | ---: | ---: |
| Down | 9.606 | 12.879 | 9.717 | 12.889 |
| Gate | 9.940 | 11.529 | 10.113 | 11.683 |

The [rerun](compare_bf16.py) keeps the original graph timing and exact full-output checks. It uses seed 917 and lesson 07’s M=4096 schedule below 8192, then its exact M=8192 and M=8196 presets. The `split_row` field is 8192 for both M=8196 cases and zero for the single-grid cases. Each BF16 path selects the fastest of four decoder block sizes and includes casting FP8 activations. The CSV also reports the cost of using an already expanded BF16 matrix separately. The result supports keeping fused WMMA for these shapes on R9700.

## Method and reproduction

The experiment builds local copies of the original kernel and benchmark fixture from Git revision `8d57d39621bccca6283f978c4d7c0a815c0547c2` in a temporary directory. The patches preserve each measured variant, including changes that never entered a lesson. Run from the repository root with that revision available. Omit the trial names to rerun all groups. The script replaces the corresponding result CSVs.

```bash
pixi run --locked python experiments/nvfp4-rdna4/reproduce.py arithmetic staging
pixi run --locked python experiments/nvfp4-rdna4/reproduce.py retune confirm final
pixi run --locked python experiments/nvfp4-rdna4/compare_bf16.py
pixi run --locked python experiments/nvfp4-rdna4/row_tail.py --check-only
pixi run --locked python experiments/nvfp4-rdna4/row_tail.py
pixi run --locked python experiments/nvfp4-rdna4/column_sweep.py
pixi run --locked python experiments/nvfp4-rdna4/verify_columns.py
pixi run --locked python experiments/nvfp4-rdna4/verify_columns.py --tune-128
```

Each condition uses the same synthetic activations, checkpoint bytes, K16 scales and tensor multiplier within a seed. The arithmetic, staging and final groups use seeds 23, 107 and 919. The benchmark captures each path as a HIP graph, shuffles replay order each round and takes the median of 15 GPU event timings after three warmups. The tables report medians across seeds. Each graph checks a sample against CPU checkpoint decoding and the whole BF16 output against its control. Blank timing fields indicate rejected assembly with spills or scratch storage. Instruction counts are static sites in the WMMA binary. They do not include the separate preparation kernel.
