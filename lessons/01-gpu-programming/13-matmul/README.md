# 13 · Optimize BF16 matrix multiplication

Every stage exposes `matmul_bf16(a, b, out=None, ...)`, with optional arguments passed by keyword. The launcher infers M,N,K, validates that stage's supported shapes and layout, allocates output if omitted, and returns it. Configurable stages accept `config=Config(...)`. Their `_matmul_bf16` kernels are defined at module scope with explicit constexpr parameters, and `_launch_matmul_bf16` is the thin FlyDSL bridge. Unsupported calls raise a specific error. Split-K scratch is cached per config, shape, device, stream, and graph capture and is absent when `split_k=1`.

The twenty-five steps cover a naive dot product, a column-major B storage experiment, native four-row thread windows, LDS staging, vectorized copies, a matrix instruction, measured LDS bank-conflict reduction, interleaved loads with compute, buffer global access, separate operand staging plans, grouped block traversal, measured parameter tuning, single-kernel split-K for skinny outputs, independent wave tiles, synchronization scope, B cache policy, K-loop unrolling, LDS buffer depth, operand-specific memory paths, predicated tile edges, targeted M/N/K guards, mixed-width edge loads, direct B register staging, native checkpoint rows and wave dot products. Complete [lesson 12](../12-inspect-and-tune/README.md) first. Each stage has illustrated notes, a practice program, a worked solution, and a checker. Stage 12 asks you to complete two expressions in the direct A copy path.

Stages 00–08 retain the **M = N = K = 1024** comparison; stages 09–12 target declared skinny workloads with K=8192. Stage 13 extends the native view/copy path to arbitrary positive M,N,K with explicit predicates. A is row-major BF16. Stage 01 and stages 17–18 use column-major B. The remaining stages use row-major B. All tensors are on the GPU. Kernels accumulate in FP32 and write a BF16 matrix C implementing `C = A @ B`. There is no bias, activation, or alpha/beta scaling. Stage-01 B packing and all allocations are outside timing. Diagrams zoom into block tiles and thread fragments within this same workload; each stage states its tile dimensions.

From stage 04 onward, `staging_*` names describe the ownership shared by global-to-register loads and register-to-LDS stores. Separate operand plans use `a_staging_*` and `b_staging_*`; their thread slices are `a_thread_staging_copy` and `b_thread_staging_copy`. The staging registers are `a_staging_fragment` and `b_staging_fragment`. The `a_lds2reg_*` and `b_lds2reg_*` plans then load the compute operands from LDS.

| Stage | What it teaches | Block tile / threads |
| --- | --- | --- |
| [00 · Naive](00-naive/README.md) | Native global/tiled/block/thread views and one FP32 dot product per thread | 16×16 / 256 |
| [01 · Contiguous K access](01-coalesced-access/README.md) | Column-major B makes both per-thread K walks contiguous | 16×16 / 256 |
| [02 · Register tiling](02-register-tiling/README.md) | Select 4×1 thread output windows and reuse B | 16×16 / 64 |
| [03 · Shared memory](03-shared-memory/README.md) | Select native K windows, stage them in LDS, and synchronize | 16×16 / 64 |
| [04 · Vectorized copies](04-vectorized-copy/README.md) | Keep 4×4 thread accumulators; stage inputs with UniversalCopy128b | 64×64 / 256 |
| [05 · Matrix instructions](05-matrix-instructions/README.md) | Keep the stage-04 copy structure; derive A/B/C plans from WMMA and consume explicit K=16 slices | 64×64 / 128 |
| [06 · LDS bank conflicts](06-lds-swizzle/README.md) | Compare native swizzling and aligned padding with counter, ISA, and timing evidence | 64×64 / 128 |
| [07 · Interleaved loads](07-interleaved-loads/README.md) | Keep stage 06's padded tile; prefetch next globals while WMMA consumes current LDS | 64×64 / 128 |
| [07a · Buffer access](07a-buffer-access/README.md) | Buffer global loads/stores with the existing shared staging plan | 64×64 / 128 |
| [07b · Operand staging](07b-operand-staging/README.md) | Derive A/B copy ownership independently from contiguous K/N extents | 64×64 / 128 |
| [07c · Grouped traversal](07c-grouped-traversal/README.md) | Group block IDs along M to encourage B reuse through cache | 64×64 / 128 |
| [08 · Parameter tuning](08-parameter-tuning/README.md) | Single-stage tile/wave search, register reuse, and held-out paired PyTorch verification | 128×128 / 128 |
| [09 · Skinny split-K](09-split-k/README.md) | Split K across blocks; publish FP32 partials and finalize BF16 output in the same kernel | Shape-specific |
| [10 · Independent wave tiles](10-wave-local-tiles/README.md) | Map two physical waves to disjoint output tiles and LDS regions | Wide: 16×64 per wave / 64 threads |
| [10a · Synchronization scope](10a-synchronization-scope/README.md) | Narrow memory ordering and execution participants independently | Same geometry as 10 |
| [10b · B cache policy](10b-cache-policy/README.md) | Change a buffer-load hint while keeping addresses and ownership fixed | Same geometry as 10a |
| [10c · K-loop unrolling](10c-k-unrolling/README.md) | Unroll steady steps, cover the tail, and inspect register use | Same geometry as 10b |
| [11 · LDS buffer stages](11-lds-buffer-stages/README.md) | Alternate two LDS slots to reuse the publish barrier for reader protection | Same geometry as 10c |
| [12 · Operand paths](12-operand-paths/README.md) | Profile hipBLASLt; load A into WMMA registers when useful while retaining coalesced B staging | Shape-specific; default 32×64 / 64 threads |
| [13 · Edge safety](13-edge-safety/README.md) | Partition coordinate views with copy plans; predicate A/B/C, zero invalid inputs, and cover partial/empty split-K tiles | Any positive M,N,K; measured edge examples |
| [14 · Targeted M/N/K guards](14-targeted-guards/README.md) | Use buffer bounds for whole rows and guard A’s K tail, C’s N tail, and empty split-K stages | Matched edge comparison against stage 13 and Torch |
| [15 · Mixed-width edge loads](15-edge-load-widths/README.md) | Use 128-bit atoms for full chunks and 64/32/16-bit atoms for the suffix | Matched edge comparison against stage 14 and Torch |
| [16 · B register staging](16-right-register-staging/README.md) | Gather B columns into WMMA registers | Matched and tuned small-N comparison for BF16 and quantized operands |
| [17 · Native transposed B](17-native-transposed-b/README.md) | Read contiguous checkpoint rows and write logits in their final order | Qwen3-30B-A3B full and half heads on gfx1201 |
| [18 · Wave dot products](18-wave-dot/README.md) | Pair BF16 products and reduce FP32 lane sums with XOR shuffles | Seven single-row projections on gfx1201 |

Start with the [naive walkthrough](00-naive/README.md). Read each diagram's labels carefully: input values, storage offsets, thread IDs, and accumulator slots describe different things. Keep the same arithmetic and shape while changing one part of the implementation at a time. All stages use named `*_global_view`, `*_tiled_view`, `*_block_view`, and thread/fragment views instead of handwritten global storage offsets. Stages 00–02 select full-K input windows; stage 03 selects 16-wide K windows (64 in its 4×4 variant), stage 04 selects 64-wide windows, stages 05–07c select 64-wide windows. Changes in block size and instruction ownership are stated explicitly; they also affect resource usage.

Stage 09 tests all three split counts on `(16,1024,8192)`, `(32,1024,8192)`, and `(16,4096,8192)`. It has a dedicated skinny-shape benchmark, with one captured kernel per GEMM and no reduction/clear pass. The full-series benchmark retains the twelve 1024³ implementations.

Stage 08 additionally supports a separately tuned **(M,N,K)=(1024,4096,2048)** workload through its shape selector. The standard course benchmark keeps the original 1024³ comparison. See [stage 08](08-parameter-tuning/README.md) for per-shape configurations and verification.

## Read a tuning configuration

Stages 08–18 keep their workload presets in each lesson's `configs/` directory. An explicit `config=` takes precedence. Otherwise, the launcher looks up the exact `(M,N,K)` in the input GPU's `<gfx>_config.csv` presets, then in `default.csv`. Stages 13–16 also supply a general configuration for unlisted edge shapes. The earlier configurable stages require an explicit `Config` for an unlisted shape.

Both scripts embed the generated tables so they run independently of the CSV files. To update a preset, edit the CSV and regenerate from the repository root. [Contributor instructions](../../../CONTRIBUTING.md)

```bash
python3 tools/sync_matmul_configs.py
python3 tools/sync_matmul_configs.py --check
```

`group_tile_m` and `group_tile_n` give the output extent of one compute group.
`stage_k` gives the K extent processed per pipeline stage.
`waves_per_group_m` and `waves_per_group_n` arrange cooperating waves within
that group. In stages 08–09, one group covers the entire physical block.
From stage 10, `wave_groups_m` and `wave_groups_n` arrange independent groups
within a block. Multiplying each group tile dimension by its group count
gives the physical block extent.

`traversal_group_m` sets how many physical block rows the launch order
groups together. `split_k` sets the number of K partitions. For example,
`10_tile16x64_stagek16_waves1x1_groups1x2_traversalm1_splitk1` describes
two independent one-wave groups covering a 16×128 physical block.
Each lesson defines its shape defaults in its Python source.

[Stage 11](11-lds-buffer-stages/README.md) introduces `lds_buffer_stages`. Use `1` for one LDS slot per staged operand per group or `2` to alternate two slots. The default is `1`. Stages 11–16 accept `--lds-buffer-stages` in their standalone lesson CLIs.

`left_in_registers` and `right_in_registers` choose the operand staging routes
in stage 16. A config name includes `_br1` for B registers and `_lds2` for two LDS slots. Check
`config.lds_bytes` to see the size of the remaining operand tiles.

## Practice workflow

From the repository root:

```bash
pixi run python lessons/01-gpu-programming/13-matmul/00-naive/practice.py
pixi run python lessons/01-gpu-programming/13-matmul/00-naive/solution.py
pixi run gpu-check
```

The starter is intentionally unfinished and reports `Practice not finished: ...`. Complete its two TODOs and compare with its solution before continuing to the next stage. Stages 00–08 check the entire 1024×1024 output with trace and seeded random inputs, against an untimed CPU FP32 reference computed from the quantized BF16 inputs and rounded to BF16. Sixteen trailing sentinels check for stray writes. The 1024³ trace checkpoint is `[3, -6, -1, -3]` for the first four outputs in row 0. Each walkthrough specifies the numerical tolerances.

Stages 00–03 use a 64×64 grid of 16×16 output tiles. Stage 04 follows the shared-memory 4×4 variant: a 16×16 grid of 64×64 output tiles with 16 K stages of width 64. Stages 05–07c use a 16×16 grid of 64×64 output tiles, four waves per block, and 16 K stages of width 64, consumed through four explicit K=16 inner steps. The standard LDS kernel uses 64 K stages of width 16. These kernels assume complete tiles and contiguous storage. Stage 13 adds partial tiles for contiguous inputs; general strides remain future work.

## Compare the stages

Lesson solutions and completed practice run their correctness checks. Use `pixi run matmul-bench --stage 00-naive` to time a single solution, or add `--practice` to time your completed exercise. Later stages have their own `tune.py` scripts. Each tuner sends a JSON report to stdout and progress messages to stderr, so you can save results with shell redirection.

The benchmark runs all twelve **GPU** kernels and **GPU `torch.matmul`** on identical logical BF16 inputs and a preallocated BF16 GPU output. The full-series benchmark groups kernels by physical B layout and runs a GPU PyTorch baseline for each group. Each JSON row includes `right_layout` and `b_stride`; compare a kernel against the PyTorch row in its matching layout group. It verifies each implementation before timing. CPU arithmetic is only the untimed correctness reference. The PyTorch baseline uses `torch.matmul(a, b, out=c)` with both inputs and `out` on `device="cuda"` through ROCm.

```bash
pixi run matmul-bench
# Explicit alternative when GPU events are unavailable on the host:
pixi run matmul-bench --timing host
```

The fixed shape is 1024×1024×1024 for every row. B packing is excluded from timing. A row-major baseline and a column-major baseline are separate records; their timings can differ. The stage-01 storage experiment teaches contiguous K accesses within each thread, not coalesced input requests across lanes. All implementations get three warm-up launches before timing, which also excludes compilation. The result is the median of five batches of 20 launches using warm repeated buffers. `--repeats` changes the number of launches per batch, not the problem shape. The reported operation count is `2*M*N*K`, and effective TFLOP/s is this count divided by elapsed seconds and 10¹².

Default `auto` timing tries GPU events, then retimes every compared implementation with synchronized host batches if any median is unavailable. The output reports the requested and actual timing method and the reason for fallback. Both rows in a lesson always use the same method.

Explicit `--timing gpu-event` uses GPU events on the current/default stream without fallback. Zero median event duration produces `ms: null`, `effective_TFLOP_s: null`, and an unavailable status. It never becomes infinite throughput or a pass/fail performance assertion. On the tested gfx1151 setup, events can report zero even for completed GPU work.

Explicit `host` timing uses a monotonic CPU clock around GPU launches, with GPU synchronization before and after each batch. **Computation still runs on the GPU.** This measurement includes Python dispatch, launch gaps, and batch synchronization, so it measures host-observed execution cost rather than isolated device time. Compare rows only under the same timing method and rerun to assess variation. The output records the GPU, architecture, versions, method, and scope; it prints no automatic winner.

The fixed 1024³ harness has not identified Torch's selected library solution. The separate [skinny-shape investigation](../../../experiments/torch-strategy/README.md) identifies hipBLASLt for the three skinny calls; those results do not identify the 1024³ backend. Match dtype, accumulation, layout, output, and timing policy before making a library comparison.


## Measured 1024 cubed progression

The Radeon 8060S run uses warm repeated BF16 buffers and preallocated outputs.
It reports the median of five synchronized host batches of 20 launches.
Host timing includes dispatch and synchronization. Packing stays outside timing.
Compare implementations with the same B layout. Each row times the whole stage,
which can include several changes to tile geometry and instruction scheduling.
[Raw timings and environment](results/gfx1151-1024-series.json)

| Stage | B layout | Median ms | Effective TFLOP/s |
| --- | --- | ---: | ---: |
| [00-naive](00-naive/README.md) | row-major | 1.7297 | 1.242 |
| [02-register-tiling](02-register-tiling/README.md) | row-major | 0.8400 | 2.557 |
| [03-shared-memory](03-shared-memory/README.md) | row-major | 0.6741 | 3.186 |
| [04-vectorized-copy](04-vectorized-copy/README.md) | row-major | 0.4003 | 5.364 |
| [05-matrix-instructions](05-matrix-instructions/README.md) | row-major | 0.2383 | 9.013 |
| [06-lds-swizzle](06-lds-swizzle/README.md) | row-major | 0.1290 | 16.645 |
| [07-interleaved-loads](07-interleaved-loads/README.md) | row-major | 0.0920 | 23.340 |
| [07a-buffer-access](07a-buffer-access/README.md) | row-major | 0.0886 | 24.237 |
| [07b-operand-staging](07b-operand-staging/README.md) | row-major | 0.0897 | 23.938 |
| [07c-grouped-traversal](07c-grouped-traversal/README.md) | row-major | 0.0894 | 24.021 |
| [08-parameter-tuning](08-parameter-tuning/README.md) | row-major | 0.0676 | 31.760 |
| torch.matmul | row-major | 0.0708 | 30.311 |
| [01-coalesced-access](01-coalesced-access/README.md) | column-major | 0.8190 | 2.622 |
| torch.matmul | column-major | 0.0615 | 34.923 |

## Measure LDS layout changes

[Stage 06](06-lds-swizzle/README.md) retains stage 05's four-wave 64×64×64 tile and explicit inner K loop while comparing packed, native-swizzled, and padded A LDS layouts. Its profiling driver records raw bank-conflict counters and generated ISA, then times the variants separately. On gfx1151, both layout changes reduced the conflict metric, while padding preserved vector loads and gave the better host-timed result. The main series benchmark uses the stage-06 default swizzle; run its dedicated profiler to compare all three modes.

## Interleave loads with compute

[Stage 07](07-interleaved-loads/README.md) retains the measured padded A layout and compares serial staging with a one-tile global prefetch. Private staging registers hold the future tile while WMMA consumes current LDS. Prologue, reader/ready barriers, and drain protect a single shared tile per operand. Its dedicated profiler verifies final instruction/wait order, checks one-/two-/three-tile boundaries, and times both schedules with the same layout; the full-series benchmark uses prefetch. Subsequent lessons keep only the prefetch schedule.

## Group blocks for cache reuse

[Stage 07c](07c-grouped-traversal/README.md) keeps 07b's 64×64×64 tile and maps nearby block IDs to two output tile rows at the same column. It checks every native block coordinate and the complete matmul. Blocks retain independent LDS and K reductions; the mapping encourages B cache reuse without assuming an execution order or a speedup. Stage 08 retains this strategy while tuning tile and wave parameters.

## Tune and verify register reuse

[Stage 08](08-parameter-tuning/README.md) stages full K tiles in LDS but consumes 16-wide operand fragments, uses native buffer-addressed global copies, and groups output blocks to reuse B in cache. Its historical 132-candidate tile/wave/buffer search selected 128×128×32 with 1×4 waves and one LDS buffer. All candidates passed full-output correctness. The current tuner retains only the 76 single-stage tile/wave candidates. Two locked direct-launch verifications passed the strict win criterion in all 18 rounds across six fresh seeds; graph verification met parity. Three ordinary lesson CLI runs also beat GPU PyTorch using available GPU-event timing. The [measured comparison](08-parameter-tuning/README.md#the-measured-winner) includes commands for reproducing the benchmark and profiler measurements. These results apply to the fixed 1024³ workload on gfx1151.

## Split skinny GEMMs along K

[Stage 09](09-split-k/README.md) gives each output tile one, two, or four blocks with disjoint K intervals. Each split retains stage 08's prefetch pipeline and single LDS tile per operand. Threads publish FP32 partials to reusable workspace; an agent-scope acquire/release counter elects the final arriving peer to reduce its own WMMA C slots and write BF16 output. Counter reset occurs in the same kernel. The benchmark validates graph node counts and changed-input replay, then compares the same skinny inputs against GPU PyTorch.

## Separate the skinny optimizations

After 09, follow **10 → 10a → 10b → 10c → 11 → 12 → 13**. [10](10-wave-local-tiles/README.md) assigns independent wave tiles and disjoint LDS with conservative barriers. [10a](10a-synchronization-scope/README.md) narrows the tile handoffs. [10b](10b-cache-policy/README.md) compares B cache policies. [10c](10c-k-unrolling/README.md) expands the prefetched K loop and checks its full-group/tail boundary. [11](11-lds-buffer-stages/README.md) compares one and two LDS slots using the same unrolled register-prefetch schedule. Each step has its own practice, solution, diagram, and controlled benchmark. [Validation and current controlled measurements](10c-k-unrolling/results/README.md) distinguish isolated effects from the earlier combined result.

Stages 10–12 use the same view hierarchy for A, B, and C: select the physical block's tile, divide it into compute-group tiles, slice the group's view, then apply thread ownership. `GROUP_TILE_M/N` name one group's output extent, `STAGE_K` names one staged K extent, and `BLOCK_M/N` name the physical block's output extent. Block traversal and group coordinates use separate native layouts. The host uses `group_tile_m`, `group_tile_n`, and `stage_k` for these extents.

[12](12-operand-paths/README.md) then derives direct global-to-register A copies from WMMA ownership, preserving B's coalesced staging path. It compares against tuned 10c and same-geometry prefetch on all three skinny workloads. Every wave loads and computes, and each GEMM remains one kernel.

The [original combined experiment](../../../experiments/wave-local-prefetch/README.md) preserves the profiling/search evidence that motivated these steps. Its prefetched arithmetic continues in 10c with the explicit 2D physical-block/wave views introduced in 10. [Dedicated loader waves and semaphore handoffs](../../../experiments/wave-specialization/README.md) remain research; [12 explains why prefetch was retained](12-operand-paths/README.md#why-the-course-keeps-prefetch).

The [2D wave-group sweep](10-wave-local-tiles/results/20261116-2d-wave-groups/README.md) covers all four `(1..2,1..2)` arrangements through lesson 12, with physical block views sliced into private wave tiles and `traversal_group_m` ordering physical block rows.

## Make arbitrary tile edges safe

[Stage 13](13-edge-safety/README.md) keeps exact-shaped views and partitions identity-coordinate views with the same copy plans as A, B, and C. Predicates guard each matrix axis, skipped inputs become zero, and 16/32/64/128-bit load atoms fit the actual row extents. Ceiling-counted split-K stage slots cover partial reductions and empty splits. The tiny `(17,65,33)` trace and three measured larger edge examples run in both the solution and completed practice. Its [timing report](13-edge-safety/results/README.md) distinguishes competitive vector-width cases from a slower fully odd case.

[Stage 14](14-targeted-guards/README.md) uses bounded copies for whole-row tails, masks A’s partial K columns and C’s partial N columns, and rejects empty K stage slots before selecting a view. Its matched graph comparison tests isolated M, N, and K tails as well as mixed and fully odd shapes.

[Stage 15](15-edge-load-widths/README.md) keeps the wide atom for full chunks and traces a six-value suffix as 64- plus 32-bit loads. B uses the guarded suffix near the physical end of the buffer. The largest measured gains are on odd row pitches. [Stage 16](16-right-register-staging/README.md) adds a direct B route and tests its cost on small-N shapes.

[Stage 17](17-native-transposed-b/README.md) reads a column-major right operand from checkpoint storage. [Stage 18](18-wave-dot/README.md) follows the same output element with packed BF16 products and wave shuffles. The [R9700 sweep](../../../experiments/rdna4-bf16-skinny/README.md) measures the complete projection against vLLM.

## Scope and next experiments

The WMMA stages use the target’s wave32 operand layout. Each matrix K step still covers 16 values, while direct staging derives the per-lane width from the WMMA fragment. The worked stages have been checked on Radeon AI PRO R9700 (`gfx1201`) with FlyDSL 0.4.1 and ROCm 10.1.0. The published measurements identify their GPU and workload separately. Stages 11–17 default to one LDS slot per staged operand per group. Stage 18 uses registers and shuffles throughout. A can bypass LDS from stage 12, and B can bypass it from stage 16. Agent-scope split-K arrival counters still finalize partials in the same kernel.

The [roadmap](../../../ROADMAP.md#matmul-continuation-planned) continues with deeper prefetch pipelines, shape/resource tuning, and a named-library challenge. Those stages are planned. Preserve the fixed 1024³ comparison while testing new optimizations; do not infer a general GPU result from one shape.

[Previous: inspect and measure](../12-inspect-and-tune/README.md) · [Next: quantized matmul](../14-quantized-matmul/README.md) · [GPU programming](../README.md) · [Course overview](../../../README.md)
