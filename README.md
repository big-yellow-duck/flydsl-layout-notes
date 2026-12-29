# FlyDSL layout algebra notes

Learn how FlyDSL maps coordinates to memory and distributes work across GPU threads. **A layout is an indexing rule:** it maps a coordinate to an offset. Layout algebra transforms that rule; loads, stores, and copies use it to access data.

The course begins with small mappings that can be traced by hand, then builds toward GPU copies, vector addition, measurement, and BF16 matrix multiplication. Familiarity with Python and array indexing is useful; each lesson introduces the layout concepts needed for its example.

## Learning path

| Section | Lessons | What you learn |
| --- | --- | --- |
| [00 · Layout algebra](lessons/00-layout-algebra/README.md) | 00–07 | Shapes, coordinates, composition, coalescing, tiling, block windows, thread/value ownership |
| [01 · GPU programming](lessons/01-gpu-programming/README.md) | 08–17 | Tiled copies, register fragments, predicates, vector addition, ISA inspection, BF16 and quantized matmul, BF16 MoE, attention decode and quantized MoE |

Start with layout algebra; lessons 06 and 07 still develop the coordinate and ownership fundamentals. Actual copy plans begin in lesson 08.

Hands-on lessons pair an illustrated walkthrough with a scaffolded `practice.py` and a commented `solution.py`. Both programs use native FlyDSL APIs inside GPU kernels. PyTorch allocates GPU buffers and the host checks the returned results.

## How to study each lesson

1. Read the opening example and identify what the numbers in its diagram represent: coordinates, offsets, or stored values.
2. Trace the highlighted coordinate or thread by hand before reading the corresponding code.
3. Complete the practice expressions and run the supplied checker. Use its expected table to compare the full mapping.
4. Compare the worked solution, then answer the revision question and try the suggested variation.

The examples keep layout construction, thread ownership, and memory access visible as separate steps. Follow one position through those steps before considering the entire tile.

## Set up and start

The Pixi environment pins FlyDSL 0.4.1, ROCm 10.1.0, and PyTorch 2.13.0+rocm10.1.0 for Linux x86-64 (glibc 2.35 or newer). On activation, it reads the AMD GPU targets from the Linux KFD driver and installs the matching ROCm and PyTorch device wheels from AMD's wheel index. The first activation may take a while. GPU targets need matching wheels in both pinned releases.

Use a [Pixi](https://pixi.sh/) release that supports [named platforms with `subdir`](https://pixi.prefix.dev/latest/reference/pixi_manifest/#platforms). [Pixi 0.87.0](https://github.com/prefix-dev/pixi/releases/tag/v0.87.0) was tested with this lockfile. If Pixi rejects `subdir`, update the CLI with `pixi self-update`. Check that the host GPU driver is installed and you can access `/dev/kfd` and the render nodes. Then open a shell from the repository.

```bash
pixi shell
python examples/gpu_layout_check.py
python lessons/00-layout-algebra/00-shapes-and-strides/practice.py
```

From outside the shell, `pixi run gpu-check` and `pixi run python ...` also activate the environment. `pixi install --locked` installs the shared packages ahead of time. The device wheels are installed on activation.

The starter reports `Practice not finished: ...` and exits with status 1. Read the lesson's **Practice** section and replace the numbered `None` TODOs in the private GPU kernel (for example, `_matmul_bf16`). Keep the supplied stores, launch, and checker. A completed exercise prints `Exercise passed: ...`; incorrect results fail the host assertions.

After your attempt, compare with the worked solution:

```bash
pixi run python lessons/00-layout-algebra/00-shapes-and-strides/solution.py
```

## How to read a kernel

The examples follow a consistent sequence where applicable:

```text
Create or reuse views → select the work → assign ownership → load → compute → store
```

A memory view combines a storage iterator (a typed pointer) with a layout. Use `make_view` when changing the storage's indexing; reuse the incoming tensor when its layout already fits. View construction, division, and slicing do not move data. Reads, writes, and copies do.

The early algebra lessons intentionally stop at mapping coordinates to offsets. Copy lessons begin with their data views. Tail lessons use a separate coordinate-only view to decide whether a memory access is valid. The combined divide exercise is an explicit cross-check, while the four focused tutorials show one direct access path each.

The practice exercises provide expression-sized TODOs inside the kernel, together with the launch and host checker. Implement the requested FlyDSL operations so that the checker evaluates the mapping or memory accesses across the complete example.

## What executes where

- `@flyc.kernel` traces native `fx.make_layout`, `fx.crd2idx`, `fx.composition`, `fx.coalesce`, and divide operations. Static algebra can simplify at compile time.
- `fx.thread_idx.x` supplies a runtime thread ID. The initial layout lessons use `thread_layout = fx.make_ordered_layout(...)` and `fx.idx2crd` to decode its logical coordinate. The initial mapping exercises evaluate the complete small coordinate domain on the GPU, with one output row per thread.
- `@flyc.jit` launches the kernel. `solve()` allocates buffers, synchronizes, and checks results on the host. The expected tables are independent checks, not replacement layout APIs.

`fx.*` snippets in the notes belong inside a tracing context. The practice and solution files provide complete runnable programs. The thread layout maps logical coordinates to owning thread IDs; `fx.idx2crd` reverses that mapping. A separate data layout maps coordinates to storage offsets. `fx.make_ordered_layout(shape, order)` assigns each axis a speed rank (0 is fastest) and derives compact strides; `fx.make_layout(shape, stride)` accepts explicit strides, including padding.

Lessons 00–04 use first-mode-fastest thread ownership, so the thread ID also equals the original scalar logical index. Lesson 05 uses order `(1,0,3,2)` to place consecutive threads along tile columns. Coalescing keeps a scalar-index comparison because its result can have a different coordinate shape. Applying `idx2crd` directly to the data layout would instead interpret memory indices.

![A matrix divided into tiles, with one tile selected](assets/00-layout-algebra/05-logical-divide/logical-divide.svg)

## Review and validation

- [One-page cheat sheet](CHEATSHEET.md)
- [Roadmap: vector addition and GPU thread layouts](ROADMAP.md)
- [Sources and version scope](SOURCES.md)

Run the native programs for layout algebra, BF16 and quantized matmul, BF16 MoE, attention and quantized MoE.

```bash
pixi run lessons-check
```

Run the lessons plus the additional examples from the notes:

```bash
pixi run gpu-check
```

Lesson 14 teaches standalone decoding for [MXFP4](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/README.md), [MXFP8](lessons/01-gpu-programming/14-quantized-matmul/mxfp8/format/README.md), and [checkpoint-native NVFP4](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format/README.md), then follows each format into BF16 matmul. [RDNA 4 NVFP4 decode](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/README.md) keeps both scales separate through FP8 expansion, then applies them to BF16 weights or to FP32 partials from FP8 WMMA. The RDNA 3 NVFP4 format path first reorders nibbles and packs weights and scales into 4D panels, then adds fixed-scale lookup tables. The fused kernels decode quantized tiles into BF16 for WMMA and can stage B in LDS or directly in registers. The MXFP8 pipeline benchmark compares fused FlyDSL, native decode with separate matmul, and Torch emulation from the same quantized inputs. [MXFP8 measurements](lessons/01-gpu-programming/14-quantized-matmul/mxfp8/rdna3/w8a16/results/README.md) · [Repacked weights](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/06-repacked-weights/README.md) · [Dequant lookup](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/07-dequant-lookup/README.md) [NVFP4 expert palettes](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/08-expert-palettes/README.md) traces a scale byte and two opposite signs from a packed checkpoint byte to BF16.

The [FP8 format exercises](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/README.md) cover exact BF16 conversion and one-time panel packing. [FP8 W8A16 on RDNA 3](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/README.md) reads one E4M3FN byte per weight and keeps activations in BF16. Trace a single code, expand four at once, then choose dot or WMMA kernels by row count. [Qwen3.8 attention measurements](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/README.md) include both per-call decoding and weights kept in BF16.

On RDNA 4, the MXFP4 track uses FP8 WMMA and compares matched FP8 and BF16 schedules on gfx1201. The fused lessons introduce exact K32 scaling and independent A/B register staging, then add measured configs, B LDS layouts, and word-major repacking. Lessons 07–12 introduce lane-major words, split-nibble decoding, fragment LDS, exact E5M2 scale folding, arithmetic magnitude decoding and tunable wave ownership in sequence. Lesson 13 alternates LDS staging buffers and measures the cost of a third slot. Lesson 14 tunes the geometry and cache policy of that kernel with CSV checkpoints. [RDNA 4 W4A8 lessons](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/README.md)

The MXFP4 and NVFP4 tuning lessons measure how taller tiles reuse decoded weights and where a separate BF16 matmul becomes faster on Qwen projections. [MXFP4 tuning](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-tune-matmul/README.md) · [NVFP4 tuning](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/04-tune-matmul/README.md)

The RDNA 3 MXFP4 W4A16 track adds three LDS row layouts in lesson 05, load-time word-major packing in lesson 06, and a second LDS slot in lesson 07. [LDS bank conflicts](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/05-lds-bank-conflicts/README.md) · [Repack MXFP4 weights once](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/06-repacked-weights/README.md) · [Double-buffer the LDS stage](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/07-double-buffered-lds/README.md)

The NVFP4 matmul sequence continues with checkpoint-native B staging and one-time weight repacking. [NVFP4 LDS staging](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/05-lds-bank-conflicts/README.md) · [NVFP4 repacked weights](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/06-repacked-weights/README.md)

[RDNA 4 NVFP4 W4A8](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/README.md) ports the repacked WMMA schedule to eight FP8 values per operand per lane. [R9700 roofline and register audit](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/results/README.md)

[Packed FP8 dot GEMV](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/02-packed-dot-gemv/README.md) splits K across lanes for small batches. [Compare dot4 and WMMA](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/02-packed-dot-gemv/results/README.md) on both projection shapes.

[RDNA 4 W4A8 lessons 03–08](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/README.md) measure K16 compute cost, schedule FP32 scaling, compare LDS slot counts, tune stage depth, [repack weights and scales in one pass](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/07-single-pass-repack/README.md) and [tune FP8 layouts in LDS](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/08-lds-tuning/README.md). Every WMMA lesson [selects weight load width automatically](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/README.md#automatic-weight-loads).

The GPU check covers padding, aliasing, scalar and nested coordinates, full and subset composition, coalescing (including size-1 and unmergeable cases), every position across all four 2-D divide groupings, and actual loads through sliced 1-D and 2-D tensor views. The selected matrix tile returns values from offsets `20,21,22,23,28,29,30,31`.

Originally validated on AMD Radeon 860M Graphics (`gfx1152`). On 2026-10-31, the shared environment passed all 22 solutions and the additional GPU checks on AMD Radeon 8060S Graphics (`gfx1151`) with Pixi 0.67.2. On 2026-11-17, `pixi run gpu-check` passed all 36 native solutions and the additional GPU checks on gfx1152 with FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. The quantized results record the workload and GPU for each comparison.

On the gfx1151 setup, GPU event durations reported zero, including for a standalone PyTorch operation. Lesson 12 still checks copy correctness and reports timing and bandwidth as unavailable instead of dividing by zero. Lesson 12 explains how to dump generated ISA and interpret timing results.

**After completing the divide tutorials:** [select a block tile](lessons/00-layout-algebra/06-select-block-tile/README.md), then [assign multiple values per thread](lessons/00-layout-algebra/07-thread-value-layouts/README.md).

## Practice BF16 matmul optimization

After lesson 12, follow [13 · BF16 matmul](lessons/01-gpu-programming/13-matmul/README.md): naive → contiguous K access → register tiling → LDS staging → vectorized copies → matrix instructions → LDS bank-conflict measurement → interleaved loads and compute → buffer access → separate A/B staging plans → grouped block traversal → parameter tuning → skinny split-K → independent wave tiles → synchronization scope → B cache policy → K-loop unrolling → operand-specific memory paths → edge safety → targeted M/N/K guards → mixed-width edge loads → B register staging → native transposed B → wave dot products. Stages 00–08 use **M=N=K=1024**; stages 09–12 target three skinny K=8192 workloads. [Stage 13](lessons/01-gpu-programming/13-matmul/13-edge-safety/README.md) adds predicates for arbitrary positive M,N,K, with a tiny trace and measured edge examples. [Stage 14](lessons/01-gpu-programming/13-matmul/14-targeted-guards/README.md) targets the guards that still need coordinate or stage checks and measures their cost against stage 13 and Torch. [Stage 15](lessons/01-gpu-programming/13-matmul/15-edge-load-widths/README.md) keeps wide loads for complete chunks and uses smaller atoms for the suffix. [Stage 16](lessons/01-gpu-programming/13-matmul/16-right-register-staging/README.md) stages B directly in WMMA registers. All retain BF16 inputs/output and FP32 accumulation. A and C are row-major. Stages 01, 17 and 18 use column-major B. The other stages use row-major B. The stages include diagrams, practice programs, commented solutions, and full-output checkers.

Then continue to [14 · Quantized matmul](lessons/01-gpu-programming/14-quantized-matmul/README.md). Read the MXFP4 format and learn the [register LUT](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/03-register-lut/README.md). The [optional scaled BF16 lookup](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/06-scaled-bf16-lut/README.md) pairs a split-nibble repack with a scale-specific byte table. Use the LUT to [decode dense BF16 weights for a separate linear call](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/02-dequant-matmul/README.md), then [fuse it into B staging](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/README.md) and feed WMMA one BF16 tile at a time. The fused kernel uses the mixed-width staging and split-K schedule from the BF16 sequence. [NVFP4 W4A16](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) uses E4M3 scales every 16 weights and an FP32 multiplier for the entire tensor.

Continue to [15 · BF16 MoE](lessons/01-gpu-programming/15-bf16-moe/README.md) for a full PyTorch routing example and [eight expert ownership lessons](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/README.md). [Workgroup scheduling](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/README.md) uses the live expert counts during each graph replay. The [medium branch](lessons/01-gpu-programming/15-bf16-moe/prefil/medium/README.md) chooses a workgroup schedule from each tile’s live row count. The [dedicated prefill track](lessons/01-gpu-programming/15-bf16-moe/prefil/README.md) extends the [vLLM graph comparison](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md) to long prompts. The original seven GPU lessons cover scalar experts, grouped WMMA, fusion, decode, prefill, scheduling and adaptive dispatch.

For one standalone expert launcher, use [BF16 integrated dispatch](lessons/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/README.md) or [NVFP4 integrated dispatch](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md). Both expose `select_config` and an optional `config=` override. [Replay one changed slot](experiments/moe-integrated-dispatch/README.md) to see how the GPU handles a different expert count inside the same graph. For prefill, [reuse expert weights across live rows](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/12-tuned-dispatch/README.md) and compare [47 full-layer timings](experiments/nvfp4-moe-workgroups/README.md).

[17 · Quantized MoE](lessons/01-gpu-programming/17-quantized-moe/README.md) combines NVFP4 weight decoding with expert ownership. [Decode selected expert weights](lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/README.md), [measure their use in a routed dot](experiments/nvfp4-moe-format/README.md), then compare packed dots and shared WMMA tiles on [replayed Qwen4 routing](experiments/nvfp4-moe-rdna3/README.md). On RDNA 4, [build the W8A8 layer](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/README.md) from FP8 expert rows to a standalone decode and prefill selector. [Compare the 70 measured cases](experiments/nvfp4-moe-rdna4/README.md) against tuned packed WMMA and the calibrated roof.

```bash
pixi run python lessons/01-gpu-programming/13-matmul/00-naive/practice.py
pixi run matmul-bench
# GPU computation timed with synchronized host batches when events return zero:
pixi run matmul-bench --timing host
```

The early matmul solutions and completed practices check correctness. Run `pixi run matmul-bench` for timing and TFLOP/s against GPU `torch.matmul` or add `--stage 00-naive` to time one stage. The benchmark groups implementations by physical B layout, with identical logical inputs and preallocated output. Input packing and CPU correctness checks stay outside timing. Automatic timing falls back to synchronized host batches when GPU events are unavailable. Use `--timing gpu-event` to disable fallback. [Measured 1024³ progression](lessons/01-gpu-programming/13-matmul/README.md#measured-1024-cubed-progression) · [Quantized shape tuning](lessons/01-gpu-programming/14-quantized-matmul/README.md)

Stage 08 also provides a separate configuration for aligned rectangular matmul `(M,N,K)=(1024,4096,2048)`. Use its `--shape 1024 4096 2048` selector; the standard course-wide benchmark remains 1024³. See [parameter tuning](lessons/01-gpu-programming/13-matmul/08-parameter-tuning/README.md).


[Stage 09 · Skinny split-K](lessons/01-gpu-programming/13-matmul/09-split-k/README.md) uses its own matched graph-replay benchmark on three declared skinny shapes. It supports `split_k=1,2,4` and combines partials and resets workspace counters in the same kernel launch. Its `--timing direct-host` option also exposes ordinary Python dispatch cost.

The skinny path is [09 · Split-K](lessons/01-gpu-programming/13-matmul/09-split-k/README.md) → [10 · Independent wave tiles](lessons/01-gpu-programming/13-matmul/10-wave-local-tiles/README.md) → [10a · Synchronization scope](lessons/01-gpu-programming/13-matmul/10a-synchronization-scope/README.md) → [10b · B cache policy](lessons/01-gpu-programming/13-matmul/10b-cache-policy/README.md) → [10c · K-loop unrolling](lessons/01-gpu-programming/13-matmul/10c-k-unrolling/README.md) → [11 · LDS buffer stages](lessons/01-gpu-programming/13-matmul/11-lds-buffer-stages/README.md) → [12 · Operand paths](lessons/01-gpu-programming/13-matmul/12-operand-paths/README.md) → [13 · Edge safety](lessons/01-gpu-programming/13-matmul/13-edge-safety/README.md) → [14 · Targeted M/N/K guards](lessons/01-gpu-programming/13-matmul/14-targeted-guards/README.md) → [15 · Mixed-width edge loads](lessons/01-gpu-programming/13-matmul/15-edge-load-widths/README.md) → [16 · B register staging](lessons/01-gpu-programming/13-matmul/16-right-register-staging/README.md) → [17 · Native transposed B](lessons/01-gpu-programming/13-matmul/17-native-transposed-b/README.md) → [18 · Wave dot products](lessons/01-gpu-programming/13-matmul/18-wave-dot/README.md). Each stage isolates one choice and includes its own practice and diagram. The timing comparisons use matched workloads.

The [RDNA 4 projection experiment](experiments/rdna4-bf16-skinny/README.md) compares these kernels with vLLM across 109 weight shapes from M=1 to 8192.

Wave specialization and ready/free semaphore protocols remain in the [research archive](experiments/README.md). They gave limited gains across the declared workloads. [Lesson 12 explains why the main path keeps prefetch](lessons/01-gpu-programming/13-matmul/12-operand-paths/README.md#why-the-course-keeps-prefetch).

[Stage 12 · Operand paths](lessons/01-gpu-programming/13-matmul/12-operand-paths/README.md) profiles the actual hipBLASLt Torch kernels, then selects direct WMMA-register reads for A on the two narrow workloads while preserving coalesced B staging. Its active benchmark compares directly with tuned and same-geometry prefetch, using waves that all load and compute. Fresh graph verification finds about 15% lower time for M=32 versus tuned prefetch in all nine rounds, a smaller M=16 gain, and wide-shape parity. Ordinary Python calls meet prefetch parity. The lesson includes exact native offset traces and two illustrated operand paths.
