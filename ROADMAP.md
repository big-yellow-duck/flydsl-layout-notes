# Learning roadmap

The course now has two sections. Work through each lesson's README and practice kernel, then compare the native FlyDSL solution. The foundational examples prioritize tracing ownership and memory access. The BF16 matmul series applies those ideas to a fixed 1024×1024×1024 comparison, then extends the strategy to declared skinny workloads.

## 00 · Layout algebra

- [00-shapes-and-strides](lessons/00-layout-algebra/00-shapes-and-strides/README.md)
- [01-coordinates-and-views](lessons/00-layout-algebra/01-coordinates-and-views/README.md)
- [02-nested-layouts](lessons/00-layout-algebra/02-nested-layouts/README.md)
- [03-composition](lessons/00-layout-algebra/03-composition/README.md)
- [04-coalescing](lessons/00-layout-algebra/04-coalescing/README.md)
- [05-logical-divide](lessons/00-layout-algebra/05-logical-divide/README.md)
- [06-select-block-tile](lessons/00-layout-algebra/06-select-block-tile/README.md)
- [07-thread-value-layouts](lessons/00-layout-algebra/07-thread-value-layouts/README.md)

## 01 · GPU programming

- [08-tiled-copy](lessons/01-gpu-programming/08-tiled-copy/README.md)
- [09-register-fragments](lessons/01-gpu-programming/09-register-fragments/README.md)
- [10-predicates-and-tails](lessons/01-gpu-programming/10-predicates-and-tails/README.md)
- [11-vector-addition](lessons/01-gpu-programming/11-vector-addition/README.md)
- [12-inspect-and-tune](lessons/01-gpu-programming/12-inspect-and-tune/README.md)
- [13-matmul](lessons/01-gpu-programming/13-matmul/README.md): BF16 GPU optimization, twenty-five stages complete through 18, including the 07a buffer-access, 07b operand-staging, and 07c grouped-traversal bridges

The native programs cover layout algebra, BF16 and quantized matmul, BF16 MoE, attention and quantized MoE. Mixed-width edge loads are validated on Radeon 8060S `gfx1151` with the pinned FlyDSL 0.4.1 / ROCm environment. Earlier gfx1152 validation covers 36 programs. Run `pixi run lessons-check`, or `pixi run gpu-check` to include the extra layout and sliced-view checks. Lesson 12 runs a small copy benchmark. Individual matmul files print local timing comparisons, and `pixi run matmul-bench` compares the twelve 1024³ kernels. Stage 14 has a matched multi-shape guard comparison.

The vector-add lesson uses per-value guarded scalar accesses for both full tiles and tails. The full-tile fragment lesson separately teaches tiled copies. A full-block vectorized path plus a guarded tail path is a useful next optimization, not a prerequisite for correctness.

## 13 · BF16 matmul through mixed-width edge loads

Stages 00–08 and their GPU PyTorch baseline use **M=N=K=1024**; stages 09–12 target three declared skinny K=8192 workloads. All use contiguous BF16 input/output and FP32 accumulation. Diagrams zoom into tiles of the full workload. Each stage includes its README, reproducible SVG/PNG diagram, `practice.py`, and `solution.py`.

| Stage | Learning goal | Status |
| --- | --- | --- |
| [00 · Naive](lessons/01-gpu-programming/13-matmul/00-naive/README.md) | Native block/thread views, row/column dot products, and FP32 accumulation | Complete; gfx1151 checked |
| [01 · Contiguous K access](lessons/01-gpu-programming/13-matmul/01-coalesced-access/README.md) | Column-major B gives both per-thread K views stride 1 | Complete; gfx1151 checked |
| [02 · Register tiling](lessons/01-gpu-programming/13-matmul/02-register-tiling/README.md) | Four outputs per thread and B reuse | Complete; gfx1151 checked |
| [03 · Shared memory](lessons/01-gpu-programming/13-matmul/03-shared-memory/README.md) | Cooperative LDS staging and two synchronization points | Complete; gfx1151 checked |
| [04 · Vectorized copies](lessons/01-gpu-programming/13-matmul/04-vectorized-copy/README.md) | UniversalCopy128b staging and 4×4 register tiles | Complete; gfx1151 checked |
| [05 · Matrix instructions](lessons/01-gpu-programming/13-matmul/05-matrix-instructions/README.md) | Four-wave `(2,2,1)` BF16 WMMA tiling and FP32 fragments | Complete; gfx1151 checked |
| [06 · LDS bank conflicts](lessons/01-gpu-programming/13-matmul/06-lds-swizzle/README.md) | Native swizzling and padding; raw counter, ISA, and timing evidence | Complete; gfx1151 checked |
| [07 · Interleaved loads](lessons/01-gpu-programming/13-matmul/07-interleaved-loads/README.md) | Prefetch into registers while computing from one current LDS tile; verify instruction order | Complete; gfx1151 checked |
| [07a · Buffer access](lessons/01-gpu-programming/13-matmul/07a-buffer-access/README.md) | Buffer global transfers with the shared staging plan at fixed 64×64×64 | Complete; gfx1151 checked |
| [07b · Operand staging](lessons/01-gpu-programming/13-matmul/07b-operand-staging/README.md) | Separate A/B staging plans derived from contiguous K/N | Complete; gfx1151 checked |
| [07c · Grouped traversal](lessons/01-gpu-programming/13-matmul/07c-grouped-traversal/README.md) | Remap block IDs into two-row groups to encourage B cache reuse at fixed 64×64×64 | Complete; gfx1151 checked |
| [08 · Parameter tuning](lessons/01-gpu-programming/13-matmul/08-parameter-tuning/README.md) | Larger register tiles, bounded sweep, matched graph capture, and held-out PyTorch comparison | Complete; gfx1151 checked; revised kernel wins 18 direct rounds and meets graph parity |
| [09 · Skinny split-K](lessons/01-gpu-programming/13-matmul/09-split-k/README.md) | Split K across blocks and finalize FP32 partials in one kernel, with reusable workspace | Complete; gfx1151 checked |
| [10 · Independent wave tiles](lessons/01-gpu-programming/13-matmul/10-wave-local-tiles/README.md) | Slice physical output regions into a 2D arrangement of private wave tiles; tune all four 1–2 × 1–2 shapes through lesson 12 | Complete; gfx1151 checked |
| [10a · Synchronization scope](lessons/01-gpu-programming/13-matmul/10a-synchronization-scope/README.md) | Separate memory address spaces from participating threads | Complete; gfx1151 checked |
| [10b · B cache policy](lessons/01-gpu-programming/13-matmul/10b-cache-policy/README.md) | Compare cache-policy hints with addresses and ownership fixed | Complete; gfx1151 checked |
| [10c · K-loop unrolling](lessons/01-gpu-programming/13-matmul/10c-k-unrolling/README.md) | Group steady steps, cover tails, and measure physical registers | Complete; gfx1151 checked |
| [11 · LDS buffer stages](lessons/01-gpu-programming/13-matmul/11-lds-buffer-stages/README.md) | Alternate two LDS slots and measure the synchronization and storage trade-off | Complete. Both depths checked and measured on gfx1201. |
| [12 · Operand paths](lessons/01-gpu-programming/13-matmul/12-operand-paths/README.md) | Profile Torch; compare direct A registers against tuned prefetch while preserving coalesced B staging | Complete; gfx1151 checked; M=32 wins 9/9 graph rounds versus tuned prefetch |
| [13 · Edge safety](lessons/01-gpu-programming/13-matmul/13-edge-safety/README.md) | Predicate exact-shaped A/B/C views, zero skipped inputs, cover arbitrary positive M/N/K and empty split-K work | Complete; gfx1151 checked; measured vector-width edge examples versus Torch |
| [14 · Targeted M/N/K guards](lessons/01-gpu-programming/13-matmul/14-targeted-guards/README.md) | Use descriptor bounds for whole rows, guard the remaining aliasing columns and empty K slots | Complete. Matched graph timing versus stage 13 and Torch on gfx1151. |
| [15 · Mixed-width edge loads](lessons/01-gpu-programming/13-matmul/15-edge-load-widths/README.md) | Retain wide loads for complete chunks, split the remainder, and specialize B near its physical edge | Complete. Matched timing versus stage 14 and Torch on gfx1151. |
| [16 · B register staging](lessons/01-gpu-programming/13-matmul/16-right-register-staging/README.md) | Gather B columns into WMMA registers | Matched and tuned small-N comparison for BF16 and quantized operands |
| [17 · Native transposed B](lessons/01-gpu-programming/13-matmul/17-native-transposed-b/README.md) | Read contiguous checkpoint rows and write logits in their final order | Qwen3-30B-A3B full and half heads on gfx1201 |
| [18 · Wave dot products](lessons/01-gpu-programming/13-matmul/18-wave-dot/README.md) | Pair BF16 products and reduce FP32 lane sums with XOR shuffles | Seven single-row projections on gfx1201 |

The course-wide `pixi run gpu-check` runs matmul correctness checks. Individual matmul solutions and completed practices check correctness. `pixi run matmul-bench` compares the twelve 1024³ stages against GPU PyTorch or accepts `--stage` to time one stage. Stages 09–12 have dedicated skinny benchmarks. The baseline is GPU `torch.matmul` on the same BF16 buffers with a preallocated GPU output. Within the 1024³ comparison, stage 01 uses column-major B and the rest use row-major B. Stages 17–18 use the [separate R9700 projection benchmark](experiments/rdna4-bf16-skinny/README.md) with column-major B and timed layout conversions. Full-series results are grouped by B layout and include a matching PyTorch baseline for each. Packing is outside timing. Default automatic timing retimes all compared implementations with synchronized host batches if any event duration is unavailable; the actual method is printed. Explicit event-only and host modes are also available. Host timing still runs GPU computation and includes dispatch/synchronization overhead. The [skinny-shape investigation](experiments/torch-strategy/README.md) identifies hipBLASLt for those calls; it does not identify the fixed 1024³ call's selected solution. The new lessons have not yet been hardware-validated on gfx1152.

Stages 01–07 use the same named native-view path as the naive lesson. Register tiling selects 4×1 per-thread output windows with `flat_divide`; the standard LDS kernel selects 16-wide K windows and WMMA selects 32-wide K windows; vectorized-copy stage 04 uses 64-wide windows and 4×4 thread output tiles. Stage 05 inherits its 128-bit staging pipeline with a 128-thread staging plan and a `(2,2,1)` four-wave MMA layout. Global block views retain row stride 1024, while packed LDS views use their local row width. The READMEs trace those domains and distinguish staging ownership from compute/WMMA ownership.

Stage 06 holds the stage-05 block and MMA ownership fixed while comparing packed, native-swizzled, and padded A LDS placement. Its reproducible rocprofv3 capture checks conflict numerator/denominator, generated instructions, and separately measured time. Padding was the stronger measured candidate on gfx1151; the default swizzle demonstrates conflict reduction without assuming a speedup.

Stage 07 retains the padded layout and one LDS tile per operand, then prefetches the next global tile into private registers before current-tile WMMA. Its captured ISA places the VMEM wait after both WMMA updates; separate host captures observed about 8% lower time than the matched serial padded schedule. One-/two-/three-tile checks exercise prologue, handoff, and drain. This verifies a latency-hiding opportunity, not a cycle-level overlap measurement.

## Matmul continuation (planned)

1. **Deeper software pipelines:** build on stage 12's all-wave prefetch, investigate earlier operand loads and finer operand-load/WMMA interleaving, and measure whether deeper queues repay their resource cost. Retain the fixed 1024³ reference and verify generated instructions before claiming overlap.
2. **Shape and resource tuning:** build on stage 15's contiguous edge safety to tune general strides and more shape/resource families with full correctness coverage. Revisit register pressure, LDS layouts, and wave ownership for each declared workload; retain the fixed 1024³ reference.
3. **Library challenge:** extend the skinny hipBLASLt investigation to the fixed 1024³ workload, match arithmetic and measurement policies, collect repeatable results, and investigate whether a specialized kernel can win for 1024³ on the named GPU. A win is a measured target, not a promised lesson outcome.

Reliable timing is required before a performance claim. The gfx1151 setup currently reports zero GPU event durations; synchronized host timing is labeled separately. Preserve the fixed shape, BF16 contract, preallocated outputs, and independent correctness reference across comparisons.

The [HipKittens four-wave investigation](experiments/hipkittens-four-wave/README.md) tests all-wave loading/compute with fine instruction interleaving on the declared skinny shapes. Its 396 measured configurations and ablations lead to prefetch parity in fresh verification, so it remains an experiment. The following [Torch profiling study](experiments/torch-strategy/README.md) motivates stage 12's operand paths.

## Further study

Asynchronous copies, reductions, dynamic shapes, general strided tilers, and broader occupancy/register-pressure tuning remain beyond the completed sequence. Extend the correctness checks before tuning a new access pattern.

Stage 08 now also has a separately locked `(M,N,K)=(1024,4096,2048)` configuration with `traversal_group_m=2`. It passed all 18 direct-launch held-out win rounds against GPU Torch; graph replay met parity. This extends aligned per-shape tuning without adding general tails or changing the standard 1024³ benchmark. See the [rectangular workload measurements](lessons/01-gpu-programming/13-matmul/08-parameter-tuning/README.md#select-a-configuration-for-a-rectangular-workload).

## 14 · Quantized matmul

[Lesson 14](lessons/01-gpu-programming/14-quantized-matmul/README.md) begins with the [MXFP4 format](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/README.md) and its eight-weight register LUT. [Unfused dequantization](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/02-dequant-matmul/README.md) writes a dense channel-first BF16 matrix for a separate linear call. [Fused dequantization](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/README.md) runs the same LUT during B staging and publishes one BF16 tile to LDS or WMMA registers. The fused kernel takes complete 32-weight MXFP4 groups along K and handles odd N during staging. [MXFP8](lessons/01-gpu-programming/14-quantized-matmul/mxfp8/rdna3/w8a16/README.md) introduces E4M3FN and E8M0, vectorizes the decoder with per-lane scale reuse, then compares separate decode and fused WMMA staging. [NVFP4 W4A16](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) first tunes [standalone checkpoint-to-BF16 decoding](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format/README.md) with E4M3FN scales and one FP32 tensor multiplier, then compares [unfused](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/02-dequant-matmul/README.md) and [fused](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/03-fused-dequant-matmul/README.md) matmul from checkpoint weights. [NVFP4 expert palettes](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/08-expert-palettes/README.md) connects the register lookup in lesson 14 to the two projection tables used by routed experts in lesson 17.

[FP8 format](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/format/README.md) separates decoding a value from moving its byte into a panel. [FP8 W8A16](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/README.md) starts from BF16 activations and channel-first E4M3FN weights. [Register decode](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/01-register-decode/README.md) feeds BF16 WMMA, [packed decode](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/02-packed-decode/README.md) uses a four-byte lookup, and [dispatch](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md) assigns work across lanes and waves for decode and prefill. [Checkpoint results](lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/results/README.md) and [other schedules](experiments/fp8-w8a16-rdna3/README.md) record the comparisons.

On RDNA 4, the MXFP4 track uses FP8 WMMA and compares matched FP8 and BF16 schedules on gfx1201. The fused lessons introduce exact K32 scaling and independent A/B register staging, then add measured configs, B LDS layouts, and word-major repacking. Lessons 07–12 introduce lane-major words, split-nibble decoding, fragment LDS, exact E5M2 scale folding, arithmetic magnitude decoding and tunable wave ownership in sequence. Lesson 13 alternates LDS staging buffers and measures the cost of a third slot. Lesson 14 teaches a resumable search over geometry, cache modifiers, and block traversal. [RDNA 4 W4A8 lessons](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/README.md)

The MXFP4 tuning follow-up varies M tile height, K stage, and waves per workgroup on the Quark down and gate/up projections. It uses measurements through M2048 to teach when to switch to standalone decode and BF16 matmul. The NVFP4 tuning lesson measures two projections through M8192. [MXFP4 matmul tuning](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-tune-matmul/README.md) · [NVFP4 matmul tuning](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/04-tune-matmul/README.md)

[RDNA 4 NVFP4 decode](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/README.md) branches after shared lesson 05 and covers register lookup, 4D panels and K16 stores. Continue to [scaled BF16 weights](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/09-scaled-dequant/README.md) and [FP8 WMMA with K16 scaling](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/10-fp8-wmma/README.md). RDNA 3 NVFP4 format lesson 06 tiles checkpoint groups with runtime scaling. Lesson 07 adds fixed-scale BF16 and FP16 lookup tables. Two fused exercises carry the tuned tiles into selectable LDS layouts and reuse the prepared format for inference. [Repacked weights](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/06-repacked-weights/README.md) · [Dequant lookup](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/07-dequant-lookup/README.md) · [NVFP4 LDS staging](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/05-lds-bank-conflicts/README.md) · [NVFP4 repacked weights](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/06-repacked-weights/README.md)

[RDNA 4 W4A8](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul/README.md) reuses the RDNA 3 WMMA staging and reduction paths, then tunes schedules on gfx1201.

[FP8 dot GEMV](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/02-packed-dot-gemv/README.md) follows the RDNA 3 lane reduction strategy and measures how close dot4 and WMMA get to the bandwidth roof at small M.

The MXFP4 LDS lesson removes conflicts in B fragment loads and K32 staging stores. Lesson 06 rearranges eight-weight words at load time. Lesson 07 compares one and two LDS slots with the same prepared weights and launch settings. [LDS bank conflicts](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/05-lds-bank-conflicts/README.md) · [Repack MXFP4 weights once](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/06-repacked-weights/README.md) · [Double-buffer the LDS stage](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/07-double-buffered-lds/README.md)

The [optional scale-reuse exercise](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/05-scale-reuse/README.md) gives a lane four words from one 32-weight group so it can load one E8M0 scale for all four lookups. The [scaled BF16 lookup exercise](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/format/06-scaled-bf16-lut/README.md) reuses the scale to build byte tables, then decodes four words with split nibbles. The [arithmetic staging benchmark control](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/results/fused-arithmetic.md) remains available for comparison with the fused LUT.

The MXFP4 and MXFP8 benchmarks compare fused execution with Torch's compiled decode and BF16 matmul from the same quantized inputs. MXFP8 also times the full FlyDSL decode-then-matmul baseline using GPU events inside each graph. Future hardware-specific lessons can use native microscaled matrix instructions. [MXFP4 results](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/results/README.md) · [MXFP8 results](lessons/01-gpu-programming/14-quantized-matmul/mxfp8/rdna3/w8a16/results/README.md)

The main skinny path is **09 → 10 → 10a → 10b → 10c → 11 → 12 → 13**. [Wave specialization and semaphore handoffs](experiments/wave-specialization/README.md) are archived research. [Lesson 12](lessons/01-gpu-programming/13-matmul/12-operand-paths/README.md#why-the-course-keeps-prefetch) explains their measured tradeoffs and why ordinary prefetch remains the course strategy. Global split-K arrival counters remain part of the single-kernel finalizer.

### NVFP4 optimizations

**RDNA 3 W4A16 · 08 · Double-buffer LDS.** Build on [lesson 06’s repacked WMMA kernel](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/06-repacked-weights/README.md). Keep its register prefetch and port the [MXFP4 slot rotation](lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/07-double-buffered-lds/README.md). Add `lds_buffers` to compare one and two slots at fixed tile geometry. Trace when each wave finishes reading a slot before it can be overwritten. Test odd K-stage counts, tails and split-K, then retune on gfx1151 and recheck the crossover with BF16 torch.mm. Lesson 07’s packed dot path stays separate.

#### RDNA 4 W4A8 · Completed lessons

| Lesson | R9700 finding |
| --- | --- |
| [03 · Compute roofline](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/03-compute-roofline/README.md) | Adding LUT decode and K16 scaling reduced the register-only rate from 258.87 to 146.89 TFLOP/s. |
| [04 · Column scaling](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/04-column-scaling/README.md) | Every WMMA tile now scales one 16-column fragment at a time. Retuning improved both large projections. |
| [05 · Double-buffered LDS](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/05-double-buffered-lds/README.md) | Two slots reduced down projection time at M=512 with K32. Use `lds_buffers` to compare one and two slots. |
| [06 · Tune stage depth](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/06-tune-stages/README.md) | One K64 slot with paired loads beat both K32 options at M=512. |
| [07 · Single-pass repack](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/07-single-pass-repack/README.md) | Writing both panels in one GPU pass cut raw checkpoint to output time by about 6× at M=128. |
| [08 · LDS tuning](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/08-lds-tuning/README.md) | Compact XOR reduced end-to-end down latency by 5.20% at M=256 on the same tile. Retuning the tile saved 5.68% at M=512. |

The [experiment log](experiments/nvfp4-rdna4/README.md) preserves explicit FP32 pairs, early decode, runtime LDS offsets, explicit packed addressing and separate scale cache policies. These trials either spilled registers or lacked a repeatable advantage over the selected schedules. In the [large-M rerun](experiments/nvfp4-rdna4/README.md#bf16-comparison-after-single-pass-packing), fused WMMA beat BF16 decode plus torch.mm on both projections through M=8196, including preparation.

### Dense INT4 × INT8 on RDNA 3, 3.5 and 4 (planned)

Build a FlyDSL W4A8 path for dense linear layers on gfx1100, gfx1151 and
gfx1200/1201. Here A8 means signed INT8. The RDNA 4 NVFP4 lessons above use
FP8. Keep W4A8 opt-in for models trained with FP16 or BF16 activations.
Use Muse Glimmer 1.5 as the first model with a trained INT8 activation recipe.

#### Work through one output element

For one token and one output channel, let `a` be the signed activation codes,
`s_a` the token scale and `q` the unsigned weight nibbles. Group `g` along K
has scale `s_g` and offset `o_g`. Each weight is `(q + o_g) * s_g`.

| Weight representation | Offset | Kernel exercise |
| --- | --- | --- |
| Symmetric, stored with bias 8 | −8 | Unpack to signed codes and skip the correction. |
| Asymmetric integer | −zero_point | Compare centering during unpack with a group correction. |
| Glimmer fractional Q4 | FP16 checkpoint offset | Keep the fractional part when correcting each group. |

For Glimmer's K = 6,656 and group size 256, trace **one activation scale,
26 activation sums and 26 weight scale/offset pairs**. Reuse each activation
sum across output channels. The group size describes the weights. It does
not set the activation scale granularity or the WMMA tile size.

```text
sum_a[g] = sum(a[i] for i in g)
dot[g]   = sum(a[i] * q[i] for i in g)
y        = s_a * sum(s_g * (dot[g] + o_g * sum_a[g]) for g in groups)
```

If the WMMA operand is centered as `q - 8`, use `o_g + 8` in the correction.
Accumulate integer products in INT32, then apply group corrections and
scales in FP32 before the final BF16 store.

#### Implementation sequence

1. **Reference and packing.** Trace two nibbles per byte from checkpoint
   coordinates to lane registers. Start with Glimmer's even column in the
   low nibble and group size 256. Test 32, 64 and 128 for conventional
   formats. Verify packing, scales and offsets against direct dequantization.
2. **Activation quantization.** Match the [target QAT recipe](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json).
   Compute `s_a = fp16(max(max(abs(x)) / 127, 2^-24))` across each token.
   Round `x / s_a` to nearest even and clamp to [−127, 127]. Generate
   group sums from the rounded codes in the same pass that writes INT8.
   Test zero rows, ties, saturation and fractional offsets.
3. **Decode and prefill.** Compare packed integer dot products and split-K
   for small M with INT8 WMMA for larger M. Check each architecture's
   fragment layout and generated ISA. Tune tile shape, LDS staging and
   split boundaries independently. Profile spills, stalls and bandwidth.
4. **Integration.** Reuse shared checkpoint handling from [Intel’s draft](https://github.com/vllm-project/vllm/pull/76202)
   where possible. Keep ROCm dispatch separate. Preserve BF16 activations
   for the [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/packed_quant_config.json)
   with a separate fractional W4A16 path.
5. **Validation.** Compare to an explicit QAT reference for correctness
   and to HybridW4A16 for speed on compatible conventional weights. Include
   quantization and correction costs. Measure decode, batched verification
   and prefill separately, then check answer quality, draft acceptance and
   serving throughput. Track [packed INT4 GEMMs](https://github.com/vllm-project/vllm/issues/66491)
   and [Glimmer enablement](https://github.com/vllm-project/vllm/issues/77109).

Keep the first implementation to dynamic symmetric per-token INT8. Defer
static scales, activation zero points, group-wise activation scales and
Hadamard rotations. Smaller groups reduced local error in a CPU probe, but
they change the trained recipe. Rotating both operands also requires a plan
for preserving the packed weights. Revisit these options with model quality
and end-to-end measurements.

## 15 · BF16 MoE

[Lesson 15](lessons/01-gpu-programming/15-bf16-moe/README.md) follows a route from its expert assignment through SwiGLU and the token sum. It moves from scalar dot products to GPU worklist construction and grouped WMMA, then fuses activation and routing weights into the projections. The next four lessons teach adjacent-lane GEMV, prefetch for prefill, expert-local tile scheduling and shape-based dispatch. [Seven-stage comparison](lessons/01-gpu-programming/15-bf16-moe/results/README.md#seven-lesson-comparison) · [gfx1151 measurements](lessons/01-gpu-programming/15-bf16-moe/results/README.md)

### Expert ownership and fusion

The [expert ownership track](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/README.md) starts at the scalar three-launch baseline. Only retain a stage that improves every declared workload against its predecessor. Launch counts include all work after routing.

| Stage | Launches | What changes |
| --- | ---: | --- |
| [01 · Expert WMMA](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/01-expert-wmma/README.md) | 3 | Split route scans into 128-route windows. Each expert-window pair gets a wave. |
| [02 · Register weights](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/02-register-weights/README.md) | 3 | Gather eight aligned BF16 inputs per lane and load full weight tiles directly into WMMA registers. |
| [03 · Fused expert](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/03-fused-expert/README.md) | 2 | Reuse one complete activation tile in LDS across all down columns. |
| [04 · Register gather](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/04-register-gather/README.md) | 2 | Gather each complete input row directly into the two gfx11 lanes that consume it. |
| [05 · Column waves](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/05-column-waves/README.md) | 2 | Split output columns across waves sharing one activation tile. |
| [06 · Clamped gather](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/06-clamped-gather/README.md) | 2 | Repeat a valid input row for WMMA padding and mask the stores. |
| [07 · Route ranks](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/07-route-ranks/README.md) | 2 | Count earlier matches with a wave ballot and distribute route batches by rank. |
| [08 · Workgroup scheduling](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/08-counted-decode/README.md) | 3 or 2 | Share live batches across experts. Use one GPU preparation pass at the Qwen4 decode shape or build small lists in LDS. |

The [gfx1151 results](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md) include two independent graph comparisons against vLLM Triton. See the [experiment archive](experiments/bf16-expert-ownership/README.md) for settings that missed the progression rule.

### Medium prompts

[01 · Tile dispatch](lessons/01-gpu-programming/15-bf16-moe/prefil/medium/01-tile-dispatch/README.md) uses eight launches. Workgroups resolve the live tile size, run a fused expert for at most 16 rows and leave larger tiles to grouped projections. The [medium comparison](lessons/01-gpu-programming/15-bf16-moe/prefil/medium/README.md) starts from ownership 07.

### Prefill

Begin with the [grouped scheduler](lessons/01-gpu-programming/15-bf16-moe/05-expert-scheduling/README.md). On long prompts, compare [each complete graph](lessons/01-gpu-programming/15-bf16-moe/prefil/README.md) against its predecessor. Every replay rebuilds the expert worklist and reduces all slots.

| Stage | Launches | What changes |
| --- | ---: | --- |
| [01 · Row waves](lessons/01-gpu-programming/15-bf16-moe/prefil/01-row-waves/README.md) | 7 | Spread each row tile across waves within a workgroup. |
| [02 · BF16 contributions](lessons/01-gpu-programming/15-bf16-moe/prefil/02-bf16-contributions/README.md) | 7 | Store the rounded route results in two bytes each. |
| [03 · Reuse rows](lessons/01-gpu-programming/15-bf16-moe/prefil/03-reuse-rows/README.md) | 7 | Retain the input row indices across K stages. |
| [04 · Sorted weights](lessons/01-gpu-programming/15-bf16-moe/prefil/04-sorted-weights/README.md) | 7 | Read the coefficient and destination at the same sorted position. |
| [05 · Valid routes](lessons/01-gpu-programming/15-bf16-moe/prefil/05-valid-routes/README.md) | 7 | Use the valid route total to skip ID checks in the reduction. |

### Integrated BF16 dispatch

[07 · Choose a BF16 graph](lessons/01-gpu-programming/15-bf16-moe/07-integrated-dispatch/README.md) combines the four selected schedules. Compare the fused and grouped grids before and after one expert crosses 16 rows in a captured 316-token call.

## 16 · Attention

Start on Radeon 8060S (`gfx1151`) with Qwen3.8-27B, which alternates three Gated DeltaNet (GDN) layers with one gated full-attention layer for a total of 48 GDN and 16 full-attention layers. [Qwen3.8-27B configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

### Lesson sequence

| Lesson | Optimization to isolate |
| --- | --- |
| [00 · Gated DeltaNet recurrence](lessons/01-gpu-programming/16-attention/00-gdn-recurrence/README.md) | Keep one FP32 state row in registers through prediction, correction, and output. |
| [01 · Fused GDN decode](lessons/01-gpu-programming/16-attention/01-fused-gdn-decode/README.md) | Share convolution and head dynamics across the value heads. Compare full fusion with streamed state tiles as the working set grows. Tune convolution copies, wave reductions, and gated RMSNorm on the larger state. |
| [02 · Paged GQA decode](lessons/01-gpu-programming/16-attention/02-paged-gqa-decode/README.md) | Walk the block table, update the online softmax, and handle unequal sequence lengths. |
| [03 · Split-KV decode](lessons/01-gpu-programming/16-attention/03-split-kv-decode/README.md) | Reuse K/V across query heads and merge partial softmax statistics. Apply the output gate at the final write. |
| [04 · WMMA paged decode](lessons/01-gpu-programming/16-attention/04-wmma-paged-decode/README.md) | Compare wave32 WMMA, vectorized K/V reads, K staging in LDS, and parallel merge. Measure whether fusing the cache append pays off. |
| [05 · Inkling relative bias](lessons/01-gpu-programming/16-attention/05-inkling-relative-bias/README.md) | Compute the learned bias from the 16-wide relative query inside each sliding-window tile. Carry the softmax sink and gate through the split merge. |

### Real-model benchmark matrix

| Decode path | Shapes on Radeon 8060S | Timed graph and baselines |
| --- | --- | --- |
| Qwen3.8-27B GDN | Batches 1, 8, 16. 16 key heads, 48 value heads, 128-wide keys and values, FP32 recurrent state. | Packed QKVZ and B/A through width-four convolution, recurrence, and gated RMSNorm. Compare vLLM packed Triton and tuned AITER gfx1151. [AITER tuning](https://github.com/ROCm/aiter/pull/8549) |
| Qwen3.8-27B full attention | Batch 1 at 1K, 8K, and 32K context. Batch 8 at 1K and 8K. 24 query heads, 4 KV heads, head dimension 256, BF16 cache. | Append K/V, read the paged history, merge splits, and apply the gate. Compare with AITER Unified Attention, AITER Paged Decode, and vLLM ROCm Segmented Attention with its launch configs swept on the same shapes. [AITER unified configuration](https://github.com/ROCm/aiter/blob/main/aiter/ops/triton/configs/gfx1151/triton/attention/unified_attention/DEFAULT.json) |
| Inkling 2 Mini static local attention | Batch 1 at 512, 1,024, and 8,193 context. Batches 8 and 16 at 8,193. 24 query heads, 8 KV heads, head dimension 128, window 1,024. | Projected inputs through clipping, short convolution, cache writes, attention, and gated merge. Compare against the draft vLLM RDNA kernels. [Inkling configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json) · [vLLM RDNA draft](https://github.com/vllm-project/vllm/pull/70848) |

Verify outputs and state or cache updates before timing. Run each path from the same original tensors, capture every required preparation launch, and keep the required preparation inside the fused kernel for fusion experiments. Tune the launch geometry on each declared workload, then retest selected configurations with fresh inputs and interleaved GPU graph timings. Report the gap to the fastest matched baseline on each shape and retain the measured trade-offs with the results. [Attention chapter](lessons/01-gpu-programming/16-attention/README.md) · [gfx1151 benchmark results](lessons/01-gpu-programming/16-attention/results/README.md)

## 17 · Quantized MoE

[Route one NVFP4 W4A16 layer](lessons/01-gpu-programming/17-quantized-moe/README.md) from top-k choices to a BF16 output. Carry forward the [NVFP4 format exercises](lessons/01-gpu-programming/14-quantized-matmul/nvfp4/format/README.md) and the [BF16 route worklist](lessons/01-gpu-programming/15-bf16-moe/expert-ownership/README.md).

| Track | What to measure |
| --- | --- |
| [RDNA 4 · W8A8](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/README.md) | [Expand expert weights](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/format/04-fp8-experts/README.md) and [restore routed FP8 WMMA results](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/01-routed-matmul/README.md). [Keep the two projections packed](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/04-packed-wmma/README.md), then [select tuned decode or prefill kernels](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/08-selector/README.md). [Track the roofline gap](experiments/nvfp4-moe-rdna4/README.md) across five geometries and 14 token counts. |
| [Expert formats](lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/README.md) | Decode one, two and four weights per lane. [Feed a routed dot](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/README.md) and check the [20-case progression](experiments/nvfp4-moe-format/README.md). |
| [Common path](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/README.md) | Apply the format 06 lookup to packed WMMA, widen gate/up loads and share packed data between half waves in both projections. |
| [Decode](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/README.md) | Split K across lanes, restrict palette work for short calls and size the two projection grids independently. |
| [Prefill](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/prefil/README.md) | Share decoded weights across row bands and compare shared-memory staging on long prompts. |
| [11 · Integrated dispatch](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md) | Choose among four schedules and inspect a live switch from four-row dots to WMMA. Verify [paired replays](experiments/moe-integrated-dispatch/README.md) against each selected standalone path. |
| [12 · Tuned dispatch](lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/12-tuned-dispatch/README.md) | Choose 16, 32 or 48 WMMA rows from the live descriptor. Match cooperative staging to the mean load and [measure the full graph](experiments/nvfp4-moe-workgroups/README.md). |
| [Replay and profile](experiments/nvfp4-moe-rdna3/README.md) | Use the recorded Qwen4-35B-A3B route choices and weights. Include all GPU work in graph time and verify outputs again after changing the routes. |
