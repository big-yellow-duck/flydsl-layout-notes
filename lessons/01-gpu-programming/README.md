# GPU data movement and execution

A layout describes positions; a kernel uses those positions to access values. This section follows the path from a source view through thread ownership, memory transfers, arithmetic, and output validation. Complete the [layout algebra section](../00-layout-algebra/README.md) first, especially block selection and thread/value ownership.

Follow the lessons in order. Start with a full tile so the copy operation is easy to trace, then introduce partial tiles and measurement.

| Lesson | Follow the example to learn how to… |
| --- | --- |
| [08 · Tiled copy](08-tiled-copy/README.md) | Combine ownership with a copy atom, partition each thread's views, and transfer values. |
| [09 · Register fragments](09-register-fragments/README.md) | Load temporary per-thread storage, add matching values, and store the result. |
| [10 · Predicates and tails](10-predicates-and-tails/README.md) | Derive candidate indices and guard every memory access in a partial tile. |
| [11 · Vector addition](11-vector-addition/README.md) | Assemble a complete launch that handles full tiles and a partial final tile. |
| [12 · Inspect and measure](12-inspect-and-tune/README.md) | Compare copy widths using correctness checks, generated instructions, and GPU event timings. |
| [13 · BF16 matmul](13-matmul/README.md) | Build BF16 matmul from naive dot products through WMMA, LDS tuning, prefetch, measured parameter tuning, skinny split-K, independent wave tiles, synchronization scope, cache policy, K-loop unrolling, LDS buffer depth, measured operand paths, targeted M/N/K guards, mixed-width edge loads, B register staging, native checkpoint weights and wave dot products in twenty-five stages. |
| [14 · Quantized matmul](14-quantized-matmul/README.md) | Learn MXFP4, MXFP8 and NVFP4, use FP8 WMMA on RDNA 4 and fuse [FP8 W8A16](14-quantized-matmul/fp8/README.md) with BF16 dot or WMMA on RDNA 3. |
| [15 · BF16 MoE](15-bf16-moe/README.md) | Follow a routed PyTorch layer, trace [expert ownership and fusion](15-bf16-moe/expert-ownership/README.md), [tile dispatch](15-bf16-moe/prefil/medium/README.md) and [dedicated prefill kernels](15-bf16-moe/prefil/README.md), then compare complete graph replays with vLLM Triton and [integrate the four schedules](15-bf16-moe/07-integrated-dispatch/README.md). |
| [16 · Attention](16-attention/README.md) | Update Gated DeltaNet state, decode paged grouped-query attention, and add Inkling relative bias inside the attention tile. |
| [17 · Quantized MoE](17-quantized-moe/README.md) | [Decode routed weights](17-quantized-moe/nvfp4/format/README.md), run NVFP4 W4A16 projections and tune them on recorded Qwen4 routing. [Choose among six schedules](17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md) in one launcher. [Run RDNA 4 W8A8 decode and prefill](17-quantized-moe/nvfp4/rdna4/README.md) with a [shape selector](17-quantized-moe/nvfp4/rdna4/w8a8/08-selector/README.md). |

For each diagram, identify whether its cells contain offsets, candidate indices, or data values. Follow one thread through the example before tracing the full block. Complete `practice.py`, run the supplied checker, then compare the commented `solution.py`. Run commands from the repository root in the [configured GPU environment](../../README.md#set-up-and-start).

The copy and fragment lessons use complete tiles. The tail and vector-add lessons introduce per-value bounds checks. The measurement lesson returns to evenly divisible inputs so it can study copy width under a fixed ownership plan.

The matmul series keeps BF16 inputs/output and FP32 accumulation. Stages 00–08 compare naive, coalesced, register-tiled, LDS, and WMMA kernels at M=N=K=1024; stages 09–12 target declared skinny shapes. Compare the 1024³ stages with GPU `torch.matmul` using `pixi run matmul-bench`; timing stays separate from correctness. Stages 09–12 use dedicated benchmarks for skinny outputs. The skinny path follows 09 → 10 → 10a → 10b → 10c → 11 → 12. Stages 10–10c separately teach independent wave tiles, synchronization scope, B cache policy, and K-loop unrolling. Stage 11 compares one and two LDS slots under the same prefetch schedule. Dedicated loading waves and semaphore handoffs remain [research experiments](../../experiments/README.md). Stage 12 profiles the actual hipBLASLt calls and selects direct A registers or A LDS staging while preserving B's coalesced path. Lesson 14 follows MXFP4, MXFP8, and NVFP4 from the byte encoding to standalone decode and fused WMMA staging.

[Course overview](../../README.md) · [Roadmap](../../ROADMAP.md)
