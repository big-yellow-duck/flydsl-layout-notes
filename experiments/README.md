# GPU experiments

[FP8 W8A16 on RDNA 3](fp8-w8a16-rdna3/README.md) records the Qwen3.8 projection sweeps, decode ablations, compiler scheduling experiments and rejected variants.

[BF16 expert ownership and prefill](bf16-expert-ownership/README.md) preserves the graph sweeps, profiler evidence and rejected schedules behind the Qwen4 expert lessons.

[Qwen4 expert routing](qwen4-bf16-comparison/README.md) provides the original comparison, the mixed-request capture method, per-layer distributions and replay fixtures.

[RDNA 4 NVFP4 W4A8](nvfp4-rdna4/README.md) records WMMA scheduling, LDS buffering, addressing, cache and checkpoint preparation trials.

[NVFP4 MoE on RDNA 3](nvfp4-moe-rdna3/README.md) replays Qwen4 routing on a seeded packed checkpoint and records the full-graph comparisons, stage counters and rejected experiments.

[Integrated MoE dispatch](moe-integrated-dispatch/README.md) checks the BF16 and NVFP4 selectors against the retained kernels. Follow a one-slot edit through a captured graph, then compare timings, workgroups and resource use.

## Skinny GEMM research

These experiments preserve the profiling, parameter searches, unsuccessful variants, and source snapshots behind the skinny lessons. The main course follows **09 → 10 → 10a → 10b → 10c → 12** in the [matmul index](../lessons/01-gpu-programming/13-matmul/README.md).

| Experiment | Preserved evidence |
| --- | --- |
| [Combined wave-local prefetch](wave-local-prefetch/README.md) | Original lesson-10 kernel, practice, counters, cache/unroll tuning, and verification; its native builder is retained in 10c |
| [Wave specialization](wave-specialization/README.md) | Former lesson 11; dedicated loaders, LDS ring, hardware barriers, semaphore protocols, searches and raw verification |
| [HipKittens four-wave pattern](hipkittens-four-wave/README.md) | All-wave fine instruction interleaving and its controlled ablations |
| [Torch strategy](torch-strategy/README.md) | Actual hipBLASLt selections, profiler counters, operand-path prototypes and tuning |
| [MXFP4 paired-K B staging](mxfp4-w4a16-optimization/paired-k-b-staging/README.md) | Former lesson 05, its eight-byte load layout, and [tuned checkpoint-to-output timings](mxfp4-w4a16-optimization/README.md#independently-tuned-checkpoint-native-and-cooperative-fused-kernels) |
| [Unfused NVFP4 dequantization and matmul](nvfp4-staging/unfused-layout-gfx1151.md) | Dense weight orientation on gfx1151, with BF16 and FP16 timings for 290 cases |
| [RDNA 4 W4A8 WMMA feed](rdna4-w4a8-prefetch/README.md) | Lane-packed weights, fragment LDS and folded scaling measured with lesson 06’s prefetch loop |

[Lesson 12 explains why prefetch remains the course strategy](../lessons/01-gpu-programming/13-matmul/12-operand-paths/README.md#why-the-course-keeps-prefetch). Wave specialization gave limited gains across the declared workloads; the retained A operand path is stronger for M=32. These measurements apply to gfx1151 and the tested shapes.

[course-restructure.json](course-restructure.json) records the original native source hashes and archive locations. Raw result records and source snapshots retain their original producer paths, dates, and hashes. The runnable experiment kernels retain their native implementations. Their entry points check correctness, and the tuning scripts print a JSON report to stdout with progress on stderr.

From the repository root, reproduce archived default correctness and figures with:

```bash
pixi run python experiments/wave-local-prefetch/solution.py --check-only
pixi run python experiments/wave-specialization/solution.py --check-only
python3 experiments/wave-local-prefetch/draw_figures.py
python3 experiments/wave-specialization/draw_figures.py
```

Archives live outside `lessons/`, so course discovery does not treat research kernels as additional practice stages. Archived script docstrings and captured command records may name the original lesson paths.
