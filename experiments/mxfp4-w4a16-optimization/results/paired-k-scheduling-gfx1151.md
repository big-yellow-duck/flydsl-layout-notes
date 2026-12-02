# Paired-K prefetch and WMMA scheduling on gfx1151

These runs use the layer-zero Quark Qwen down projection on the Radeon 8060S, with N=5120, K=17408 and FlyDSL 0.4.1. The **shared layout** reuses the 64-channel prepared weights used at M=1 and 8. The **128-channel layout** pairs K words eight rows apart and requires a separate offline packing. The fused kernels issue 64-bit packed-weight loads for both layouts. Each still decodes eight channels with the register LUT and writes the same logical BF16 tile to LDS.

## Confirmed graph timings

Microseconds per GEMM exclude weight preparation. Each row uses its own same-run lesson baseline. The last column is the median of per-seed paired latency changes across six held-out seeds. Screening used separate seeds. Every timed graph was checked against the decoded checkpoint reference and replayed with flipped weight signs, poisoned output and a trailing sentinel.

| M | Paired layout and change | Lesson (µs) | Paired, shipped schedule (µs) | Paired, revised schedule (µs) | Revised vs lesson |
|---:|---|---:|---:|---:|---:|
| 32 | Shared, compiler scheduling boundary after the first K=16 half | 346 | 371 | 305 | −11.8% |
| 128 | Shared, K unroll 4 → 1 | 796 | 819 | 780 | −1.5% |
| 128 | 128-channel, K unroll 4 → 2 | 796 | 814 | 777 | −1.8% |
| 512 | Shared, add 8 BF16 elements to the LDS row pitch | 3198 | 3182 | 3151 | −1.6% |
| 512 | 128-channel, split-K 2 → 1 | 3198 | 3225 | 3023 | −5.5% |

## What the controls show

**M=32.** Changing only lane ownership on the ordinary row-packed buffer took 390 µs. The wider shared-layout copy brought that to 371 µs. Adding a single compiler scheduling boundary to the shared-layout kernel brought it to 305 µs. In the steady-loop assembly, the first B load moved from after six WMMA instructions to before the first WMMA. Each iteration of the unrolled loop still contains six 64-bit B loads, sixteen WMMA instructions and four hardware barriers. Between these two shared-layout kernels, rocprofv3 reported 40% fewer vector-memory wait cycles, 22% fewer LGKM wait cycles, and an LDS bank-conflict metric of 3.33% for both. Compiler VGPR use fell from 131 to 121, with zero spills in both cases. Moving the next B load to the middle in source while leaving the compiler unconstrained took 369 µs. The fastest confirmed ordinary-layout control took 326 µs.

**M=128.** With shipped unroll 4, the shared layout issued 22% fewer global load instructions across the dispatch than the lesson. In the selected counter passes, vector-memory wait fell 46%, LGKM wait rose 68%, and barrier wait rose 71%. The LDS bank-conflict metric stayed at 6.67%. Unroll 1 reduced the shared kernel’s loop body from 1,835 to 466 static instructions and compiler VGPR use from 256 to 248. Each loop iteration now covers one stage instead of four. Reported spills dropped from four to zero, but the original unrolled steady loop also had zero scratch loads or stores. This supports an instruction-scheduling and register-lifetime explanation. The counters cannot assign a unique cost in microseconds to each wait or spill. Holding two stages of B in flight took 865 µs for the shared layout and 855 µs for the 128-channel layout. The fastest confirmed ordinary-layout control took 788 µs.

**M=512.** The 128-channel layout benefited most from disabling split-K. It issued 640 waves instead of 1,280, avoided the partial-result workspace and reduction, and rocprofv3 reported 232 allocated VGPRs and zero scratch bytes versus 256 and 76 on its split-2 schedule. The same split-1 change on shared packing took 3418 µs. With the ordinary layout, split-1 took 3183 µs. The benefit depends on the interaction of the schedule and the packing. The shared layout can keep one weight copy across the tested M values, though it gives up the larger gain at M=512.

## Reproducing the investigation

The archive contains the source diffs, exact configs, raw graph batches, shuffled dispatch order, per-dispatch hardware counters and steady-loop ISA summaries. Profile traces and graph timings were collected separately. The VM, LGKM and barrier counters overlap and should not be added as a wall-clock breakdown. [Raw results](paired-k-scheduling-gfx1151.json) · [Replay and profiler worker](../profile_paired_k.py)

From the repository root, pass the directory containing the two layer-zero down-projection byte dumps. To benchmark the M=32 and M=128 revisions and the unroll controls for M=512, use the verify round. The verify512 round compares split-K and LDS padding at M=512.

```bash
worker=experiments/mxfp4-w4a16-optimization/profile_paired_k.py
pixi run python "$worker" --benchmark verify --weights /path/to/dumps --output /tmp/paired-graph.json
pixi run rocprofv3 --selected-regions --kernel-trace -d /tmp/paired-trace \
    -o trace --output-format csv -- python "$worker" --profile selected \
    --weights /path/to/dumps --output /tmp/paired-order.json
```

Use the archived extra-counter YAML and PMC groups for the hardware-counter passes. Match each recorded dispatch sequence to the CSV rows in increasing dispatch-ID order.
