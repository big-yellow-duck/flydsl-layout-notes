# Choosing a BF16 projection kernel on gfx1201

Every path consumes the same contiguous BF16 hidden states `A[M,K]` and checkpoint rows `W[N,K]`. They accumulate in FP32 and return a contiguous BF16 `C[M,N]`. The original linear method stays available for every shape.

## What changes between kernels?

| Path | Work assigned to a wave | How partial sums meet |
|---|---|---|
| [Original WMMA](kernel.py) | An output tile with both inputs staged through LDS | WMMA accumulators stay with that wave |
| [Wave dot](dot.py) | One or more column groups sharing the same hidden rows | XOR shuffles reduce FP32 sums within each lane group |
| [Local split-K](local_k.py) | A disjoint part of K for the same output tile as the other waves | One wave sums FP32 fragments in LDS and writes the result |
| [WMMA prefetch](projection.py) | A distinct part of a larger output tile | Accumulators stay local while each wave stages future operand fragments |

The [native weight lesson](../../lessons/01-gpu-programming/13-matmul/17-native-transposed-b/README.md) and [wave dot lesson](../../lessons/01-gpu-programming/13-matmul/18-wave-dot/README.md) compute the same `C[0,35]`. The experiment adds independent choices for the remaining weight shapes. The local split and prefetch kernels compete per shape. Neither takes over an entire M range.

### Wave dot for a few rows

Each lane reads eight BF16 elements from A and W with one 128-bit copy per vector. Four packed pair operations accumulate into FP32. Choosing `lanes=16` gives two independent reductions per wave. Increasing `cols` reuses A across more weight rows, while `chains` separates dependent sums. The final stage checks the K index when a lane group would cross the end of a row. This covers the `K=5472` projection even with 32 lanes and two unrolled vectors.

In the [lesson counter capture](coursepmc.csv), shape 56 has `M=1, N=28672, K=8192`. All three paths fetched about 448 MiB.

| Path | VGPRs | LDS bytes | Scratch bytes |
|---|---:|---:|---:|
| vLLM | 176 | 65,536 | 0 |
| Native WMMA | 256 | 50,176 | 0 |
| Wave dot | 40 | 0 | 0 |

Dot reduced register pressure and removed LDS. Its 1,835,008 texture load instructions exceed the native WMMA count of 1,376,256 because the input is reread across waves. A streamed weight still dominates the cost. On the biggest weights the baseline already moves nearly 640 GB/s of weight data.

### Local split-K for limited output parallelism

For a `16×16` output tile and `stage_k=512`, four waves can each compute 128 consecutive K values. The other option gives each wave every fourth K16 fragment. A and W move directly into WMMA register fragments. Each lane owns eight FP32 values in this example. It publishes two four-value vectors in LDS. After one workgroup barrier, wave 0 sums the other three fragments into its own accumulators.

The LDS footprint in bytes is `4 × group_tile_m × group_tile_n × waves_k`. The reduction needs no global partials, output clearing pass or second kernel. The cost of duplicating the output accumulators and reducing them explains why more splits can hurt.

### Prefetch when there are enough rows

Here the waves compute different output coordinates. The block reads whole 128-bit fragments from LDS. `pad=-1` selects an XOR swizzle that keeps each vector intact. Nonnegative values add that many BF16 elements to the shared row pitch.

| `schedule` | Operand issue order |
|---:|---|
| 0 | Load and consume one K16 fragment at a time |
| 1 | Alternate two register sets, issuing the next read alongside the current update |
| 2 | Issue two K16 reads before the two WMMA updates |

`stages` independently selects one or two LDS buffers. A scheduling barrier constrains instruction motion inside a wave. The workgroup barriers protect LDS reuse across waves. Positive `group_m` groups nearby M tiles first. Negative values group N tiles first. The launcher shortens a group when necessary to divide the grid.

For `N=101024`, 394 complete 256-column tiles cover 100,864 columns. The final block has 160 valid columns. Finite buffer reads handle missing rows of W. A predicate on C prevents the 96 excess stores from landing in the next output row. Full blocks use the normal store path.

## What the profiler changed

An [early rocprofv3 comparison](prefetch_pilot.csv) used shape 53 at `M=2048, N=K=8192`. These measurements drove the later search over LDS layouts and fragment issue order. The original row uses the starting WMMA configuration. The wide and double-buffer rows use a `128×128×64` tile, a `4×2` wave layout and N-first traversal in groups of four.

| Pilot | VGPRs | LDS bytes | Bank conflicts / active LDS indices | Fetch size, MiB |
|---|---:|---:|---:|---:|
| Original | 232 | 20,480 | 33,554,432 / 134,217,728 | 3,688.8 |
| Wide swizzled reads | 176 | 32,768 | 0 / 134,217,728 | 2,655.8 |
| Two swizzled buffers | 248 | 65,536 | 0 / 134,217,728 | 1,923.0 |
| vLLM | 256 | 34,816 | 0 / 84,025,344 | 1,295.8 |

These are counter medians over three dispatches. A change that removes conflicts can also increase register use or leave less LDS for other waves. The [timing checks](README.md) decide which variants are retained.

## Addressing and compilation

[The shared launcher](execute.py) slices rows or weight columns when necessary to keep each BF16 buffer below 2 GiB. A column slice of C retains the full output pitch. Every launch is inside the timed graph. On a single launch the input and output views require no copying.

The selector uses the exact key `(M,N,K)`. The JIT cache is separate. The dynamic kernels key compiled code by kernel, device, compile-time settings and alignment guarantees. Dot also specializes the small row count and the presence of a K tail. The tiled WMMA path specializes the presence of an N tail. This permits different exact shapes to reuse a compiled kernel.
