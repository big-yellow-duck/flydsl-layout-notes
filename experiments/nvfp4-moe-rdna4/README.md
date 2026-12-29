# RDNA 4 · NVFP4 experts with W8A8 compute

[Use the selector](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/08-selector/README.md) · [Explore the grid](selector.html) · [All 70 timings](timings.md) · [Read a preset](PRESETS.md) · [All presets](presets.json) · [Tune and verify](TUNING.md)

[Compare vLLM with stock](integration/README.md) · [Weight repacking](prefill/README.md) · [Prepared palette](palette/README.md)

Lesson 08 mirrors [vLLM PR #78656](https://github.com/vllm-project/vllm/pull/78656) at `db44ef65`. It is a dispatch exercise outside the optimization progression. The [timing table](timings.md) marks which earlier specialist to keep when the PR choice fails the paired comparison.

On GPU 1 the PR schedule beat tuned lesson 04 on **70/70** shapes. Against the relevant specialist it won **62**, reused **one** and lost **seven**. Keep lesson 05 for Qwen4 at M = 1 and 2, Qwen3 at M = 1, 2 and 4, and Gemma4 at M = 1 and 2. The largest paired regression was 0.80%. The [earlier cross-branch comparisons](branches.csv) use separate trials.

**52/70** shapes reached at least 85% of the calibrated roof. All 50 cases through M = 512 reached that threshold. Only two of the remaining 20 did. The [per-shape results](timings.md) include the lower K16 compute reference separately.

One call starts with resident BF16 tokens, NVFP4 checkpoint bytes and router outputs. It ends with the weighted sum of all selected experts in BF16. The timer includes constructing worklists, converting activations twice, decoding weights, applying block and expert scales, both projections, activation and reduction. The expert bank stays packed. Graph capture, compilation, memory allocation and router scoring are outside the interval.

The five geometries, activations, seeds and 14 token counts per geometry come from the [RDNA 3 selector study](../nvfp4-moe-selector/README.md). A different grid size in PyTorch's GPU random-number kernels can give different routes even with the same seed. [matched_inputs](common.py) reconstructs the 40,960-thread draw layout on this card. The [audit](audit.py) checks every per-expert route count against the original sample.

Open [selector.html](selector.html) locally and select a cell to see the full-layer latency, timing budgets, scratch space and both kernel layouts. Use the arrow keys to move between cells. **Use this preset in lesson 08** expands the exact configuration and a Python example. The file includes the data for all 70 cases and works offline.

## Which implementation runs?

| Input pattern | Work done by the selected kernels |
| --- | --- |
| Single tokens and very short batches | Assign original slots directly to subgroups. Quantize BF16 values in registers and feed signed FP8 codes to dot4. A down kernel can also sum the slots. |
| Several routes per expert | Group the routes. Share weight loads across rows, split K between waves or use a small workgroup tile. Gate/up and down can use different methods. |
| Long prompts | Share both FP8 panels across waves. Accumulate each K16 partial in FP32, apply its scale and trim partially occupied tiles. Column windows can limit the scratch space for the final reduction. |

The [preset table](presets.json) maps each geometry and token count to one full implementation. The host selector makes a shape lookup. The GPU computes the list of active rows from the current IDs on every invocation. The measurements retain at least 256 MiB of active checkpoint bytes across the graph's calls, rotating weight addresses when one call would be smaller.

The [grid](grid.csv) lists the HIP kernel count, memory clears and submission order for each shape. Seventeen direct schedules use two kernels per call. The remaining 53 group routes by expert. Of these, 16 use three kernels, 30 use five, five use seven, one uses eleven and one uses twelve. Some fuse the gate output with activation quantization or the down projection with slot reduction. [Captured graphs](results/graph_nodes.jsonl) check the launch count independently of the timing loop.

## How the lessons qualify

The [paired progression](progression.csv) covers lessons 01 through 07. A win requires a smaller median, positive median paired savings and a strict majority of faster rounds on every declared case. Lessons 05–07 are branches from tuned lesson 04. Lesson 08 adds a shape lookup and exposes the PR schedules, including losses and identical dispatches. The `decision` column in [grid.csv](grid.csv) reports which kernel choice to keep on this device. A reused dispatch earns no speedup credit.

The [standalone checks](results/standalone.jsonl) use isolated copies of every solution, starter and temporarily completed practice. [Paired measurements](results/qualified.jsonl) include changed routes and a bitwise check of automatic versus pinned execution. See the [numerical caveats](integration/README.md#numerical-checks) for other draws and checkpoint weights.

## How to read a row

M counts input tokens. Each token selects S slots. H is the hidden width and I the intermediate width. Gate/up uses H input channels for 2I outputs and down uses I inputs for H outputs. Both start from packed E2M1 weights, one E4M3FN scale per K16 group and one FP32 factor per expert and projection.

For a routed call with R = M × S slots and U active experts, the [RDNA 3 study](../nvfp4-moe-roofline/README.md#how-to-read-the-roof) uses the following model. Each multiply-add counts as two operations. The byte count assumes each active expert is read once.

```text
work            = 6 × R × H × I
minimum bytes   = 3 × U × H × I × 9/16 + 4 × M × H + 8 × R + 8 × U
read time       = minimum bytes / streaming rate
projection time = (work / 3) × (2 / gate rate + 1 / down rate)
ideal time      = max(read time, projection time)
roof reached    = ideal time / median layer time
85% budget      = ideal time / 0.85
```

The first term in the byte count includes each scale. The remaining terms count the BF16 input and output, a router ID and coefficient per slot, and the two FP32 expert factors. The two projection rates can differ if the selector uses dot4 for one and WMMA for the other. Use matching time and throughput units.

[grid.csv](grid.csv) records the layout of each projection, the finish settings, work, scratch, medians and the time to remove for a case to reach 85%. The arrays use the field order in the [standalone selector](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/08-selector/solution.py). [issued.py](issued.py) also models the arithmetic issued for padded lanes, K groups, top-k slots and rows. The score uses **useful** work. Empty lanes cannot improve the result by doing extra arithmetic.

## Which roof?

On GPU 1, a Radeon AI PRO R9700 (gfx1201), [the first calibration](results/calibration-first.json) and [the repeat](results/calibration.json) used PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and FlyDSL 0.4.1. Use the fastest 21-sample median per control from the two runs.

| Control | Measured rate | Use |
| --- | ---: | --- |
| Streaming reads | 631.88 GB/s | Minimum payload time |
| Dense FP8 matmul | 225.10 TFLOP/s | WMMA projection time |
| Register FP8 dot4 | 92.04 TFLOP/s | Dot projection time |
| Register FP8 WMMA | 269.33 TFLOP/s | Instruction comparison |
| Register FP8 WMMA with decode and K16 scaling | 157.06 TFLOP/s | Secondary K16 column only |

**How can a call score above 100%?** The denominator is a measured control. The model charges for one read of every active scale and weight byte at the streaming rate. A graph can reuse data between calls, and the streaming test uses a different access pattern. A score of 105% on a bandwidth-limited row means its ideal payload divided by its time was 1.05 times the streaming rate. It does not measure bytes crossing the memory bus. The [address controls](TUNING.md#validate-the-memory-counters) repeat short calls with a larger checkpoint rotation and with only the scale addresses changed.

The K16 comparison helps distinguish weight format costs from tile and scheduling costs. An E2M1 weight maps exactly to E4M3FN before scaling. Its block scale can change every 16 input channels. Each wave forms the K16 partial in FP32 and scales it into the running sum. The dense FP8 comparison can keep accumulating directly into WMMA registers.

The [separate register test](limits.py) varied wave tile, unrolling and accumulator grouping for 216 configurations. Its [raw timings](results/limits.jsonl) and [compiler metadata](results/limits-isa.jsonl) are independent of the two calibration files.

| Work in the register loop | Best TFLOP/s |
| --- | ---: |
| WMMA | 290.84 |
| Decode nibbles, then WMMA | 262.97 |
| WMMA, then scale each K16 partial | 163.66 |
| Decode, WMMA and K16 scaling | 156.78 |

On a compute-limited WMMA case, 85% of the dense rate would require **191.33 useful TFLOP/s** from the entire layer. All 216 variants in this first experiment fell short before accounting for global memory, routing and the activation.

A [second register experiment](results/dual-check.jsonl) tested whether scheduling pairs of FP32 multiply-adds by hand would help. It fixed the tile and unroll factor in 20 matched groups. All 176 explicit schedules produced the same checksum as their compiler controls. The compiler won every group. Its best result was 151.97 TFLOP/s, versus 146.23 for the best explicit schedule. The [instruction counts](results/dual-check-isa.jsonl) show that LLVM already paired many of the multiply-adds. These are register-loop rates, separate from full-layer measurements.

A [longer register loop](prefill/README.md#where-the-k16-loop-spends-time) that reuses the same operands reached **222.67 TFLOP/s** with K16 scaling on GPU 1. It held eight independent WMMA results in registers before scaling. Its margin over 191.33 TFLOP/s still has to cover operand loads, decoding, partial tiles, routing and both output stages. These controls measure particular instruction sequences and do not establish an upper bound on the full layer.

## Reproduce the work

The [protocol](PROTOCOL.md) defines the comparisons. [Tuning and verification](TUNING.md) shows how to rerank every compatible preset, verify the saved results on a CPU and repeat the GPU runs. The [search inventory](search.csv) links trial counts and rejected candidates to [source snapshots and raw measurements](results/archive.csv).

The [selector](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/08-selector/README.md) is self-contained. It uses host tensor shapes and has no dependency on this experiment. Copy its solution to run the full layer. Pin a measured preset with `config=` when comparing neighbors. For unmeasured sizes, the automatic selection uses a nearest-power-of-two heuristic.
