# Prepared NVFP4 weights for routed experts on gfx1151

**Keep format 06 as the last projection lesson.** Building every expert's lookup table once makes sense for repeated use of frozen weights. Building it for a single projection lost on every input in the paired run. Layout changes also depend on how the consuming wave divides its work.

[Projection baseline](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/06-route-palettes/README.md) · [Full layer baseline](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md) · [Case comparisons](results/comparisons.csv)

The [panel shape experiment](../nvfp4-moe-aspect/README.md) varies both panel dimensions and compares aspect ratio, K alignment and offline tuning on held-out layer shapes.

## When does the expert palette pay off?

[Format 06](../nvfp4-moe-format/README.md) constructs a 4 KiB table per route on every call. The candidate builds one per expert and indexes it with the live expert ID. Neither version changes the checkpoint bytes. A table records all 256 possible scale keys, so the FP32 multiplier is the input that must remain fixed for its lifetime. A change to the multiplier requires rebuilding the table. Repacking must also be repeated when the underlying packed bytes or scale keys change.

The [paired run](results/confirm.json.gz) alternates A/B and B/A for 20 rounds per case, with a warm replay immediately before each timed replay. All output elements must match 06 bit for bit. For a set of 16 calls, call j selects `(ids + 13 × j) % E` with unchanged activations. All 16 outputs are checked. Setup runs inside the candidate graph in the first two rows. The baseline always includes route palette construction.

| Timed work | Lower medians | Median latency saved | Range | Paired wins |
| --- | ---: | ---: | ---: | ---: |
| Build once and project once | 0/20 | −3.00% | −9.51% to −1.15% | 14/400 |
| Build once and project 16 times | 20/20 | +1.91% | +0.53% to +6.11% | 380/400 |
| One projection using an existing table | 20/20 | +5.25% | +2.42% to +10.79% | 397/400 |

The format track requires a win on every case in both sweeps and at least 18 paired wins out of 20 per case. The 16-call graph won just 13 and 14 rounds for Qwen4 gate/up with distinct and repeated routes, and 15 for Qwen3 gate/up with repeated routes. The last row excludes setup and cannot earn a lesson. In the wider sweep the same cached reader improved 19 of 20 medians.

## Does tiling improve a one-row dot?

One wave owns a row of the projection. Each lane consumes eight packed weight bytes, one scale byte and one 16-byte palette record per K16. Adjacent lanes follow K. Splitting a row into panels changes the addresses at each panel boundary. All experiments keep the original low and high nibble order.

The [projection sweep](results/projection.json.gz) tested N × K panels of 64 × 64, 16 × 64, 16 × 128, 16 × 256, 32 × 128 and 64 × 128. Each layout was tested on both projections of the five [format shapes](../nvfp4-moe-format/README.md#workloads-and-timing), using the same seeded inputs and both distinct and repeated routing. The output contract is one FP32 dot per route and channel. This screen uses warm resident weights and excludes conversion to give each prepared reader a chance to win.

| Operand transformed | Lower medians vs cached row-major | Median latency saved |
| --- | ---: | ---: |
| Weights only | 0/120 | −12.75% |
| Scale keys only | 0/120 | −11.12% |
| Both | 0/120 | −18.31% |
| Adjacent gate and up rows | 0/10 | −29.10% |

The layout is `[E, N/TN, ceil(K/TK), TN, TK/unit]` with unit 2 for weights and 16 for keys. A source row r and K16 group g map to panel `(r // TN, g // (TK/16))` and position `(r % TN, g % (TK/16))`. Padding occupies only unused positions at the end of K. For example, K = 640 with TK = 256 pads to 768. For Qwen3.8 down this adds 90 MiB for packed bytes and keys. The raw `extra_bytes` field includes the expert LUT as well. The table alone costs 512 KiB, 1 MiB or 2 MiB per projection for 128, 256 or 512 experts.

The graph checks cover eager output, replay with changed and invalid IDs and restoration of the original routes. Each position-balanced sweep has 42 rounds for gate/up or 40 for down, with four replays per sample. The six single-use screen samples include conversion and lookup preparation. The short calls show large swings when interleaved with full-bank copies. Use the isolated warmed pairs above for the cache decision. The broad screen, including those disturbed measurements, is retained.

## What changes in a complete routed layer?

The clearest positive result was **tiling both projections for the MEDIUM schedule**. It improved all five measured shapes in both runs, winning 100/100 paired rounds in the first sweep and 120/120 in the repeat. In the repeat it saved 6.4–11.6% versus cached row-major weights. The same layout lost at 64 tokens on Qwen4 and 1,024 on Inkling. Across all 16 cases the cached native layout alone beat stock on 15 medians in the repeat, with 0.65% median savings. No candidate qualifies across the original workload.

The table uses the 24-round repeat. Times are per MoE call. Percentages give latency saved against the **cached row-major** column. W only and scales only change that operand in both projections. Gate/up, down and both change weights and keys together. Paired K128 stores matching gate and up windows together.

| Shape | T | Stock µs | Cached µs | W only | Scales only | Gate/up | Down | Both | Paired K128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 1 | 75.8 | 73.4 | -2.3% | -0.1% | -3.4% | +0.9% | -2.6% | -1.2% |
| Qwen4 | 8 | 411.7 | 404.6 | -4.3% | +0.4% | -5.3% | +1.3% | -4.1% | +1.1% |
| Qwen4 | 64 | 1,520.6 | 1,502.3 | -12.6% | -0.8% | -5.7% | -7.3% | -13.1% | -0.8% |
| Qwen4 | 316 | 2,649.3 | 2,664.3 | +9.9% | +2.3% | +13.2% | -4.2% | +8.6% | -11.1% |
| Qwen4 | 632 | 3,641.6 | 3,613.1 | +13.5% | +0.7% | +12.5% | -2.5% | +10.0% | -20.4% |
| Qwen4 | 8,027 | 16,808.4 | 16,773.6 | -0.7% | -0.9% | +1.9% | -1.4% | -1.5% | +1.4% |
| Inkling | 1 | 211.1 | 206.7 | +2.7% | +6.6% | +2.9% | +3.2% | +4.8% | +0.9% |
| Inkling | 16 | 1,932.0 | 1,921.9 | +0.9% | +4.9% | +3.8% | +3.0% | +7.0% | +3.8% |
| Inkling | 256 | 3,348.5 | 3,338.1 | +3.1% | +3.5% | +6.7% | +3.4% | +10.2% | +4.3% |
| Inkling | 1,024 | 6,464.6 | 6,451.2 | -1.7% | -0.6% | -0.6% | -1.7% | -2.0% | +2.2% |
| Gemma4 | 1 | 169.5 | 165.9 | +8.2% | +5.4% | +1.2% | +7.1% | +8.9% | +2.7% |
| Gemma4 | 632 | 4,132.0 | 4,119.9 | +5.1% | +1.8% | +2.7% | +4.2% | +6.6% | +0.5% |
| Qwen3 | 1 | 115.1 | 110.7 | -3.6% | -2.7% | -2.1% | -0.5% | -2.2% | -0.3% |
| Qwen3 | 632 | 3,634.6 | 3,619.4 | +12.2% | +1.9% | +11.0% | +0.2% | +11.6% | -10.1% |
| Qwen3.8 | 1 | 154.2 | 151.5 | +7.6% | +1.9% | +6.3% | +0.6% | +6.6% | -0.6% |
| Qwen3.8 | 632 | 7,985.5 | 7,975.2 | -0.5% | +2.3% | +3.0% | +3.4% | +6.4% | +0.1% |

* **Qwen4 changes direction with row count.** Gate/up-only tiling won all 24 rounds at 316 and 632 tokens and lost all 24 at 1, 8 and 64 tokens. At 632, pairing gate and up at K128 cost 20.4%. Tiling only the weight bytes in both projections saved 13.5%. One fixed layout has to serve both decode and prefill unless a second packed copy is available.
* **The working set matters.** Tiling both projections for Gemma 4 at one token saved 37.4% in the single-address sweep and 8.9% with three copies. For Inkling at one token, tiling just the keys saved 16.9% at one address and 6.6% with two copies. Neither measurement predicts how often a serving workload reuses those bytes.
* **Keep the existing lane groups.** The four-lane cap lost all six median comparisons in row-major storage. With panels it beat the native cached baseline on two of six cases. Adjacent whole rows improved 10/16 medians by a median of 0.52% across all cases. No physical repack in the first sweep won a single case when its conversion was charged to that call.

### How long must the checkpoint stay in use?

Use the separately timed preparation and steady-state medians within the first sweep for a rough estimate. Subtract the common LUT setup from the repack cost and divide by the saving per call. Round up only when the saving is positive. For example, Qwen4 gate/up-only at 316 tokens costs about 3.66 ms extra and saves 318 µs, giving **12 calls** to break even. Inkling at 256 tokens needs **22 calls** to cover 7.12 ms of tiling both projections at 331 µs saved per call. These estimates assume the same workload repeats. A slower decode can erase the prefill savings.

The full-layer tests replace the packed layout without padding. Keeping a second full layout instead requires another `3 × E × H × I × 9 / 16` bytes per layer. That is 432 MiB for Qwen4, before the two 1 MiB lookup tables. The experiments keep multiple layouts in memory for controlled comparisons.

### Readers and measurements

[The first sweep](results/layers.json.gz) uses one set of GPU addresses. [The repeat](results/windows.json.gz) rotates across distinct copies until the active experts cover at least 64 MiB of packed weights and keys. Both time full integrated graph execution from BF16 hidden states and routing through grouping, gate/up, activation, down, weighting and final reduction. Expert selection, allocation, compilation, host updates and model execution outside this layer are excluded. The first sweep runs 20 or 24 interleaved rounds with eight replays per sample through eight tokens and one thereafter. Both sweeps warm the same graph before the timed replay. The repeat times a graph with one invocation per copy and divides by the number of copies. The first sweep also measures each conversion plus one invocation as a chain of two graphs in six additional rounds. The repeat measures K128 gate/up window preparation separately. The repeat changes the working set for small calls. Compare variants within each run.

* `11` runs the unmodified integrated lesson. `cache` reuses expert-indexed tables for both projections. The other candidates use this same cache. The original scratch allocation stays available to every variant.
* `weights` and `scales` each tile just that operand in both projections. `gate`, `down` and `both` tile both operands in the named projections. These variants use 16 × 128 panels, reducing TK to 64 when necessary to avoid padding.
* `short` uses 16 × 64 panels and a K64 WMMA window per lane. `wide` takes the largest of 256, 128 or 64 that divides K, independently per projection. `four` caps dot groups at four lanes in row-major storage and `four_panels` does the same on 16 × 128 panels. Only cases where the cap changes ownership are included.
* `pair` interleaves complete gate and up rows. `window` instead stores `[E, I, H/128, 2, 128/unit]`, so the gate and up chunks for one K128 range are adjacent. Down uses the original row order in both cases.

Each reader must reproduce the stock graph on original and modified routes with invalid and duplicate IDs. The two four-lane variants change the reduction order. They must satisfy `abs(error) ≤ 0.008 + 0.018 × abs(stock)`. Other readers require exact equality. A first development run captured an empty graph by retaining the default stream. Another failed an output check when helper-only changes shared compiled names. The scripts now obtain the stream during capture and use distinct kernel names for each full-layer reader. Neither failed check produced accepted timings.

On the Radeon 8060S, the runs used PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and FlyDSL 0.4.1. Qwen4 uses [recorded routes](../qwen4-bf16-comparison/routing/replays/queue1/manifest.csv). All checkpoint weights, scales and hidden states are synthetic. The other four shapes use seeded synthetic routes too. The activation is SiLU for Qwen, GELU-tanh for Gemma 4 and SiTU with both caps set to 7 for the Inkling shape. These synthetic shapes are independent of the earlier Inkling model replay.

## Reproduce

The [CPU report](report.py) checks source hashes, Qwen4 trace hashes, case coverage, sample counts and the saved errors before recomputing [the CSV](results/comparisons.csv). Latency saved is 100 × (1 − candidate median / baseline median). A positive value favors the candidate. The CSV uses the original lesson for single-use comparisons and the cached native layout for steady-state layout comparisons. The 16-call columns time the complete sequence. Setup columns report the median over five repetitions excluding allocation.

```bash
b=experiments/nvfp4-moe-prepared
python3 "$b/report.py"
```

Run the four suites sequentially on an otherwise idle GPU from the repository root. The scripts generate readers in temporary directories. They depend on the exact lesson sources and the five declared shapes. They do not modify any lesson or production kernel.

```bash
export FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6
out=$(mktemp -d)
pixi run --frozen python "$b/projection.py" "$out/projection.json"
pixi run --frozen python "$b/confirm.py" "$out/confirm.json"
pixi run --frozen python "$b/layer.py" "$out/layers.json"
pixi run --frozen python "$b/windows.py" "$out/windows.json"
python3 "$b/report.py" --results "$out" --write
```
