# RDNA 4 NVFP4 · WMMA optimization trials

This is the measurement history for [W4A8 lessons 03–08](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/README.md). Each optimization needs a repeatable benefit over its control to enter the course. A gain for one geometry can justify an option even when another geometry wins the subsequent tuning pass.

## Screening scale reads at M=128

[Confirmation and adopted selector](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/tall-words.md) · [Timings and register counts](results/wmma_128.csv) · [All samples and ISA metadata](results/wmma_128.json.gz) · [Selector before the screen](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/lds-words.md)

We held the existing tile and K partitions fixed on nine model projections. For each compiler, the two R9700s divided the projections between them. Each BF16 graph included conversion and projection with two alternating inputs and at least 128 MiB of rotating packed weights and scales. Each of three warmups and 13 shuffled rounds used a settling replay and three timed replays per version. Changes below are median paired changes in time. Negative values mean faster execution.

Variant 4 reads four adjacent LDS scales on demand and places a scheduling barrier after operand reads on every second K16 step. It improved all four non-split 128×64 tiles on both compilers, reducing geometric mean time by 1.99% on 0.4.1 and 2.53% on 0.5.5. Variant 16 uses the same word reads and reverses the eight independent updates within each fragment on the 64×64 tile.

| Projection | N × K | Variant | Time change 0.4.1 | Time change 0.5.5 | Hardware roof after 0.4.1 / 0.5.5 | Fused roof after 0.4.1 / 0.5.5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Llama 3.1 8B QKV | 6144 × 4096 | 4 | -0.83% | -2.21% | 48.6% / 50.0% | 81.3% / 83.8% |
| Gemma 3 12B text QKV | 8192 × 3840 | 4 | -2.53% | -2.92% | 49.7% / 51.4% | 84.0% / 86.8% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 4 | -3.97% | -3.54% | 51.8% / 53.0% | 92.0% / 94.3% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 4 | -0.58% | -1.45% | 52.6% / 53.3% | 99.4% / 100.7% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 16 | -2.25% | -1.95% | 45.7% / 46.3% | 72.6% / 73.5% |

No variant improved all four global split-K projections. None improved even one of those projections on both compilers. At N=2048, K=8192, variant 16 saved 7.77% on 0.4.1 and cost 7.49% on 0.5.5. We left the selector unchanged pending confirmation on both cards and neighboring shapes.

Variant numbers divide into groups of three. Within each group the remainder selects the original scale loads, word reads on demand or preloading. Groups 0 through 5 use the original order, a fence after every second operand read pair, a fence after each read pair except the last, a fence after WMMA, a fence after scaled accumulation or reversed fragment updates. Variant 0 is an additional control. The original selector has index −1 in the archive. We skipped preloads on the single-column-per-lane tile.

All 156 builds on 0.4.1 passed the register checks. On 0.5.5 we excluded 54 of 156 builds for VGPR spills before timing. All 258 timed candidates matched the previous implementation bit for bit. Maximum sampled relative L2 error against FP32 was below 0.00171.

## Reading four K16 scales from LDS

[Final comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/lds-words.md) · [Screening samples and ISA](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-lds-words-search.json.gz)

We revisited the [scale conversion trials](#loading-fp8-group-scales-in-vllm) after the 64-row schedules and instruction ordering changed. Each E4M3 scale belongs to one K16 group. The existing LDS layout keeps a column’s K groups together. That allows aligned word reads and a different source-byte selector on each scalar FP8 conversion. Group scaling stays in FP32.

The three timed sweeps covered 1,004 candidate builds and 1,410 comparisons across FlyDSL 0.4.1 (suffix 41) and 0.5.5 (suffix 13). Each projection ran on one of two R9700s. All timed builds passed the register and scratch checks. Every candidate matched the original output bit for bit. The largest sampled relative L2 error against FP32 was below 0.00178. We alternated two BF16 inputs and rotated at least 128 MiB of weights and scales. Each graph included conversion and projection. After three warmups, each of 13 shuffled rounds used one settling replay followed by three timed replays. In each times array, `i=-1` starts the comparison group. Match candidates to ISA records by `i`.

* **a** compared 17 model projections at M=64. Variants 1 and 2 load four scales on demand. Variants 3 and 4 preload the column before computing. Odd variants use the conversion's byte selector and even variants shift and mask. Variant 5 loads the whole stage inside the loop. Variants 6–11 repeat the original and variants 1–5 with explicit paired LDS stores. Variant 12 repeats the original code. The existing compiler already combined many byte accesses.
* **b** tried a two-result conversion. The assembler rejected `v_cvt_pk_f32_fp8_e32` on gfx1201. This trial has no timings.
* **c** screened variants 1 and 3 by schedule across 161 projections at M=49 and 64. For two-way global split-K, variant 1 improved all 72 comparisons on 0.5.5 and 67 on 0.4.1. Preloading improved all 36 local split-K comparisons on both compilers. At N=13312 and 14336, reading words on demand improved all 20 comparisons on 0.5.5 and slowed all 20 on 0.4.1. For N=5632–12288 with four column waves we also excluded K above 8192 after slowdowns on 0.4.1.
* **d** tried reading words only during the main loop, the drain, the first half or the second half of a stage (32–35), then tried 16-bit reads (36). Variants 38–45 reverse the order of updates within each fragment for variants 1, 3, 32–36 and the original code, respectively. None gave a consistent improvement across compilers on the unrolled N=16384 tile. At N=14336, K=5120, some variations cost over 19% on 0.5.5.

The `initial` section of the search archive contains the first paired test on both GPUs. It covers 200 cases per compiler including 40 unchanged controls, at 128 MiB and 1 GiB. At N=8192, the 12 cases with the [pair scheduling rule](#wmma-instruction-scheduling-in-vllm) all improved. Preloading saved 2.89% and 2.85% on 0.4.1, and 1.34% and 1.54% on 0.5.5, respectively. The four cases at K=8192 or 32768 use the same tile without that scheduling boundary. They averaged 0.92% more time at both rotation sizes on 0.4.1 and 0.07% and 0.17% more on 0.5.5. The final selector keeps the existing reads there.

The first 0.4.1 run with that revision is preserved under `unstable041`. GPU 0's control time at M=64, N=5120, K=14336 ranged from 113 to 182 µs across 13 samples, while GPU 1's ranged from 86 to 89 µs. A separate process also allocated GPU 0 memory during the last part of that run. We could not isolate a single cause for the earlier variation. We discarded the entire run, including its apparent wins, and repeated it on both cards.

During the repeat, GPU 0 was occupied again. We stopped that worker and reran its full set once the card was available, including the 19 separate catalog measurements. GPU 1 completed its repeat independently. The archive includes the interrupted samples under `overlap041` for reference. No timing from that GPU 0 attempt enters the final tables.

## Streaming K16 groups in the dot kernel

[Comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/dot-stream.md) · [Screening times and ISA](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-dot-stream-search.json.gz)

We tested whether two rows could share a weight decode and whether streaming buffer reads would help the existing dot kernel. The search covered 2,606 builds across FlyDSL 0.4.1 and 0.5.5, with zero spills, scratch instructions or private allocations. All 3,518 timed candidates passed the sampled FP32 check with relative L2 below 0.00252. The 3,084 candidates preserving the column count and reduction order also matched the control bit for bit. A four-column alternative at M=2, N=4096, K=6144 changed the rounded output. We kept the original lane mapping and reduction order.

Each group of graph timings starts with the current kernel (`i=-1`). Match the remaining entries to builds by `i`, following `builds_from` for reused builds. Suffixes 41 and 13 denote FlyDSL 0.4.1 and 0.5.5. The two GPUs split the projections. Each graph alternated two BF16 inputs. Rounds shuffled the candidate order and included one settling replay per candidate. Sweeps a, f and i used at least 128 MiB of weights and scales and three warmup rounds. Sweep b used 1 GiB and six warmups. All four recorded 13 rounds of three replays. Sweeps c, d, e and h used 1 GiB and g used 2 GiB. They had three warmup rounds followed by nine recorded rounds of two replays.

* **a and b** tested weight buffer hints 0, 1, 5 and 6 (variants 1–4), the same hint on scales (5–8), vector loads (9), packed maxima and reciprocal changes (10–12), and combined maxima and weight hints (13–15). Variants 20–27 shared the weights between two rows using the control, 1, 2, 3, 5, 6, 9 and 10 respectively. Variant 22 improved six M=2 projections by 9.16% on 0.4.1 and 9.70% on 0.5.5 in a. In b, the gains fell to 0.17% and 0.76%.
* **c** tested four and eight columns on more projections. For N=2048, K=4096, sharing across two rows with eight columns took over 27% longer on both versions. It halves the workgroup count, reducing parallelism on small grids.
* **d** tested separate weight and scale hints (30–33), four lanes within eight columns (34–35), packed maxima and reciprocal changes (36–39). For Llama 3.1 8B QKV at M=2, streaming only the weights and using an ordinary buffer load for the scale byte (31) saved 0.47% and 0.67% respectively. This preserved the existing workgroup count.
* **e and f** compared streaming the weights with a global scale read (2), streaming both reads (6), and streaming the weights with an ordinary buffer scale read (31). The initial policy used the larger rotation and switched from variant 6 to 31 for 24 × 2²⁰ through 35 × 2²⁰ weights. On the 34 cases assigned variant 6, it saved 1.28% and 1.25% in e. On the 31 assigned variant 31, it saved 1.90% and 1.64%. All 65 improved on both versions in e. Variant 31 looked attractive on the first 34 cases at 128 MiB too, saving over 10% in f, but it saved only 0.74% and 0.72% with 1 GiB.

### Testing with more weight buffers

The `initial` record stores the first 120-case paired run. At 128 MiB the 17 model cases improved by 5.39% and 5.38% on 0.4.1 and 0.5.5. At 1 GiB the gains fell to 1.34% and 1.25%. With fresh inputs in `initial-repeat`, the same 17 improved by 1.27% and 1.37% at 1 GiB. At 2 GiB, three M=2 regressions repeated across both compiler versions. Qwen3.8 attention output took 0.69% and 0.28% longer, Llama 3.1 8B QKV took 0.60% and 0.27% longer, and Qwen3 14B QKV took 0.30% and 0.50% longer.

We retested the eight-column reads on eight projections in g. Variant 46 used modifier 6 on packed weights and 5 on scale bytes. It saved 0.63% on each compiler at 2 GiB and improved every projection. Variants 40–45 tested the modifier pairs (1, 5), (1, 6), (5, 0), (6, 0), (0, 0) and (5, 6). Variants 30–33 used (0, 1), (1, 0), (5, 1) and (6, 1).

Sweeps h and i compared six variants on 20 projections at 1 GiB and 128 MiB respectively. Variant 46 also helped N=6128, K=4096, just below the earlier crossover. It regressed at N=2048, K=4096, and gave mixed results on the widest projections. We kept the original column counts, started the middle range at 23 × 2²⁰ weights, and reran the entire grid. The final policy trades some of the benefit on cache-resident scale data for more consistent time with larger rotations.

## Using both half-waves in the eight-row BA kernel

[Results](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/halves.md) · [Screening times and ISA](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-halves-search.json.gz)

The search compiled 936 candidates with zero spills or scratch memory and measured 2,332 paired changes. Each trial used a BF16 layer graph, rotating packed weights and scales, two input buffers and a settling replay followed by three timed replays. We report geometric means of the median paired ratios over 13 shuffled rounds. The maximum sampled relative L2 error against FP32 accumulation was below 0.00207. The 2,136 comparisons with unchanged conversion width also passed a bitwise check. The remaining 196 trials tested a different conversion width or the dot-to-WMMA crossover and used the FP32 check.

In the archive, suffixes 13 and 41 indicate FlyDSL 0.5.5 and 0.4.1. Within each sweep, a row with `i=-1` starts a group with the control. Match the other rows to ISA records by `i`, following `builds_from` when a trial reuses a build. The two R9700s split the projections in a, b and d, split row counts in c and e and both ran every case in f and g. We used a minimum of 128 MiB of weights and scales, increased to 1 GiB in g. The warmup counts were 12 rounds in a and f, six in c and g, and three in b, d and e.

### Which half-wave should own each output?

The eight-row kernel can assign four useful rows to each half-wave. The same idea can assign one or two useful rows to each half-wave for two- and four-row tiles. The additional lane exchanges do not always pay off.

* In a, compact partials with packed maxima reduced BA layer time by 3.28% on 0.5.5 and 4.15% on 0.4.1 for M=11, 16, 24, 32 and 40. On DeepSeek KV-A at M=3–4, every tested alternative lost on both compilers.
* In b, comparing packed BF16 magnitudes alone on the two-row KV-A tile improved all nine widths on both versions, saving 1.93% and 0.86%. The original assignment of K16 groups to lanes stayed intact. For BA, increasing the width above 64 values per lane failed to beat the best 64-value variants.
* In d, the compact partials of variant 2 improved all eight K=3072 comparisons on 0.5.5 by 1.4% on average. On 0.4.1 even the best variant in that group cost time. At K=6144 with 128 values per lane, variant 2 improved all ten measurements on 0.5.5 but just one on 0.4.1. The wider projections retain their original mapping.

### BA cache policy and crossover

In e, variant 33 retained the FP32 maximum within a wave, stored the maxima as BF16 in LDS, used ordinary vector reads for BF16 inputs and changed only the packed weight hint to 1. Over M=11, 16, 32 and 40, it saved 9.15% and 9.54%. Variant 25 reduced the local maximum in packed BF16 as well. It saved 9.49% on 0.5.5 and 7.02% on 0.4.1.

The original trial c suggested a 15–17% gain at M=8 on one card. Sweep f revisited the boundary using both GPUs. For variant 33 at M=8, GPU 0 lost 6.0% and 4.2%, while GPU 1 saved 17.9% and 19.0%. The cards also differed at M=6–7. In g, both cards favored dot for M=8–10. At M=12 and 32, both favored variant 33 over the previous WMMA kernel, with mean savings of 6.05% and 5.73%. The first WMMA size stays at M=11.

### Variant numbers

* Variants 1–8 distribute output rows across half-waves. The low three bits of `v-1` select dense LDS storage for partials, toggle the packed local maximum and toggle the split reciprocal, in that order. Variants 9–11 retain the previous output layout and toggle the packed maximum, both maximum and reciprocal, or just the reciprocal.
* Variants 12–16 start with variant 4 and use BF16 maxima in LDS. Variants 13 and 16 restore the previous local maximum calculation. Variants 14–16 switch between ordinary and buffer reads of BF16 input. Variant 15 also uses buffer reads with hint 1 for weights and scales. Variants 17 and 18 use this hint with variants 4 and 2, respectively.
* Variants 20–35 distribute eight rows across both half-waves and use compact partials and BF16 maxima in LDS. For `v-20`, the low two bits select hint 1 for weights and scales, hint 1 for weights only, hint 5 for both or hint 0 for both. Bit 2 selects ordinary vector input loads and bit 3 selects FP32 local maxima.

## Scale reads and WMMA register order

[Paired graph measurements](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/fragment-scale.md) · [Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-fragment-scale-search.json.gz)

The screens below tested 1,392 builds and rejected 47 with register spills or scratch usage. They contain 2,585 timed comparisons with the previous selector. Each run splits the projections between two R9700s. The suffixes 13 and 41 indicate FlyDSL 0.5.5 and 0.4.1, respectively. Each HIP graph includes BF16 conversion, alternates two inputs and rotates at least 128 MiB of weights and scales, or 1 GiB for sweep e. After three warmup rounds (six for e), each of 13 shuffled rounds includes one settling replay and three timed replays per candidate. Times use geometric means of median paired ratios. Each candidate had to match the final output bit for bit and stay below 0.005 sampled relative L2 error against FP32 accumulation.

### How far ahead to read

The original staging loop prefetches one stage while computing the current stage. Sweep a13 tried holding one extra set of packed operands in registers at M=64. Of 128 builds, 22 used scratch or spilled registers. None of the remaining 106 timings improved. Reading scales two stages ahead cost 8.55% on average. Holding a second full set of operands cost 15.09%. The new selector keeps the original pipeline.

### Scheduling independent updates

Each WMMA produces eight FP32 results per lane. Scaling these results in a different order can change how the compiler assigns registers and issues pairs of instructions. The K accumulation for every result stays in its original order.

* In b13, fine-grained scheduling barriers made it possible to pair all the scale updates on some tiles. They also accounted for all 25 rejected builds in this sweep. Even with perfect pairing, nine to ten percent slowdowns occurred at N=8192 and K=3840.
* In c13 and c41, reversing the eight updates within each fragment on K64 tiles won 32/36 and 29/36 comparisons, saving 0.67% and 0.58%. These tests covered M=49 and 64, three widths from 14848 to 16896 and six K depths from 3072 through 8192. On wider projections with K128 stages the same change won just 9/36 and 14/36, costing 0.25% and 0.13%. Reversing the entire register array on those wider projections saved time on 0.5.5 but lost time on 0.4.1.

### Scale reads in register tiles

At K=2048, the packed layout supplies a column's four K16 scales in one contiguous word. The register path can fetch them in a single instruction.

* In d13 and d41, changing the scale hint to 6 while widening the read looked promising. At M=17 and 32 with N=4608, 5120 or 6144, it saved 8.28% and 8.51%. On DeepSeek KV-A at M=64, N=576 and K=7168 this combination instead cost 5.03% and 1.05%.
* In f13 at K=2048 and N=4608–12288, changing the hint to 6 on individual bytes saved 7.05% across 14 cases. Changing the hint and reading four bytes together saved 9.56%. This suggested we should test whether reuse in a small rotation accounted for most of the gain.
* In e13 and e41, the larger rotation changed the outcome. At the same 14 sizes, keeping hint 1 while widening the reads won all 14 on each compiler, saving 2.18% and 2.57%. Hint 6 on packed reads saved 1.12% and 1.51%, with losses up to 1.27% and 1.15%. At M=17, N=4096, the packed reads with hint 1 cost 0.61% and 0.37%. At N=14336 the 0.5.5 loss reached 8.62%. We left those widths unchanged.

### Reading the archive

The control uses `i=-1`. Each other trial uses the build with matching `i`. The variant is stored in `v`.

* Variants 1–4 prefetch packed weights, scales, both, or both plus activations two stages ahead. Variants 5–8 move that extra fetch to just after publishing the intervening stage.
* Variants 101–104 XOR the register index with 1, 2, 4 or 7. Variant 105 alternates between the two halves. Variants 106–109 rotate by 1, 2, 4 or 8. Variant 110 reverses all slots. Variant 111 exchanges the two product operands. Variant 112 adds a scheduling barrier after each eight updates to 111. Variants 113–115 use the original operand order and barriers every 4, 8 or 16 updates. Variant 116 uses the eight-update interval with mask 4.
* Variants 201–208 load a scale word for every four K16 groups. Each pair uses the original hint, 1, 6 or 0 in that order. Odd variants load the scales first and even ones load the first weight word first. Variants 301–304 retain byte reads with scale hints 0, 5, 6 and 1.

## Weight reads in fused short WMMA

[Paired benchmark](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/short-reads.md) · [Screening samples and compiler metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-short-reads-search.json.gz)

The fused WMMA kernel consumes 32-bit weight words. Each FP8 scale byte covers 16 K values, so the scale panels occupy one eighth as many bytes as the weights. We tried reading ahead, widening the weight loads and choosing cache hints independently for these two buffers. We tested 984 builds across FlyDSL 0.5.5 and 0.4.1. Every build passed the register spill and scratch checks. The archive uses 406 of those compiler records again for a second rotation size and contains 2,662 paired layer timings. Each candidate had to match the control’s final output bit for bit and stay below 0.005 in sampled relative L2 against FP32 accumulation.

### Separating cache effects

Each sweep splits projections between the two R9700s. Graphs alternate two BF16 inputs. We used 12 warmup rounds for 128 MiB and six for 1 GiB. Each of the 13 measured rounds visits the candidates in shuffled order. Before timing three graph replays we replay the same candidate once to settle the cache. Percentages use geometric means of the per-shape median paired time ratios. The suffixes 13 and 41 identify FlyDSL 0.5.5 and 0.4.1, respectively.

| Sweeps | Minimum weight and scale rotation | Results for 12–18 MiB of packed weights |
| --- | --- | --- |
| a13, a41 | 128 MiB | Applying cache hint 1 to weights alone saved 6.37% and 6.40%, winning all 21 cases per version. Using 128-bit buffer loads with half-wave exchange won only 12/21 per version. |
| c13, c41 | 1 GiB | The same weight hint won 12/12 cases per compiler with mean savings of 0.63% and 0.79%. Hint 5 won 3/12 and 2/12. |
| b13, b41 | 128 MiB | Hint 1 on weights won 24/24 per version, saving 6.29% and 6.52%. Applying it to scales too saved only 0.24% and 0.39%. Reading eight groups ahead with hint 1 slowed some cases by up to 19.62%. |
| d13, d41 | 1 GiB | Weight hint 1 won all 12 cases per compiler, saving 0.89% and 0.86%. On larger matrices the same policy won only 1/9 and 2/9. The eight-group prefetch lost up to 24.17%. |

At N=2048, K=8192 on the eight-row SmolLM2 tile, weight hint 1 alone cost 9.99% in d13. We also saw mixed results with wider reads. Variant 17 saved 7.37% and 7.41% inside the 12–18 MiB window in sweep b, but in d13 it slowed down Llama QKV by 1.32% at M=16. The read hints in the final comparison preserve the existing load widths and WMMA lane layout.

### Variant key

The control has `i=-1`. For variants 1–6, read the first 1, 2, 4, 8, 12 or 16 K16 groups before the token reduction. Variants 7 and 8 use 64- or 128-bit global reads. Variants 9 and 10 use the corresponding buffer loads. Each half-wave reads a contiguous part of a K panel, then exchanges the words needed by its partner. Variants 11–14 apply cache hints 0, 1, 5 or 6 to scalar weight reads only.

Variants 15–24 use hint 1 for odd indices and hint 5 for even indices. In 15 and 16 we also prefetch eight groups. In 17 and 18 we use the 128-bit buffer load with lane exchange. Variants 19 and 20 apply the same hint to scales, 21 and 22 use scale hint 0, and 23 and 24 use scale hint 3.

### Verifying the boundaries

The [wider grid and both rotations](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-short-reads-boundaries.json.gz) cover 224 candidate cases and 100 controls per compiler. Both cards ran every case. With a 128 MiB minimum rotation, the weight-only change won all 224 cases on both compiler versions. With 1 GiB it won 152 on 0.4.1 and 138 on 0.5.5. At exactly 18 MiB of packed weights, it won only 1/12 and 0/12. K=3072 also gave mixed results, with 24/46 and 16/46 wins.

We retained the aligned widths divisible by 1024 for K=3840–6144 and excluded the 18 MiB endpoint. Of the 68 cases in that subset, 68 and 66 improved at 1 GiB, saving 0.84% and 0.95% on average. The largest loss was 0.09%. At 128 MiB all 68 improved by a geometric mean of 5.96% and 6.11%. The final test in the paired benchmark repeats the measurements and fills in every M from 3 to 16.

## BF16 maxima in LDS for fused WMMA

[Paired layer comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/peaks.md) · [Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-peaks-search.json.gz)

The fused kernel needs the largest activation magnitude in each row. A wave finds its local maximum and shares it with the other waves using LDS. Since those magnitudes come directly from BF16 values, each wave can publish a 16-bit result. The next step can read two waves at once and compare the two halves as unsigned integers. The division by 448 still takes place in FP32.

The search compiled 1,662 candidates and discarded 16 for spills or scratch use. There were 4,220 timed comparisons. Each group in the archive contains compiler metadata and per-round graph measurements. The suffixes 13 and 41 denote FlyDSL 0.5.5 and 0.4.1, respectively. The two R9700s split the projections in each screening run. We alternated two BF16 inputs, rotated at least 128 MiB of weights and scales, checked the last output for bitwise agreement with the control and required sampled relative L2 below 0.005. After three warmup rounds each candidate had one settling replay and three timed replays per round in 13 randomized rounds. Percentages use geometric means of median paired time ratios.

| Sweep | Coverage | Observation |
| --- | --- | --- |
| a13, a41 | Try four LDS layouts and two reduction methods on seven projections at M=9, 12, 13 and 16. | The two-wave layout with packed comparisons saved 2.10% overall on DeepSeek KV-A, with little gain for SmolLM2 down. |
| b13, b41 | Test neighboring widths and shorter batches. | At K=7168 and M=9–16 the two-wave layout improved all 32 comparisons per compiler, saving 1.09% and 2.32%. Expanding all the BF16 peaks back to FP32 for the reduction lost every comparison in that group. |
| c13, c41 | Also vary BF16 input reads, local maxima, reciprocal calculation and when to read the tensor scale. | The best combination at M=5 and 8 on KV-A saved 2.22% across both compilers. The variants that used scratch came from this sweep. |
| d13, d41 | Compare one peak per wave with direct writes from both half-waves. | The contiguous one-peak layout won all 20 trials per compiler. Direct half-wave writes with variant 66 lost up to 3.60%. |
| e13, e41 | Repeat the strongest candidates with fresh inputs at 18 widths and depths. | On the narrow eight-row tile at N=544–640, pairing adjacent waves saved 1.19% and 1.26%. On the 16-row tile at N=384–1024, the same choice won all 24 comparisons per compiler. Early tensor-scale loads led to losses on some wider grids. |

### Reading the variants

A trial with `i=-1` is the current selector. For variants 1–4, group two, four, eight or all waves contiguously for a row. Fall back to pairs if the group size does not divide the wave count. Variants 5–8 use these layouts with scalar FP32 reduction. In c, divide `v-10` by 16. The quotient selects the original, two-wave or four-wave layout. Bits 0–3 of the remainder request buffer reads for the BF16 input, toggle the packed maximum within each wave, toggle the split reciprocal or load the multiplier early.

Variants 60 and 61 use a single contiguous row or pairs of adjacent waves. Variants 62–65 publish both half-wave results with one, two, four or 28 waves per group. Variants 66 and 67 use the one-wave and 28-wave versions without masking the sign of the positive peaks. Variant 68 adds early multiplier loading to 60 and 69 also toggles the local maximum reduction. The final implementation uses variant 60. Each row has one contiguous array of BF16 maxima.

## Fused WMMA scheduling at M=9–16

[Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-fence-short.json.gz)

We also tried limiting instruction reordering in the fused BF16 conversion and WMMA kernel. Sweeps h13 and h41 tested seven projections at M=9, 12, 13 and 16. All 238 builds were spill-free and every sampled output matched the unfenced kernel bit for bit. Only 42/476 comparisons on FlyDSL 0.5.5 and 36/476 on 0.4.1 were faster.

Variant 300 fences after packing the input. Variants 304–307 fence after loading the activation fragment, 308–311 after decoding weights, 312–315 after WMMA and 316–319 after the per-group scaled sums. Within each set the interval is one, two, four or eight iterations of the K loop. Variant 318 improved all 24 comparisons across both compilers at N × K of 5120 × 2048, 5120 × 6144 and 6144 × 4096. Mean savings were 0.51%, 0.75% and 0.97% respectively.

Sweeps i13 and i41 retested variant 318 over 59 widths and depths, with new seeds. All 118 builds passed the spill checks. At K=2048 the change saved 1.03% on 0.5.5 and 0.70% on 0.4.1, winning all 52 comparisons per version. At K=4096 the range N=3840–8192 won all 68 comparisons per version, saving 1.95% and 1.65%. At N=2560 the change added up to 3.05%. At K=6144 the two widths 4096 and 5120 were faster in all eight comparisons on each compiler, but at 8192 both compilers lost time. The [paired layer comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/fused-fence.md) checks intermediate widths and additional row counts.

## WMMA instruction scheduling in vLLM

[Layer comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/fence.md) · [Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-fence-search.json.gz)

Each K16 group requires a lookup, an FP8 WMMA and a scaled FP32 accumulation. Moving instructions across groups can hide latency or keep too many values live at once. We tested where to limit the compiler's reordering with `fx.rocdl.sched_barrier`. The instruction itself does not synchronize waves.

The search compiled 1,957 candidates and rejected 184 for spills or scratch use before timing. For the remaining builds we recorded 2,516 comparisons. Suffixes 13 and 41 identify FlyDSL 0.5.5 and 0.4.1 respectively. Each screen divided the projections between the two R9700s. Each graph alternated two BF16 inputs and cycled through at least 128 MiB of packed weights and scales. We checked the final output against the control bit for bit and required sampled relative L2 below 0.005. After three warmup rounds we randomized the order in 13 measured rounds. Each included a settling replay and then three timed replays through M=128 or one above it. Percentages use the geometric mean of median paired time ratios.

| Sweep | Coverage | Observation |
| --- | --- | --- |
| a13 | 24 combinations of fence position and instruction mask at M=64. | Variant 12 improved all nine spill-free builds by 2.69% overall. Five more used scratch. |
| b13, b41 | 24 ways to select which K16 steps to fence. | Variant 38 saved 2.72% over ten eligible cases on 0.5.5. It added 2.36% over twelve on 0.4.1. Global split-K keeps its previous schedule. |
| c13 | Apply variants 30, 38 and 46 to other row counts. | 102 of 318 builds used scratch. Variant 38 was slower in every comparison at M=256 and 1024, adding 3.44% and 3.66% respectively. |
| d13 | Also change the last LDS barrier. | 42 of 117 builds used scratch. Variant 139 lost 9.44% at N=14336, K=5120 in one trial. |
| e13, e41 | Test local split-K, four column waves and a 2 × 2 grid across 54 projections. | Variant 46 won all 48 local split-K comparisons on each compiler, saving 3.21% and 4.96%. Variant 37 lost up to 18.84% on wider grids. |
| f13, f41 | Test variants 30 and 38 at M=32 and 48. | Variant 38 won 28/29 at M=32 and 18/18 at M=48 on each compiler. |
| g13, g41 | Test variants 31, 37 and 139 at M=33, 49 and 64 across 24 projections with N=24576–51200. | Variant 139 saved 0.58–0.95% across row counts on 0.5.5, with individual losses up to 2.49%. We left this region unchanged. |

The archive stores the variant in `v`. Trial index `i=-1` identifies the control. For variants 1–24, divide `v-1` by four. The quotient selects a point after the global prefetch, after operand reads, after WMMA, after computing the stage, after publishing the weight tile or just before publishing the next stage. The remainder selects mask 0x94, 0x85, 0x15 or zero in that order.

Variants 30–37 fence after reading the operands, 38–45 after WMMA and 46–53 after scaled accumulation. In each family the eight choices cover every step, even indices, odd indices, the first step, the last step, the middle step, indices 3 and 7, or every step except the last. Indices start at zero within each K stage. Adding 100 keeps the last LDS barrier and adding 200 replaces it with a compiler fence. Variant 0 repeats the current implementation.

## Five WMMA row fragments in vLLM

[Paired comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/panel.md) · [Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-panel-search.json.gz)

The 96-row WMMA tile does six fragments of work for batches that fit in five. The search also revisits the M=64 gap with different scale layouts, tile widths and register budgets. Each screen distributes projections across two R9700s. Suffixes 13 and 41 identify FlyDSL 0.5.5 and 0.4.1 respectively. All changes in this table refer to complete BF16 layer time.

| Sweep | Change | Decision |
| --- | --- | --- |
| b13 | Scale bytes in LDS at M=64. Compare the current layout, a transpose, four slots of padding, five striped layouts and two interleaved layouts. | 27/170 wins. Mean time rose 3.00%. |
| c13 | Change cache hints on the FP32 stores and reads for global split-K at M=56 and 64. | 86/336 wins. Mean time rose 1.08%. |
| e13 | Store converted FP8 values with buffer hints 0, 1, 2, 4, 5 or 6. | 277/558 wins. Mean time rose 0.04%. |
| f13 | Use 128 columns, five wave grids and four combinations of K depth, unrolling and LDS buffering. | Only 2/180 wins. Mean time rose 18.46%. |
| g13 | Request 6, 7, 8, 9, 10 or 12 waves per execution unit for M=64, 128, 512 and 2048. Some requests exceeded what the compiler could schedule. | Eight builds used scratch. Time fell 0.02% across 412 comparisons. |
| h13, h41 | Use four column waves for 128 columns and vary activation load width, final barrier and weight hint. | 44/192 and 12/192 wins. |
| i13, i41 | Cover exactly 80 or 112 rows with four column waves. Try K64 and K128, two weight widths, unrolling and cache hints. | The paired K128 tile with hint 1 at M=80 saved 12.61% on 12 eligible projections and 13.44% on all 17 respectively. Five builds of that variant spilled on 0.5.5. |
| j13, l41 | Vary activation width and the final barrier. Repeat the best 80-row candidates at M=65 and M=80 on 0.4.1. | Pairing weights and skipping the last barrier won all 17 comparisons per compiler at M=80 with hint 1, without spills. Mixed temporal and non-temporal reads helped on wider or deeper projections. The 112-row tile did not justify another path. |
| k13, k41 | At M=49 and 64, try four column waves with K128 across 64 columns. | Removing the final barrier saved 1.35–4.07% at N=14336, K=5120. N=16384 lost up to 16.95% with the same approach. |
| m13, m41 | [Sweep six widths and seven K depths](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/band.md) near N=14336 at M=49, 56 and 64. | With the final barrier removed, all 75 comparisons per compiler in the selected region improved. Mean time fell 3.16% and 4.14%. Keeping it raised time 5.84% on 0.5.5. At N=14336, K=14336, skipping it cost 9.6% on that version. |
| n13, n41 | Group split-K partials at M=65 and 80 by wave or pair of waves. | Grouping by wave saved 0.37% on 0.4.1 but lost all 32 comparisons on 0.5.5 and cost 4.47%. Grouping by pair changed mean time by less than 0.1% with the original partition order. Keep workgroup-wide stripes. |

The search archive keeps 2,579 builds and 3,808 timed comparisons, including losing variants. We excluded 147 builds that used scratch or spilled registers. Each candidate had to pass the spill and scratch checks before timing. Each graph rotated at least 128 MiB of weights and scales with two alternating inputs. After three warmups, the screens used 13 randomized rounds of three measured replays through M=128 or one above it, with a settling replay per variant. Sweep e used nine rounds with two measured replays through M=128 and one above it. The comparison checks the final output for equality and samples FP32 projection error.

In b, variants 0–2 select the original, transposed and padded layouts. Variants 3–7 use width and stride pairs (2,2), (4,4), (2,4), (4,8) and (2,8). Variants 8 and 9 interleave K pairs and quads. In c, subtract 10 from the variant to index the following ordered list of store and read hints. Start with the original pair (−1,−1), then iterate store hints −1, 0, 1, 2, 4, 5, 6 and read hints −1 through 6. Keep pairs with just one −1, matching nonnegative hints, or read hint 3 with store hint 0, 2, 4 or 6. In f, the archived config specifies the grid, depth, unrolling and buffering. In g, subtract 40 to obtain the requested wave count.

In h, k and m, 60 keeps the barrier and automatic activation width, 61 widens the activation load, 62 skips the barrier and 63 does both. In i, j and l, 0 uses automatic weight width, 64 forces a pair, 65 also widens activation loads, 66 pairs weights and skips the final barrier, 67 combines all three changes and 68 widens only activations. In n, variants 70 and 71 group partials in 32- or 64-lane sets within each K partition. Variants 72 and 73 place the partition axis inside those sets. The n control uses the new five-fragment schedule.

## BF16 reads and KV-A prefill in vLLM

[Paired comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/pipeline.md) · [Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-pipeline-search.json.gz)

We tested whether streaming input rows helps the WMMA kernel reuse converted FP8 rows. Reusing two input buffers can hide a loss or a gain, so the final comparison runs both patterns on both GPUs. These are layer timings. We did not measure cache hit rates.

| Sweep | What changed | Result |
| --- | --- | --- |
| a13, c13, c41 | BF16, FP8 or packed reads in the mixed KV-A kernel | Last-use BF16 loads saved 5.05% across all 12 sizes with two inputs. With 14 different inputs they saved 0.24% and 0.14% overall. |
| b13, b41, f13, f41 | One or both operands of separate WMMA for narrow projections | On KV-A through M=47, using hint 5 on both operands won 26/26 comparisons per compiler. At M=48–64, hint 5 on just the left operand lost 14/14 per compiler. Keep the weight hint through M=128. |
| d13, i13, i41 | BF16 loads in the standalone converter | For BA at M=513–1024, hint 3 helped with rotating inputs but cost over 36% with two inputs. Hint 6 saved 9.79–10.32% with two and 10.97–11.74% with rotating inputs. |
| j13, j41 | Apply the same hint 6 to other projections | At M=512–2048 with both N and K at most 8192, hint 6 won 46/48 and 40/48 with two inputs, 42/48 and 43/48 with rotating inputs. At N above 8192, the overall gain was at most 0.13%. |
| e13, h13 | First conversion, final WMMA and chunk partitions | Changing the first conversion largely erased the benefit. Some new partitions won at M=2816 and 3840, but the best partition varied with M and input reuse. Retain the existing partition rule. At M=1536 a 512 + 1024 split changed the reduction order and some BF16 values on both cards. We rejected it before timing. |
| g13, k13, k41 | Fused BA conversion and projection | Increasing the weight rotation from 28 to 64 layers failed to confirm a consistent gain. At M≥2688 the best candidate in the repeat, BF16 hint 4, lost all nine sizes on both cards with 0.4.1. Keep the existing fused loads. |

The archive holds 6,908 candidate comparisons and 643 compiler records, including repeated builds. All recorded binaries had zero scratch operations, private bytes and register spills. Every timed candidate matched its control's last output bit for bit. Short rotations made screening tractable. Use the full rotations in the paired comparison for the performance claim.

### Reading the search archive

The suffixes 13 and 41 identify FlyDSL 0.5.5 and 0.4.1, respectively. Both used Python 3.13. The control immediately precedes each set of candidates and has `i` or `opt` equal to −1. Each `times` array contains per-layer microseconds after warmup. Compare corresponding rounds before taking the median ratio. Most sweeps use nine rounds, f uses 13, g and k use 11, and h uses seven.

- In a and c, `opt` 1–6 selects BF16 hint 0–5, 7–12 selects weight hint 0–5 and 13–18 selects FP8 hint 1–6. The ISA rows use representative M=2048, 2176 and 4096 for the three mixed grids.
- In b and f, `config` gives the complete WMMA schedule. In d, i and j, `v` gives the conversion hint.
- In e and h, `opt` starts with the mixed variant, first conversion hint, grid and final WMMA overrides. A zero first hint keeps the control. The final override uses bit 0 for FP8 and bit 1 for weights, setting the chosen hints to 5. In h the last entry lists the row counts. Grids 0, 1 and 2 select four waves, eight waves with grouped traversal and eight waves with default traversal. These runs reused the mixed kernels from a.
- In g and k, the last `config` value selects the fused variant. Values 0–5 use BF16 hints 1, 3, 5, 0, 2 and 4. Values 6–8 use weight hints 1, 3 and 5. Values 9–11 apply 1, 3 and 5 to both inputs.

## Weight cache hints in vLLM

[Paired measurements](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/cache.md) · [Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-cache-search.json.gz)

The [previous selector](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/arrivals.md) supplied the controls. The archive contains 4,743 comparisons and 2,667 ISA records, including 12 reused records. The two R9700s split the projections during the search. Each sweep joins `isa` to `trials` by `i`. A control at index −1 starts each group. Suffix 13 indicates FlyDSL 0.5.5 and 41 indicates 0.4.1. Percentages below are geometric means of paired median latency changes. Negative values mean less time. The graph tests include conversion, three warmups and 9–13 randomized rounds. Each rotation reads at least 128 MiB of weights and scales.

| Sweep | Hypothesis | Result |
| --- | --- | --- |
| a13, c13, c41 | Weights and scales might benefit from independent hints. | At M=64, just 57/255 combinations won and latency grew 3.23% overall. A narrower repeat cost 0.19% on both versions. Keep one hint for both. |
| d13 | More global split-K partitions could improve the small grids at M=64. | All 228 alternatives lost, averaging +16.43%. The search covered 2–8 splits, K128 or two unrolled K64 steps, and four layouts of partial results. |
| e13, h13, h41 | Staging the BF16 output through the activation LDS could enable wider stores. | Just 20/84 won on the first pass. On 12 wider grids at M=49 and 64, retesting the promising variants alongside direct stores cost 0.97% and 0.89% overall. Keep the direct epilogue. |
| f13, f41 | Store hints or changes in row traversal could help the direct epilogue. | The two sweeps cost 0.68% and 1.10%. |
| g13 | Does the choice of operand matter for non-temporal loads? | Changing only weight and scale reads to hint 1 won 14/14 for N < 24576 at M=64. Hint 5 won 3/3 on wider projections. |
| i13, i41, m13, m41 | Do these hints apply to more row counts and intermediate output widths? | At M=17–64 the selected hints won 117/117 on each compiler in i (−2.87% and −2.94%). In the 70-projection crossover sweep m the selected policy won 198/198 on both versions (−3.23% and −3.26%). These in-sample results guided the cutoffs. The final paired run uses fresh inputs. |
| k13, k41 | Can register tiles use the same hints? | At M≤16, hint 5 won 39/39 on both compilers, saving 1.06% and 0.92%. At M=17 and 32, hint 1 saved 3.00% and 3.36% on the Qwen3 30B-A3B QKV projection. |
| j13, j41, n13, n41 | Can fused activation and WMMA use buffer reads? | Only some tiles benefit. At K=7168, 32-column tiles with hint 5 won 50/50 on both compilers in n. At N=2048, K=8192, switching the eight-row tile to buffer loads with hint 1 cost 6.9–7.7% in j13. Keep that tile unchanged. |
| l13, l41 | Should the same policy extend to prefill? | At M=4096 and 8192 hint 1 lost every case on both compilers. Hint 5 also slowed most cases. Keep the existing large-M policy. |
| o13, o41 | Where does the prefill gain stop? | Retesting six projections with N and K up to 8192 and an untimed replay before each timing won all 24 trials per compiler through M=1280. At M=1408 just 3/6 and 5/6 won. This sweep reuses 12 ISA records from l. |

Graph order matters for short kernels. For example, in n13 on N=2048, K=8192 the median time for the four-row tile with hint 3 was 16.32 µs immediately after the control and 17.98 µs after a candidate. Hint 1 gave 16.32 and 17.98 µs in the same groups. Its apparent disadvantage came from how often the control preceded each candidate. The final comparison runs the same variant once before each measurement.

For a and c, `v` is the scale hint and `right_cache_modifier` is the weight hint. For d, variants 10–13 select the current layout, striped partitions, wave grouping, or both. For e and h, variants 20–27 store 128 bits, 28–31 store 64 bits, and 24–27 use modifier 6. The remainder modulo four selects the LDS column transform, in order, identity or XOR by `(row % 4) * 16`, `(row % 8) * 8` or `((row // 8) % 4) * 16`. Values 40–46 indicate direct stores with modifier `v − 40`. For j and n, `v` is the fused load modifier. Search timings require sampled relative L2 error below 0.005 against the independent FP32 projection. The split count in d changes summation order. Other sweeps also require matching the previous BF16 output exactly.

## Narrow dot reads and split-K partials in vLLM

[Paired measurements](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/arrivals.md) · [Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-arrivals-search.json.gz)

The [eight-row selector](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/waves.md) was the control. Of 2,502 candidate builds, 20 spilled and were excluded before timing. The remaining builds supplied 3,772 paired comparisons. Suffix 13 indicates FlyDSL 0.5.5 and 41 indicates 0.4.1. In each sweep, join the timing and ISA records on `i`. An index of −1 starts a new group with the control. Each percentage is a geometric mean of per-comparison median time ratios or a single median ratio. Negative values mean less time.

| Sweep | Question | Finding |
| --- | --- | --- |
| a13, a41 | Can one lane per wave publish all arrivals? | Four adjacent counters per workgroup won 17/20 on 0.5.5 and 1/20 on 0.4.1. Keep per-thread acquire/release atomics. |
| b13, d41 | Should the workspace interleave K partitions? | Grouping by wave before partition saved 0.97% at M=48 on 0.5.5 but cost 1.30% at M=64. Counter padding gave no portable reason to change the synchronization. |
| f13, f41 | Can we restrict the layout change to 48-row tiles? | Keeping each partition intact and grouping partials by wave within it won 141/144 on 0.5.5 (−1.76%) and 109/144 on 0.4.1 (−0.16%). Putting the wave first gave −1.74% and −0.16%. The same within-partition change lost all seven M=64 shapes on each compiler in sweep a (+1.50% and +5.82%). |
| c13, e13, e41 | Does reading the weights before reducing the BF16 maximum help? | Only 40/176 early reads won in c13. The one-column dot tile benefited from reading a pair of words per lane. Other widths increased live register use. |
| g13, g41 | Which reads can use the existing K order? | One-column tiles through K=12288 won 40/40 and 39/40. Loading all four assigned columns of a 16-column tile before the dot products won 42/42 on both compilers for N ≤ 160 and K ≤ 6144. At N=192, K=6144 the same change cost 7.6% and 7.7%. All three one-column cases at K=14336 lost on 0.4.1. |
| h13, h41, i13, i41 | Should four- and eight-column tiles also use four consecutive groups? | On the Qwen BA projection, restoring 486 weight copies erased early wins at M=2–5. M=6–8 depended on the variant and GPU, with an unusually slow control on one card at M=8. WMMA beat every tested dot tile at M=11–13. Keep the original dot reduction order and WMMA crossover. |

### How to read the variants

* In a, variants 1–3 use subgroup barriers, a leader atomic and a broadcast. The counters are contiguous, 32 apart, or grouped by workgroup. Variant 4 groups tiles by K partition, 5 interleaves partitions per four-float stripe and 6 groups each wave's vectors inside a partition.
* In b and d, variants 10–13 use workgroup counter strides of 4, 16, 32 and 64. Variants 14–19 put the partition inside groups of 32, 64, 64, 32, 128 and 128 lanes respectively. Variants 16–18 interleave partitions at every stripe. Variants 20–23 repeat 14–17 with per-thread atomics. Sweep f compares 6 and 20.
* In c, variants 1–4 vary the maximum reduction and reciprocal. Variants 5–8 move scalar reads ahead of the reduction and 9–12 load pairs of words. In e the four bits select reads after the reduction, a packed maximum with split reciprocal, early tensor multiplier and explicit vector copy.
* In g, 0 uses a packed maximum and split reciprocal, 1 the original reciprocal, 2 an early tensor multiplier and 3 the original maximum and reciprocal. For 16 columns, adding four to the variant number reads all assigned columns together. Sweeps h and i extend this layout to four lanes and consecutive groups even when that changes the FP32 addition order. Both required relative L2 error below 0.005 against the sampled reference and the full control output. The selected changes preserved bitwise equality.
* All runs used three warmups. Sweeps a and f measured 13 rounds of three graph replays, b and d measured nine rounds of three, and the dot sweeps measured 11 rounds of two. Sweeps e, g and h capped rotations at 80, 64 and 100 copies respectively. The final comparisons use the full rotation.

### Full rotations and grid limits

The [boundary archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-arrivals-boundaries.json.gz) contains 1,060 paired trials from both R9700s. Sweep j used a full rotation with the wider limits from g. Sweep k used different seeds, included more K values and tested the first row count outside the candidate grid limit. Each trial used 13 randomized pairs of three graph replays.

* On FlyDSL 0.4.1 the one-column path lost 23/30 cases outside the final rule in j and 49/54 in k. At K=8192 with M × N = 96 and M=3 or 6 the slowdown repeated on both compilers. We kept K≤6144 for M≤2 and K≤4096 for M>2. Sweep k gave 23/23 wins on 0.5.5 (−4.69%) and 22/23 on 0.4.1 (−2.39%) within those limits.
* At M=16, N=112, K=4096, loading all four columns before the dot loop was 12.9% and 12.8% slower in j, with much of that cost on GPU 1. In k the same case lost 2.3% and 1.9%. At M=16, N=128, K=4096 the slowdown repeated on both compilers. Restricting 16-column reads to 20,480 threads kept all 20 wins in k on both compilers (−2.75% and −2.82%). This conservative limit also skips some faster grids. Beyond the limit the sign varied across cards and compilers.

## WMMA barrier placement and eight-row projections in vLLM

[Paired measurements](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/waves.md) · [Screening samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-waves-search.json.gz)

The control is the [QKV selector](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/qkv-pairs.md). The archive groups graph timings by sweep. Suffix 13 indicates FlyDSL 0.5.5 and 41 indicates 0.4.1. An index of −1 starts each comparison group with the current selector. We excluded builds with register spills, private bytes or scratch instructions before timing. Changes use the geometric mean of median paired graph latency ratios. A positive change means a slowdown.

| Sweep | Question | Result |
| --- | --- | --- |
| a13 | Can the final barrier or token-scale fetches be simplified? | 21/78 wins at M=64. Removing the barrier alone improved 9/18 projections, but the geometric mean rose 0.62%. |
| b13 | Do four-byte global scale reads help on a 64 × 128 weight stage? | 26/112 wins. They helped Llama QKV and cost 1.18% overall. |
| c13, c41 | Does the last barrier help other tile sizes? | Removing it cost 0.83% on 0.5.5 and saved 0.52% on 0.4.1 across 228 comparisons per compiler. Four-byte scale reads lost all six Llama QKV repeats on 0.4.1. |
| d13, d41 | Should the lane exchange come after the LDS maximum? | The late exchange generally lost. Across all seven alternatives, latency rose 0.27% and 0.18% over 175 comparisons per compiler. |
| f13, f41 | Where can four column waves skip the barrier? | Among 154 comparisons per compiler, all 55 in the initial width and depth range improved on each. Some wider grids lost up to 4.76%. |
| h13, h41 | Can each half-wave update half of the short batch? | For eight rows and 32 columns, keeping the LDS stride at 16 rows helped all three projections on average. Compact interleaved rows improved SmolLM2 down 1.77% on 0.5.5 but cost 3.12% on 0.4.1. |
| g13 | Does retuning width improve that mapping? | Of 242 builds, 17 spilled or used scratch. Just 48 of 444 comparisons improved. Latency rose 10.71% overall. |

**WMMA variants.** In a, 1 removes the final barrier. Variants 2 and 4 prefetch two or four FP32 scales per load and 3 and 5 also remove the barrier. In b, variants 10–17 replace two paired FP8 scale loads with one four-byte load. The first four load scales before the weights and the last four after. Variants 10, 11, 14 and 15 alternate panels across lanes, and the others cover 64 consecutive columns per panel. Odd numbers also remove the final barrier. The c and f screens use the same IDs. A separate barrier still protects local split-K partials.

**Activation variants.** In d, pairs 0/1, 2/3 and 4/5 use four maximum chains, two-value LDS reads and four-value LDS reads. Odd variants exchange lanes after the barrier. Variant 7 uses a single maximum chain with the late exchange. In h, variants 0 and 1 keep the half-wave rows consecutive, with an LDS stride of the active row count or 16. Variant 2 interleaves the halves in LDS. Variants 3, 4 and 5 modify 0 with four maximum chains, a late exchange or packed maxima. The initial e sweep incorrectly used 96 values per lane at M=4, N=5120, K=6144, where the control uses 128. One output differed and the run was discarded. Sweep h matches both the width and tile height before requiring bitwise equality.

In g, variant 0 interleaves the logical rows before computing. Variant 1 adds packed maxima and the split reciprocal. Variant 2 interleaves only the LDS writes, and 3 adds streaming weight and scale reads to 0. Changing width can change the FP32 accumulation order. This sweep checked relative L2 below 0.005 against the full control and a sampled FP32 calculation. The final schedules preserve the original order.

**Boundary tests.** The [first paired sweep and repeats](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-waves-boundaries.json.gz) used all eight-row tiles with 32 columns. They skipped the last barrier on 64-row tiles with one row wave, four column waves, K128 stages, no global split, N ≤ 12288 and K ≥ 4096. Each compiler has 116 eight-row cases and 170 barrier cases, with control timings for each case on both GPUs. The archive also contains 432 extra eight-row trials per compiler in `repeats`, using six new seeds per GPU and row count.

At K=4352 or 4864 the last barrier helped in 19 of 20 cases on FlyDSL 0.4.1 and 16 of 20 on 0.5.5. The N=2048, K=4608 grid also lost 1.61–1.76% at M=97 and 128 on 0.4.1. We retained the barrier on narrow grids and for partial groups of four K128 stages.

Median eight-row time change across 48 repeats per cell, with M=5–8.

| N × K | 0.4.1 | 0.5.5 |
| --- | ---: | ---: |
| 672 × 7168 | +0.12% | −0.25% |
| 704 × 7168 | +0.49% | +0.15% |
| 736 × 7168 | +0.44% | +0.13% |
| 768 × 7168 | +0.87% | +0.16% |
| 2048 × 2048 | −0.44% | +0.09% |
| 3072 × 2048 | −1.22% | −0.30% |
| 4096 × 2048 | −1.45% | −0.11% |
| 5056 × 2048 | −0.39% | −0.54% |
| 5120 × 2048 | −0.73% | −0.14% |

At K=7168 we kept the original mapping above N=640. At K=2048 the broader set of 60 shapes improved on average on both compilers. The 5120-column QKV results on 0.5.5 ranged from +0.11% in the first sweep to −0.14% in the repeats. Treat that change as a tie.

## Fused QKV conversion and wider tiles in vLLM

[Selector comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/qkv-pairs.md) · [Search samples and ISA metadata](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-qkv-pairs-search.json.gz)

The control includes the DeepSeek KV-A prefill changes. Suffix 13 means FlyDSL 0.5.5 and 41 means 0.4.1. The search recorded 868 builds. We skipped 42 with spills or scratch before timing 2,870 comparisons. In each timing group the control has index −1. Percentages below are geometric means of median paired latency ratios. A positive change costs time.

| Sweep | Change | Outcome |
| --- | --- | --- |
| a13 | Broadcast per-token scales from a subset of WMMA lanes at M=64. | 25/96 wins, +1.27% overall. |
| b13, b41 | Retest the leading broadcasts at M=32, 64 and 128 on both GPUs. | 66/160 wins on 0.5.5 and 70/160 on 0.4.1. Latency rose 0.48% and 0.70%, respectively. Four builds spilled. |
| c13 | Reuse decoded weights over two 16-row tiles at M=17, 24 and 32. | 32/66 builds spilled. Even the fastest of 102 comparisons cost 18.98% more. |
| d13 | Read multiple FP32 partial sums per lane or change their LDS order. | Six builds spilled. Only 23/376 comparisons improved, +4.65% overall. |
| e13 | Share converted inputs across two successive 32-column passes. | All 200 comparisons lost, +13.93% overall. |
| f13, f41 | Isolate packed BF16 maxima, reciprocal calculation and cache policy at M=9, 12, 13 and 16. | Keeping the original reciprocal and loads improved both Llama and Gemma QKV on both compilers. At N=16384, K=3072 it lost all 16 comparisons. |
| g13, g41 | Test packed maxima with and without streaming BF16 reads at 34 output widths per K. | At K=4096 and N=3840–4096 the original reads with packed maxima cost 4–13% more. Just above 4096 the same change saved time. K=3840 needed a wider grid for consistent gains on 0.4.1. |

**Variant key.** In a and b, variants 1–4 load 16 scales together and 5–8 load 32. Even variants repeat the reads in each half-wave. Variants 1, 4, 5 and 8 issue them before the final WMMA. In c, even variants use packed maxima, and 2 and 3 split the reciprocal. In d, the remainder modulo three selects two contiguous partials, four contiguous partials or four across two columns. A remainder of at least three modulo six changes the LDS order. Variants 6–11 invert the control's maximum strategy. The exact-output check rejected an incorrect strided offset during development. We fixed the offset and excluded underfilled reductions before recording the sweep.

In f, variants 0, 2, 4, 6 and 8 use the original load policy, ordinary weight and scale reads, buffer modifier 4, streaming BF16 reads and buffer modifier 0 respectively. The next odd variant splits the reciprocal. Sweep g compares 0 with 6. The final change keeps only the maximum reduction under the measured width conditions.

The additional boundary checks use the `boundaries` entry in the search archive. The first screen enabled packed maxima at K=4096 above N=4096 and at K=3840 from N=6144. It covers 135 shapes per compiler. The repeat used different seeds for 39 shapes. At K=4096, N=5632, M=16 the first screen lost 0.31% on 0.4.1 and 0.91% on 0.5.5. The repeat lost 0.75% and 0.90%. For N=6176 and 6400, gains on 0.4.1 came with losses on 0.5.5. The final rule excludes these partially filled batches. The control checks include every excluded 32-column increment from N=3840 to 8192.

## Packed BF16 maxima for fused WMMA in vLLM

[Selector decision](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/packed-max.md) · [All timed candidates](results/packed_max.csv) · [Graph samples and final ISA metadata](results/packed_max.json.gz)

The control includes the two- and four-row selector. The search tested 695 kernels, excluding eight with spills before timing. The two R9700s divided the projections. Each trial rotated at least 128 MiB of packed weights and scales and alternated two BF16 inputs. We recorded 11 randomized rounds of two HIP graph replays after three warmups. All 2,461 timed comparisons passed a sampled FP32 check with relative L2 error below 0.002002. The raw archive uses suffix 13 for FlyDSL 0.5.5 and 41 for 0.4.1. Each timing group starts with the control at index −1.

| Sweep | Question | Result |
| --- | --- | --- |
| a | Can paired LDS writes help with 32 columns at M=9–16? | Four builds spilled. All but 10 of 136 comparisons lost to the control, including most of the paired variants. |
| b | Can a packed BF16 reduction shorten the critical path? | At K=6144 and 128 values per lane, replacing scalar FP32 maxima with pairs of unsigned 16-bit maxima cut VGPRs from 168 to 101. The 32-column fused path beat separate conversion on the Qwen attention output projection. |
| d | Can eight rows handle more columns at M=3–8? | At K=7168, N=576 the 32-column block saved 7–14% at M=5, 6 and 8. It lost at M=3. |
| e | Which grids justify fusion for K=5120 and 6144? | The cost rises just past multiples of 1,024 columns. At K=6144 the 128-value variant won for M=9, 12 and 16 at N=5120 and lost all three at 5152. |
| f | Does lower pressure make wider reads or more columns practical? | The 256-value K=8192 variant beat the previous SmolLM2 down path by 5–9%. Four 320-value candidates spilled on 0.4.1. This sweep replaced an incomplete run (c) where a K=2048 prototype read the same scale for both 16-column tiles. That run failed the FP32 check and was discarded. |
| g | How far can the 256-value schedule extend? | K=7168 and 8192 both favored fusion near 2048 columns. At N=2080 the extra block cost 12–23%. |
| h | Where do 32 columns work with eight rows? | The K=7168 variant switched from a loss at N=512 to a win at 544. K=8192 reversed from a win at 2048 to a loss at 2080. |

Variant 1 stores each partial separately and 2 pairs adjacent tiles. In sweep b, variants 10–15 use FP32 maxima and 16–21 use packed integer maxima. Each group of six tries one, four and eight independent reduction chains with first the corrected reciprocal and then the split reciprocal. Later sweeps retain four chains. Variants 17 and 20 use 16 rows and up to 32 columns, 27 and 30 cover 64 columns and 37 and 40 use eight rows. The higher number of each pair uses the split reciprocal. Only sweep f ran on both compilers during the search. The independent confirmation covers both compilers and both cards.

### Alternative wave counts near 85%

[Repeated trials per card](results/packed_max_repeat.csv) · [Repeated captures](results/packed_max_repeat.json.gz) · [Width comparison](results/packed_max_width.csv) · [Width samples and ISA](results/packed_max_width.json.gz)

The confirmation showed small gains at M=12–13 on Qwen attention output and QKV. We ran another four trials per GPU at M=9, 12, 13, 14 and 16. Each uses 13 pairs of three graph replays. We tested variants 17 and 20 on both GPUs. Variant 0 compares the separate path against itself. The largest median difference on that control over the four trials was below 0.3% on either compiler.

At N=7168, K=5120 the selected 160-value schedule with the corrected reciprocal improved all ten GPU and row pairs on each compiler. At N=5120, K=6144 the selected 128-value schedule improved eight of ten per compiler. GPU 1 was up to 1.73% slower at M=12. Switching to 256 values improved all ten on 0.4.1 but lost four on 0.5.5 with a worst-case 7.51% regression at M=16. The repeated measurements support using 128 values as the common choice.

A final direct comparison used the same BF16 activation and weight rotation for both widths, with both GPUs running each shape. We timed 11 rounds after three warmups at M=9–13 and K=6144. Between 4992 and 5120 outputs in steps of 32, the 256-value variant won all 50 comparisons on 0.4.1, averaging 2.42% lower time. On 0.5.5 it won 29 of 50, averaging just 0.16% lower time, with a worst regression of 2.07%. The CSV also covers 1024, 2048, 3072, 4096, 6144, 7168 and 8192 outputs. The archive includes separate conversion as the third path for each comparison.

## Short WMMA width and partial sums in vLLM

[Selector and confirmation](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/short.md) · [Per-candidate timings](results/short_widths.csv) · [HIP graph samples and ISA](results/short_widths.json.gz)

The pilot below identified two promising projections. Each follow-up sweep ran on two R9700s, splitting shapes between cards. A trial compares one candidate with the existing BF16 layer at the same M, N and K. The graph rotates at least 128 MiB of packed weights and scales and alternates two inputs. We time two replays in each of 11 randomized rounds after three warmups. The CSV gives the median paired change in layer time. The maximum relative L2 error against the sampled FP32 calculation was 0.002155.

* **Width sweep (b)** covered M=2–4 at 50 N/K pairs. We compared 2 × 16, 4 × 16 and 4 × 32 row and column tiles. Both compilers passed the assembly check on all 150 builds. At K=8192 and M=4 the 4 × 16 tile cut time by 27% at N=512 but added 5–6% at N=2176. A single rule for all widths would slow down both very narrow and some wider outputs.
* **Accumulator sweep (c)** covered M=1–4 at 12 N/K pairs. Each compiler built 144 candidates. Variant 0 updates all eight FP32 slots per lane. Variant 1 retains only the two or four required slots and leaves the LDS stride unchanged. Variant 2 also packs the two half-waves into adjacent rows. Variant 3 writes only from lanes 0–15. On each compiler 35 of the 36 variant 3 builds spilled and were excluded before timing. The remaining 109 builds passed. Variants 1 and 2 both cut time on the 4 × 32 path. Packing the LDS rows had a smaller and inconsistent effect on the two target projections, so we retained the original LDS layout.

The 2 × 16 candidates run only when M ≤ 2. The raw archive uses suffix 41 for FlyDSL 0.4.1 and 13 for 0.5.5. The build field `v` is ten times the variant number plus the row count. Entry −1 in each timing group is the control.

## Two and four input rows for fused WMMA in vLLM

[Per-candidate timings](results/short_rows.csv) · [Graph samples and ISA metadata](results/short_rows.json.gz)

The medium-batch selector leaves several small projections below the fused reference. For M=1–4 we tried distributing each input row across eight or sixteen lanes in a wave. This prepares four or two rows respectively. Each lane reads its K8 fragment. The lane permutation for a K16 group uses XOR with the row count times the position within the group of cooperating lanes. This lets the four-row variant consume four K16 groups per iteration of the outer BF16 load pattern. Both variants use packed scale words.

Nine projections were split between two R9700s. We varied wave count, values per lane and 16, 32 or 64 output columns. All 93 builds per compiler passed the spill and scratch checks. The graph rotates at least 128 MiB of packed weights and scales and alternates two input matrices. Three warmup rounds precede eleven randomized paired rounds of two replays each. The maximum relative L2 error on 32 sampled columns across all rows was 0.002453 or less. This is a first sweep with one GPU per projection. Only 54 of 310 candidates won on FlyDSL 0.4.1 and 53 of 310 on 0.5.5.

| Projection | M | Rows × columns | BF16 per lane | Change on 0.4.1 | Change on 0.5.5 |
| --- | ---: | --- | ---: | ---: | ---: |
| SmolLM2 down | 2 | 4 × 16 | 128 | −3.47% | −3.11% |
| SmolLM2 down | 3 | 4 × 16 | 128 | −4.01% | −4.57% |
| SmolLM2 down | 4 | 4 × 16 | 128 | −2.46% | −2.70% |
| DeepSeek-V3 KV-A | 2 | 2 × 16 | 56 | −4.88% | −3.29% |
| DeepSeek-V3 KV-A | 3 | 4 × 32 | 56 | −4.62% | −4.10% |
| DeepSeek-V3 KV-A | 4 | 4 × 32 | 56 | −6.05% | −4.86% |
| Qwen BA | 4 | 4 × 16 | 80 | +23.48% | +24.64% |

These pilot results motivated the width and accumulator sweeps above. The follow-up uses fresh inputs and both capture orders on each GPU. Qwen BA retains the existing fused dot path at these batch sizes.

## Split-K grid order and medium batches in vLLM

[Selector decision](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/medium.md) · [Sweep tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/order-trials.md) · [Build and timing archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-order-search.json.gz)

We compared complete BF16 layers against the selector with split-K weight hints. Two R9700s handled disjoint projections. Each graph alternated two inputs and rotated at least 128 MiB of packed weights and group scales. The first three randomized rounds warm the kernels. Nine measured rounds use three graph replays per configuration. All timed builds had zero spills, private segment bytes and scratch operations. We checked a grid of 32 rows and 32 columns against an independent FP32 calculation with relative L2 below 0.005. The full output also had to match for two-way launch reordering and comparisons between two unsplit schedules. The final selector comparison uses fresh inputs and checks all rows.

* **Grid order (a).** The existing grid advances K partitions before output tiles. We grouped 2, 4, 8, 16, 32 or 64 neighboring output tiles before switching partitions, where the column count allowed it. Variant 0 traverses all output columns first. At M=48, 64 and 128 the 110 comparisons broke even on average.
* **Combining traversal and hints (b).** At M=96 and 128 we tried the existing order (1), eight tiles (8) or all columns (0), paired with one or four traversal rows and five activation and weight hint pairs. The best overall combination, one traversal row and all columns first with both hints at zero, won 13 of 14 comparisons by 0.48% on average. The deployed selector keeps the existing block mapping.
* **128 tokens (c).** We varied tile height, output width, wave grid, K stage, unrolling, split count and weight hint on seven projections. Eight builds spilled. A 128 × 64 tile with two K partitions removed a second weight decode at N=2048, K=8192. The strongest candidate was 10.17% faster there. Most alternatives for wider grids lost.
* **96 tokens (d).** We compared four wave grids and the same stage and partition choices with one 96-row tile. Variant 1 retains the prior load width. Variant 96 also pairs weight loads for the K128 stage. The 96 × 64 tile with two waves per axis covers three WMMA row fragments per wave and works across the 14 tested projections. We skipped six builds with spills.
* **Narrow grids (e).** We tested two global partitions on a single 128-row tile at M=65, 96, 112 and 128. Six widths between 1088 and 2048 and ten depths from 3072 to 32768 gave 720 comparisons. 713 improved. At K=3072 several gains disappeared, so the new 128-row dispatch starts at K=5120. M=65–96 uses the smaller tile instead.
* **Partial sums and activation loads (f).** Variants 104, 108, 116 and 132 read four FP32 partials in slices of 4, 8, 16 or 32 values. Variants 204, 216 and 232 use pairwise addition and keep the final partition in registers. Variants 301 and 302 use 8 or 16 activation values per copy with different cache policies. Variant 1 changes K stages and unrolling. A separate combination of intra-workgroup and global K partitions triggered an MLIR assertion during compilation. We removed that family, recovered the eligible builds and repeated the comparison. A 64-value pairwise variant exceeded the 64-row tile’s accumulator length and failed validation before timing. It is excluded. Of 152 retained builds, 12 had spills. Slicing the partials let the 128-row four-partition tile compile without spills at N=1536 and K=10240, but it needed 254–255 VGPRs. The best run saved 24.61% against the old two-row-tile control. We have no second-compiler confirmation for that specialized reduction. The selector keeps the standard two-partition reduction at M=128.
* **Boundary checks (g).** We compared one, two or four splits, K64 and K128, and hints 0 and 6 across 48 projections at M=65 and 96. With two splits, paired K128 reads spilled on some narrower grids on FlyDSL 0.5.5. The K64 stage avoided those spills on both compilers. The chosen schedules improved all 96 comparisons per compiler. The geometric mean time fell 18.65% on 0.5.5 and 17.49% on 0.4.1.

Sweeps a through f used FlyDSL 0.5.5. Sweep g and the independent confirmation used both compilers. Run `python order_search.py` in the results directory to regenerate the sweep tables. The build numbers in the report map to the configuration and variant columns in the CSV.

## 64-row WMMA and activation trials in vLLM

[Selector decision](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/hints.md) · [Sweep tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/handoff-trials.md) · [Individual comparisons](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-handoff-trials.csv)

These trials measure the complete BF16 layer on two R9700s. Each GPU takes a disjoint subset of projections in the search. The control is the selector after the two-buffer KV-A change. We rotate at least 128 MiB of packed weights and scales, alternate two BF16 inputs and shuffle the replay order each round. After three warmups, most sweeps use nine rounds of three graph replays. The conversion sweeps q and w use eleven rounds of two replays. The tables report geometric means of median paired time ratios. A build must have zero register spills, private segment bytes and scratch operations to enter timing.

| Sweep | Candidate design | Decision |
| --- | --- | --- |
| a | Hold the final scales in registers. Move the first LDS barrier, the next stage write and the second barrier progressively earlier. Variants 1–3 move them before the final WMMA, 4–6 between WMMA and scaling. | Only 11/72 wins. Mean latency rose 2.83%. |
| q | Stripe the BF16 reads across a workgroup or a wave. Each set of four tries eight values per workgroup stripe, eight per wave stripe, then sixteen in each pattern. Sets start with ordinary loads, buffer loads with hint 0, then buffer loads with hint 6. | 60/180 wins at M=64 and 128. An initial wave offset error failed validation before timing. Measurements use the corrected 32-lane stride. |
| p | Pad each temporary FP8 row by 32, 64, 128, 192, 256, 384, 512, 768 or 1024 bytes in variants 10–18. | Mean latency rose 0.11%. |
| b | Store FP8 activations as K panels of width 64 to 2048 in powers of two. Variants 20–25 index by actual M and 26–31 use a fixed height of 64. | 29/108 wins and a worst slowdown near 40%. |
| c | Split K between two wave groups in a 64 × 64 tile. Compare contiguous and interleaved partitions, 1 × 4 and 2 × 2 waves, one or two global splits, K64 or K128, unrolling and two LDS buffers. | All 224 trials lost. Mean latency rose 14.98%. |
| w | Test legal conversion widths from 8 to 128 BF16 values per thread with ordinary reads or buffer hint 6. | 118/324 wins at M=64, 128 and 256. Mean latency rose 1.49%. |
| d | Try the 15 other activation and weight hint pairs from 0, 2, 4 and 6 on 17 projections. | A smaller weight hint helped several deep split-K projections. The full sweep averaged 2.97% slower. |
| e | Hold the activation hint at 0 and change the weight and scale hint from 6 to 4. Sweep six widths, thirteen depths and M=48, 49, 56 and 64. | In the retained range, 36/36 comparisons improved on each compiler. |
| f | Repeat that comparison at 84 projection sizes near the proposed boundaries with M=33, 48, 49 and 64. | Inside the range, 154/160 wins on FlyDSL 0.4.1 and 155/160 on 0.5.5. Mean latency fell 1.24% and 1.16%. |

The first seven sweeps used FlyDSL 0.5.5. Both compiler versions ran e and f and the independent selector confirmation. Each candidate matched the last output tensor exactly except for sweep c, where the reduction order changes. That sweep used an independent sampled FP32 reference with a relative L2 limit of 0.005. The other WMMA sweeps also checked sampled FP32 error. Conversion sweeps audited the converter and WMMA sweeps audited the projection. The archived samples contain the configuration, variant, build metadata and timing history, including losing trials. Run `python handoff_search.py` from the results directory to regenerate the tables.

## KV-A conversion and projection with eight waves in vLLM

[Selector report](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/mixed.md) · [Trial tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/mixed-trials.md) · [Raw measurements](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-mixed-search.json.gz)

All trials use the 576 × 7168 DeepSeek-V3 KV-A projection. Each screen compares a complete BF16 layer with the preceding selector in randomized order. Each candidate had to match the final output tensor bit for bit. The search rejected 29 builds with scratch use before timing. In the archive, `opt=0` denotes the control. A list holds the variant ID followed by the chunk sizes. Build records in the 0.5.5 screens define the base variants used by later rounds.

* **Conversion groups (a).** Splitting 128 threads across two rows required 112 BF16 inputs per lane. This lost all 72 comparisons. Four rows required 224 inputs per lane and spilled on every build. We also varied the number of partial maxima, reciprocal implementation and cache policy.
* **Thread counts (b, c).** We tested 256 or 512 threads on 64–256 rows with 16, 28 or 32 inputs per lane. Two builds spilled. A 256-row tile with 256 threads improved M=8192 and lost roughly 10% at M=2048 with the original chunks. A second sweep kept 128 threads and tried heights from 80 to 256 in four-wave grids. Fifteen builds used scratch. Only one of 162 timings beat the control.
* **Loads (d, e, f).** We varied the number of row tiles traversed together, paired K16 weight loads and staging widths. In d, 16-byte staging used two eight-byte FP8 activation reads and also changed the final projection. In e we kept the final projection unchanged and compared a single 16-byte activation read against the split reads. Screen f isolated the last grid, where changing activation width alone improved mean time by at most 0.2%. We retained its previous code.
* **Chunks and conversion (g, h).** Screen g retuned the first, intermediate and final chunks for the 192-row and 256-row tiles. In h we varied the conversion vector size and cache policy, with traversal groups of one, four or eight. The 28-value converter compared seven K4 copies with three K8 copies followed by one K4 copy. The latter gave the best average time on long sequences.
* **Boundaries (i, j).** We screened initial conversions of 512 through 1792 rows in 256-row steps. The grid fills the middle with groups of seven 256-row tiles. Final chunks stay on 128-row WMMA. For M=2176 even the best candidate lost more than 6%, so the selector keeps the old path. Screen j checked the selected sequence of chunk sizes on 204 full and partial row tiles with each compiler. Streaming reads gave fewer regressions around short grids.
* **Full rotations (k).** All 58 weights were used in a second comparison of conversion width and traversal on both cards. The `pilot` records are a separate 18-size check with the same mixed schedule for all newly selected shapes. At M=2048 that schedule was within 0.1% of the control on average. Screen k supported using K4 conversion throughout the short grid. The final independent runs use the production selector and fresh seeds.

## Tile height and wave grid at M=33–64 in vLLM

[Selector and layer comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/midrows.md) · [Timing tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/midrows-trials.md)

* **LDS layout (a, b).** At M=64 we compared eight-byte and sixteen-byte weight stores with six swizzles, then varied the row bits used to swizzle the activations, weights or both. The first sweep lost all 144 comparisons. The second won five of 198. We kept the existing layout.
* **Geometry (c, d, h).** At M=33 and 48, three 16-row WMMA fragments reduced work. We compared two and four column waves, K64 and K128 panels, one and two buffers, and one and two iterations per unrolled loop. Nine builds used scratch. Larger groups and K256 panels failed to win. At M=56 and 64 we increased the unroll factor to four on K64 and three on K128. We excluded 23 builds for scratch use.
* **K order (e).** We staggered the starting K stage by column, varying the repeat period and stride. Only three of 108 comparisons won. The change also alters summation order, so we kept the previous order.
* **Conversion (q).** We varied how each thread reduces its BF16 values, including packed integer magnitudes, separate partial maxima and a second lane reduction. Splitting the reciprocal calculation was another option. The best average improvement was below 0.3%.
* **Finalists (f, g, i, j, k, l, m).** We tested the 48-row tile over a wider set of dimensions, then compared grids for 64 rows. The K128 stage on the 48-row tile lost on FlyDSL 0.5.5 just above N=14336. K64 won there on both compilers. We also compared cache modifiers and padding at N=8192. The raw archive includes rejected builds, paired observations, and fresh trials with both capture orders on both GPUs.

## Row waves at M=33–64 in vLLM

The [R9700 comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/rowwaves.md) reports the final BF16 layer results. The [trial tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/rowwaves-trials.md) include rejected builds and the widths where a different tile wins.

* **Geometry (a).** We fixed M=64 and tried 16 or 32 columns, one to four waves per K partition, K64 or K128 staging, one to four partitions and register or LDS activations. Thirty of 251 builds used scratch and were excluded. Of the six projections tested on FlyDSL 0.5.5, only Qwen3 14B QKV gained consistently.
* **Buffering (b).** At M=48 and 64 we varied staging depth, unrolling, padding, lane order, swizzling and cache policy. Six more builds used scratch. Two buffers with swizzling won on QKV. At N=5120 and K=2048, the small initial win failed to repeat on both compilers.
* **Lane order (c).** We kept the previous K128 tile and changed which lanes fetched each weight and scale pair. Versions 1–9 exchanged bit pairs (1,5), (1,6), (1,4), (2,5), (0,5), (3,5), (4,5), (0,3) and (0,4). Versions 10–13 rotated bits 1–5 or 1–6 in each direction. Every permutation raised geometric mean latency across ten shapes, by 1.1–3.3%. Versions 14 and 15 forced wide and narrow activation loads on the opposite geometry. Both lost more than 5%. All outputs matched the control bit for bit.
* **Boundaries (d, f, g).** Both compilers ran 63 projections with three variants and two further sweeps of 136 and 102 projections with the two-buffer candidate. Each used M=33, 48, 56 and 64. Crossing 224 workgroups at K=5120 raised time sharply. At K=8192 the two compilers disagreed. The selector leaves both cases alone.
* **Reusing LDS (e).** After the final WMMA barrier, we reused the staged weight storage for the FP32 partial sums. Versions 20–27 used 8,704 LDS bytes per group instead of 16,896. Odd versions requested eight waves per execution unit. Versions 22, 23, 26 and 27 interleaved K stages. Versions 24–27 also swapped two bits of the weight lane index. At M=64 none of these variants beat the previous selector for N=6144, 7680 or 8192 in this sweep. Version 25 averaged a 0.3% gain across the 16 tested shapes. It only won at M=64 on the two widths already served by the selected tile, so the new storage path stays experimental.

## KV-A prefill grid in vLLM

The [R9700 comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/grid.md) and [trial tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/grid-trials.md) cover DeepSeek-V3 KV-A at N=576 and K=7168. The archive groups 3,910 comparisons by compiler and screen. Each control (opt=0) uses the preceding production schedule. Other opt values list row counts in execution order, including the last chunk. A pair uses the same device, inputs and weights. All candidates matched the preceding schedule bit for bit at the final graph output. We measured nine randomized HIP graph rounds after three warmups.

* **Repeating smaller chunks (a).** With 10 weights on FlyDSL 0.5.5, we swept intermediate chunks of four to seventeen 128-row tiles at seven sizes from M=2048 to 16384. The first chunk had eight tiles or matched the middle chunks. Repeating fourteen tiles gave a 126-workgroup grid and saved time on longer sequences.
* **First and last chunks (b, c).** Both compilers tested 301 schedules with 10 weights at M=4096, 6144, 8192, 12288 and 16384. Screen c fixed the middle chunks at fourteen tiles and tested five starting sizes with different endings at 69 sizes per compiler. Ending with seven, ten, fourteen or seventeen tiles kept the last grid near a multiple of 32 workgroups.
* **Shorter sequences (d).** We varied the initial conversion from seven to fourteen tiles and used up to two intermediate chunks. Each compiler ran 692 comparisons on 14 weights from M=1792 through 7168. At M=4096 none beat the existing split of 1024 plus 3072 rows on either compiler.
* **Partial tiles (e, f).** Screen e used 16 weights at 127 sizes from M=6785 to 32731. Screen f used 18 weights to compare 199 schedules at smaller sizes per compiler. With 46 or 53 row tiles the regular fourteen-tile step lost to the earlier 24-tile step in every trial on both compilers. We kept the 24-tile step there.
* **Independent checks.** The full 58-weight rotation uses 11 measured rounds, alternating capture order on both cards at selected sizes. We also measured eager submission and standalone conversion and projection. The [report](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/grid.md) gives commands for replay.

## Narrow dot and BA fusion in vLLM

The [R9700 report](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/ba.md) and [trial tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/ba-trials.md) cover 5,164 comparisons. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-ba-search.json.gz) stores the candidate settings in choices. The opt field indexes those settings and matches i in the ISA metadata. Each group starts with opt=0 for the previous implementation. Suffix 13 means FlyDSL 0.5.5 and 41 means 0.4.1. Each screen used three warmups, then 11 rounds for a, c, e and i, 15 for g, and 13 for the rest. All times are microseconds per projection from randomized HIP graph replay, including input conversion and BF16 output. Some screens reused the same compiled kernels. The archive stores the matching ISA record in each screen.

* **BA tile sizes (a, b).** Each workgroup converts eight or sixteen rows, then projects 16, 32 or 48 columns. The first screen used 96 weights at 21 batch sizes. The second used 486 weights at 46 sizes. With the full rotation the M=8 win disappeared. At M=41 the eight-row kernel needs 36 groups and the sixteen-row kernel needs only 18. At M=81 the sixteen-row kernel also needs 36 groups, so we kept the wider tile there.
* **BA reads and K order (c, d).** For each tile we compared global loads and buffer loads with modifier 6 for BF16, packed weights and scales. We also interleaved whole K64 panels among the waves. Screen c used 32 or 96 weights and d used 96 or 486. For 11–40 rows interleaving helped on 0.5.5 but lost to consecutive panels on 0.4.1. Option 33 keeps consecutive panels, as does 41 for 41–80 rows. We saw no consistent improvement at 4096 or 8192 rows.
* **Dot geometry (e, f).** Threads handled 16 or 32 K values and exchanged packed FP8 words among different numbers of lanes. The base mode spreads the K indices that feed a lane across a wave. The seq mode assigns consecutive groups to that lane. An early XOR shuffle generated invalid DPP operands during assembly. We removed the XOR candidates before the recorded screens. The e screen used 144 weights. The f screen tested both cards on the same batches with 486 weights. At M=9 and 10 the eight-column candidate using four lanes was faster, but changing to that distribution also cost time at smaller M. We kept a shared four-lane rule for the 16-column dot path.
* **Other projections (g).** The full weight rotations compared new dot schedules on 18 projections. On KV-A, four lanes with consecutive K16 groups helped at M=3. Changes to four- and eight-column tiles gave mixed results on wider projections.
* **Dot boundaries (h, j, l).** Screen h checked 354 shapes from 155 projections with up to 96 weights. Screen j checked 666 shapes from 96 projections with 6144 ≤ K ≤ 8192, using up to 64 weights. Screen l replayed 20 cases with complete rotations on both cards. K=3840 lost at some widths. Above K=6144 several narrow outputs were sensitive to grid size and weight rotation. In particular M=16, N=128, K=7168 lost in three of the four full-rotation trials. The selected rule requires complete K512 waves and caps K at 6144 below N=256 or 8192 through N=1024.
* **BA cache policy (i).** Across 14 sizes and 486 weights, option 501 kept the original 128 BF16 values per thread and switched the 48-column tile’s weight and scale buffer loads to modifier 0. It improved all 14 timings on both compilers. The cache value −1 indicates ordinary global loads.
* **Verification (balanced, checks).** The balanced trials switch capture order for all 53 validation sizes on each GPU. The checks include exact diagonal projections and comparisons against the previous kernel after permuting inputs, weights and scales to match the new K reduction order.

## KV-A workgroup tiles in vLLM

The [R9700 report](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/kva.md) and [trial tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/kva-trials.md) cover 4,257 candidate comparisons on the standalone DeepSeek-V3 KV-A projection, N=576 and K=7168. In the [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-kva-search.json.gz), suffix 13 denotes FlyDSL 0.5.5 and 41 denotes 0.4.1. Each group starts with the production control at opt=0. The other values index choices and match i in the ISA records. Each screen measured nine randomized HIP graph rounds after three warmups. All times include BF16 input conversion and BF16 output, in microseconds per layer.

* **Mixed conversion (a13).** We varied the number of independent maxima, the reciprocal algorithm and the BF16 load cache modifier for the 56 values per thread. Across six sizes and 12 weights the best geometric mean time increased 0.11%.
* **Mixed and final WMMA tiles (t13, e13).** We varied only the mixed projection or only the final projection with the same 67 four-wave schedules. Five builds needed scratch in each screen. The remaining 62 lost all three mixed-grid cases. In the last grid the best average was 1.24% slower over six sizes. Both tests used ten weights.
* **Conversion writes (s13).** The wide version pairs six of seven 8-byte FP8 stores into three 16-byte stores. We also reversed conversion workgroup order and varied read and write cache modifiers. A store option of −1 uses an ordinary global write. No candidate beat the control at M=6144 or 8192 with 12 weights.
* **Buffer placement (mem13).** We tested reusing the first allocation with separate even and odd buffers, placing successive chunks at opposite ends of one allocation sized for the largest adjacent pair, and reserving space for the entire sequence. Initial conversion widths were 16, 32 and 56. Both cards tested the even and odd layout with width 16. Changes were small and inconsistent with 12 weights. This exploratory screen has no separate ISA audit and none of its changes shipped.
* **Local K partitions and wider workgroups (k13).** We tested 72 schedules on nine sizes with ten weights. A preliminary compilation used separate capacity checks for staging and reduction storage. The compiler rejected some layouts. We filtered their combined LDS requirement before rerunning the screen. Eight compiled variants needed scratch and were excluded. This screen used width 16 for the initial conversion, including M=512 where the control uses width 32. We restored the production width in all later screens.
* **Traversal and unrolling (r13).** We varied the traversal group, weight cache modifier, K depth, unroll factor, staging and LDS layout of three tile families. All 120 candidates compiled without spills. We ran 1,120 comparisons on subsets of 17 sizes with 16 weights.
* **Boundaries (p13, p41).** We narrowed the search to seven options over 162 sizes from 128 through 1680, with 24 weights. The 0.5.5 records reuse the r13 ISA audit. On 0.4.1 the compiler spilled five VGPRs for the swizzled 32-row option 312. We dropped it before timing. The new selector uses 300, 346 and 342. A separate repeat uses the full rotation on each card with both graph capture orders. Records named checks hold the additional numerical comparisons.
* **Follow-up (d13, d41, w13, w41).** These use the chosen selector as the control, with 58 weights and both GPUs at each size. The ISA entries come from the p screens. The d screens tested ten sizes between M=289 and 320 and the w screens tested 45 sizes between M=129 and 608. Option 344 saved 3.20% and 2.90% on 0.5.5 in the 289–320 range but cost 0.25% and 1.12% on 0.4.1. We kept a common schedule.

## Workgroup split-K order in vLLM

The [R9700 results](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/interleave.md) compare alternating and consecutive K stages inside one workgroup. The [trial tables](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/interleave-trials.md) cover 1,708 candidate comparisons. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-interleave-search.json.gz) joins each row to its ISA record using i. The control starts each group with i=−1. Suffix 13 denotes FlyDSL 0.5.5 and 41 denotes 0.4.1. Times are microseconds per projection in shuffled HIP graph rounds. After three warmups each screen used 11 rounds except b, which used nine. The search used three rotations per round. The first four screens ran on the ten wide M=64 projections selected for the load-order tests or a subset.

* **Load and LDS write order (a13).** Bits 0 to 3 of v load A first, publish B first, read scales before weights and write scales after decoded weights, respectively. Among the 15 combinations tested across ten projections the best geometric mean improvement was 0.08%.
* **Occupancy (o13).** The compiler target in waves per execution unit is v minus 20. Five of 70 builds needed scratch and were excluded before timing. Some targets were unreachable with the existing allocation. No target gave a consistent benefit without spills.
* **Scale exchange (w13).** Six projections assign one wave to 16 columns on a K128 tile. Variants 40 and 44 assign paired weight loads from consecutive or alternating K32 groups to the two half waves. Variants 41–43 and 45–47 shuffle scale bytes between those half waves, selecting FP8 bytes by shifting, by instruction index or by vector indexing. This saved 512 bytes of LDS but lost all 36 comparisons. The two alternative lane orders 48 and 49 kept scales in LDS.
* **Staggered reads (s13).** Each column block starts at a different K stage within its partition and wraps around once. Variants 60–62 use the block column modulo 4, 8 or 16 with the last variant requiring at least 16 stages. Variants 63–66 and 72 multiply the column index by 1, 2, 4, 8 or 3 before reducing modulo the stage count. Variants 67–70 divide by 2, 4, 8 or 16 first. Variant 71 rounds the column down to a multiple of four. An initial prototype skipped publishing the first tile to LDS. The numerical check rejected it. We restored that write and used only the corrected runs. The best geometric mean latency was 4.57% higher.
* **Workgroup partition order (i).** All 93 eligible cases used up to 32 layers. Within one workgroup, variant 51 deals out one K stage at a time across all partitions. Variants 52–54 interleave sets of 2, 4 or 8 partitions. Variants 55–56 alternate groups of two or four consecutive stages across all partitions. Only evenly divisible schedules were timed.
* **Width and batch boundaries (b).** We repeated variant 51 over 357 combinations of M, N and K on 76 projections, using up to 16 layers. At N=320 and 512, K=7168, the smaller batches sometimes lost over 2% on 0.4.1. For the narrow path the cutoff is above 512 columns. K=16384 showed mixed results on wider projections. K=32768 improved all 66 comparisons on each compiler. The final rule covers 180 of the 357 cases per compiler.
* **Independent repeats (balanced).** Each changed catalog shape has four trials per compiler, one for each combination of capture order and device. These use the full weight rotation and 13 rounds. The previous kernel also receives explicitly permuted activation and weight panels as a numerical check outside timing.

## Narrow WMMA conversion in vLLM

The [R9700 results](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/reciprocal.md) cover the BF16 layer on two compilers. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-reciprocal-search.json.gz) retains 2,223 candidate comparisons. Suffix 13 means FlyDSL 0.5.5 and 41 means 0.4.1. Within each search, join the rows to the ISA records by i to read the variant v. Each group starts with the previous kernel at i=−1. After three warmups we measured 11 rounds in microseconds per layer. The separate cost and balanced graph replays used 13 rounds.

* **M=64 scale staging (a13).** All 40 schedules that kept K16 scales in registers and weights in LDS lost. The best geometric mean latency penalty was 5.35%. Variants 0 and 1 shift scale bytes explicitly, while 2 and 3 select the byte directly. Even variants used cache modifier 0 and odd variants used 6.
* **M=64 activation layout (k13, p13).** We changed both conversion stores and WMMA loads. Only one of 39 K-major slab tests improved latency. Here v gives the K extent of a slab. For padding, v minus 1000 gives the extra bytes per row. Padding by 256 bytes won six of ten projections and reduced geometric mean latency by 0.23%. We left the layout unchanged.
* **Reciprocal (d).** Two variants split the reciprocal of the FP32 row scale into high and low parts. Variant 1 used division and 2 used the AMD reciprocal instruction. We measured each on 19 projections at 11 batch sizes. Neither worked consistently across standalone conversion, fused dot and fused WMMA.
* **Row maximum (t).** On 12 narrow shapes with 24 layers we tested both reciprocals alone (1–2), then 2, 4, 8 and 16 independent partial maxima per lane. Variants 3–6 kept the old rescaling, 7–10 used reciprocal 1 and 11–14 used reciprocal 2. Variant 13 reduced time on all 12 shapes with both compilers.
* **Width cutoff (n).** On 53 projections across seven input widths we compared 9 and 13 to the previous kernel using 32 layers. The selected variant 13 won all 102 cases through N=640 with each compiler. Losses at 704 and 768 motivated the cutoff. We discarded exploratory 0.4.1 timings for t and n that overlapped compilation and repeated them in isolation.
* **Validation.** The cost series contains independent timings of 17 wide M=64 projections. The balanced series repeats each affected catalog shape four times across two cards with both graph capture orders. Each trial includes the draft, previous and selected implementations.

## Pipelined KV-A prefill in vLLM

The [R9700 comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/chunks.md) measures the complete BF16 layer for the DeepSeek-V3 KV-A projection. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-chunks-search.json.gz) has 4776 chunking and workgroup comparisons plus 736 traversal and cache comparisons. Suffix 13 denotes FlyDSL 0.5.5 and 41 denotes 0.4.1. Each group starts with the previous selector (opt=0) on that GPU. Times are microseconds per layer after three warmups. Each candidate's final captured output matched the previous selector exactly.

* **Chunk sizes (s, m, a).** We tested 98 first splits in steps of 128 at M=2048, 4096 and 8192, then 600 unequal three-chunk plans and 442 two- or three-chunk plans. These screens used 12, 8 and 12 layers respectively and seven measured rounds. In series s the integer gives the first chunk length. Elsewhere a list gives the lengths in order, leaving the remaining rows for the final projection.
* **Workgroup order (r).** The two entries give a variant ID and the first chunk length. The ID modulo six selects 0, 1, 2, 4, 8 or 14 conversion groups per projection group before the remaining conversions. Zero assigns the first workgroup IDs to all projection tiles. IDs 0–5 kept the weight cache modifier at 6 and IDs 6–11 used 0. We kept ID 0 after 346 comparisons with ten layers and seven measured rounds.
* **Long sequences (p, b).** Series p measured the original two-to-one interleave over 51 batch sizes using 12 layers. Series b used projection tiles first and ten layers over 52 sizes. The two series used nine rounds and 416 and 547 candidates per compiler respectively. Allocating a separate buffer for every chunk increased the working set at large M.
* **Buffer reuse (d).** We retained the initial conversion and alternated the next two buffers, testing 682 schedules per compiler across 130 sizes with 12 layers and nine rounds. We varied the initial chunk from seven to nine row tiles and tested repeated chunks of 2048, 2560, 2816, 3072, 3328, 3584 and 4096 rows. The initial rule won all 122 sampled sizes at M ≥ 1665 on both compilers. The eight smaller sizes did not give consistent gains. The replay series use 58 layers and 11 measured rounds per trial.
* **Traversal and cache modifiers (v).** Each compiler ran 23 alternatives and a control at 16 sizes with 12 layers and nine rounds. Here opt=0 selects the new pipeline with the original WMMA settings. Other opt values index the ISA records by i. Each record lists row traversal group size, FP8 activation cache modifier and packed weight cache modifier in order. Each combination has two ISA records, one for the mixed kernel and one for the final projection. The boundary series record separate 58-layer measurements on both cards, alternating capture order around the first batch that uses the pipeline. At M=1665 and 1673 the new schedule lost 11 of 12 trials each on 0.4.1. We moved the cutoff to M=1696. The cache series repeats the best modifier choice (4, 0, 0) on the same 58-layer rotation. We retained (4, 0, 6) pending broader validation.
* **Excluded runs.** The first exploratory interleaved grid requested more conversion workgroups than available rows for some splits and caused GPU memory faults. We discarded those runs and enforced the size constraint before repeating the search. The deployed grid assigns exactly one conversion workgroup per remaining row. Capturing ten candidate graphs at once also exhausted device memory above M=16384. We reduced that batch to three and retained one complete measurement per candidate.

## Paired token scales in vLLM

The [R9700 report](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/vectors.md) compares the complete BF16 layer, including dynamic activation conversion. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-vectors-search.json.gz) contains 583 candidate builds. Two builds that spilled registers were excluded from timing. Series ending in 13 use FlyDSL 0.5.5 and those ending in 41 use 0.4.1. A timing row with index −1 is the control. Other indices refer to ISA records in the same series. The initial screens used 11 randomized rounds following three warmups.

* **Token reads (e).** Variants 0–2 request four FP32 scales per lane at output, before the last WMMA stage or before the first stage. Variants 3–5 request two at the same locations. The best placement depended on the partition count. Reading early increased register pressure on some unsplit tiles.
* **Group scale layout (s).** Variants 6 and 7 read two or four K16 scale bytes together from LDS. Variants 8–10 publish pairs before the decoded words with read widths 1, 2 and 4. Variants 11–13 publish after the words with read widths 4, 1 and 2. None lowered median latency across eight projections.
* **Combinations (t).** Variant 14 combined 0 with 6. Variant 16 combined 4 with 6. The latter won all seven split comparisons at M=64 on 0.5.5 and lost all seven on 0.4.1. Variants 18, 19, 21, 22 and 23 omitted the final LDS barrier where no workgroup reduction followed, using the original reads or variants 0, 4, 3 and 6 respectively. The barrier stayed because omitting it cost more than 5% on a long reduction.
* **Paired output stores (p).** Variants 24–27 exchanged two BF16 values with the adjacent lane before writing 32 bits. They used the control's token reads or variants 0, 3 and 2. Two builds of 27 spilled. Every paired store variant had a positive median latency change. These tests used only tiles with no global split because finalization can otherwise diverge across lanes. Variants 28–30 reused token scales across columns with the read patterns of 0, 3 and 2.
* **Batch sizes (b).** Variants 0, 3, 28 and 29 all lost at M=512 and 2048 on each of eight projections. At M=32 neither 0 nor 3 changed the geometric mean by as much as 0.03%. The scalar path stays in place outside striped split-K.
* **Read placement (f, r).** Variants 31–34 moved just the tensor multiplier. The remaining variants moved both the multiplier and token scales using scalar reads (36–38), four-scale reads (40–42) or two-scale reads (44–46). The last three positions of each group run before the last WMMA stage, after it or after the partial is written. Variant 31 runs before the first stage. Series r repeated 37, 41 and 44 at three batch sizes on both cards for 19 rounds. Variant 44 won 64 of 72 comparisons using two-way striped split-K. We kept the original code for four-way splits.
* **Compiler checks (x, z).** Variants 47 and 48 changed the scalar addressing or shared the scale-loading loop across all tiles. The shared loop changed assembly on 24 of the 28 test cases, including unaffected shapes. The final version preserves the scalar read and multiply inside one loop. In z all 28 assembly hashes for variant 50 matched the winning prototype (44) for striped tiles or the original kernel (49) for other tiles. These 140 comparison builds are separate from the search count. The vectors and repeat series record partial-row equality checks and alternating capture order for the deployed kernel.

## Overlapping conversion and WMMA for DeepSeek KV-A in vLLM

The [R9700 comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/overlap.md) covers the BF16 layer at N=576 and K=7168. In the [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-overlap-search.json.gz), 13 denotes FlyDSL 0.5.5 and 41 denotes 0.4.1. All 138 prototype builds with archived ISA metadata passed the spill and scratch checks. The initial screens used three warmups and seven timed rounds. Each graph replayed once per round.

* **Full fusion (f).** One tile repeatedly computes 32 columns with converted rows held in registers. The 12 variants covered 32, 64, 96, 192, 288 or 576 columns with two read policies. The control has index −1. All 72 comparisons lost on the eight-weight rotation. At M=8192 the best option still cost 65% more than separate conversion and WMMA.
* **Cache policy (c).** We varied direction, input and output cache modifiers, and 8, 16 or 32 BF16 inputs per lane. The archive identifies each variant by direction, read modifier and write modifier, with −1 for ordinary loads or stores. Across 90 candidates on eight weights, the largest savings at M=4096 and 8192 were 1.67% and 1.17%.
* **Streams (stream).** Two to eight chunks were tested on a 12-weight rotation. An initial trial released temporary tensors too soon and failed equality checks. We retained the tensors until all chunks had been scheduled and reran the tests. The archive includes only corrected runs. Timing depended on batch size and stream order. In the later full-rotation comparison, two streams helped at M=8192 but lost some M=4096 comparisons.
* **Mixed workgroups (m).** Each projection group has 128 threads. Additional groups convert 56 BF16 values per thread in the next row range. We varied the number of conversion groups interleaved with each projection group from one to 64, with two to four chunks and 10 weights. Two chunks worked best at M=4096. The 36 choices all lost at M=2048.
* **Vector loads (y).** We distributed each lane's 56 values across seven K8 vectors to give neighboring lanes contiguous addresses. Variants 0–5 use ordinary reads with 1, 2, 4, 8, 12 or 14 conversion groups per projection group. Variants 6–11 use the same choices with cache modifier 6. The second option field is the chunk size in sixteenths of M, rounded up to 128 rows. The initial sweep used 10 weights. The match runs compared variants 7, 8 and 9 with both stream orders (−1 and −2) on all 58 weights over 11 rounds. Variant 7 consistently improved both catalog sizes.
* **Split point (bound and prod).** We compared half of M and nine sixteenths of M at 26 batch sizes on 14 weights and nine rounds. The deployed rule rounds half down to 128 rows and uses a minimum of 2304 rows. Both compilers improved at all 30 sampled sizes from M=3840 through 16384 in the full-rotation, 11-round check. The archived prod samples use 0 for the previous layer and 1 for the current implementation.

## Pairing LDS partials for Qwen BA in vLLM

The [R9700 report](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/pairs.md) covers N=96, K=5120. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-pairs-search.json.gz) contains 179 builds with clean resource checks. The suffix 13 denotes FlyDSL 0.5.5 and 41 denotes 0.4.1. In the graph samples, i=−1 is the previous selector. Each screen used one replay per round after three warmups.

* **Addressing and access width.** The n and v screens tested cache modifiers, row-major and tiled layouts, XOR indexing and vectors of one, two or four FP32 values. An incorrect first attempt at handling the 48-column tail failed validation. We fixed the output guard before timing the layout again. These 11-round screens used 16 and 12 weights respectively.
* **Correctness filters.** The a screens used 13 rounds with 24 weights. Six variants missed a guard on the reducing waves and failed output checks. Their ISA metadata remains in the archive with no timings. A separate attempt to change reciprocal compensation failed the signed-zero check on 729,344 bytes in the first exponent batch despite numerical equality.
* **Reduction layout.** The q screens tested 16 variants per compiler using 15 rounds with 32 weights. Variant 8 pairs columns in fragment order, keeps 128 inputs per lane and preserves the existing rounding algorithm. An alternative biased reciprocal passed the conversion test on 0.5.5 with mixed timing results. The t screens compared pairs of rows and columns at 52 batch sizes using 13 rounds and 48 weights. Pairing lost at M=512 and forcing full fusion at M=513 cost over 30%.
* **Fusion boundaries.** The g screens used 15 rounds with 144 weights at 76 batch sizes. Full fusion still lost at M=2561. We selected scalar reduction from M=456 through 512 and paired reduction from M=2688. The s runs used 486 weights per graph and 11 rounds. The selected changes improved all 53 sampled batches on each compiler. At M ≥ 2816 the output matched the previous fused kernel exactly.

## Split-K initialization and partition choices in vLLM

The [R9700 comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/counters.md) starts from the streaming selector. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-counters-search.json.gz) covers 671 candidate builds. Every timed configuration passed the spill and scratch checks.

* **Local reduction.** The first sweep varied wave geometry, direct activation reads and K workers on six M=64 projections. Only 4 of 194 alternatives improved. At N=2048 and K=8192, four local K partitions beat the original global split by 4.6%. A faster global clear more than offset that benefit.
* **Clear placement.** We tested one or four counters per lane at three positions during activation conversion. All six versions improved all 13 original split cases on both compilers. The four-counter version after the BF16 load can cover off-catalog grids with more counters than threads. With that change alone the median of six independent runs favored the new clear for every case on both compilers.
* **Global reduction.** After removing the extra clear, we retested 116 schedules on eight projections at M=48 and M=64. On FlyDSL 0.5.5 only N=5120 and K=2048 benefited from changing to a global split at M=64. Two partitions with four waves along N won all 24 boundary comparisons from 4608 through 5120 columns. At N=4096 and 5376 the same choice lost some trials. The selector keeps those widths unchanged.
* **Workgroup reduction.** At K=5120 two local partitions with four row waves each won 23 of 24 comparisons from 6656 through 7168 columns. The same arrangement lost at N=6144 and 7424. The largest loss inside the selected range was 0.38%. The median savings across the 12 boundary cases per compiler were 3.47% on 0.4.1 and 3.23% on 0.5.5.

## Streaming reads on 64-row tiles in vLLM

The [R9700 report](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/streaming.md) compares the previous selector with streaming activation and weight loads. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-streaming-search.json.gz) includes 833 candidate builds. The ISA checks excluded ten builds with spills or scratch.

* **Keep decoded weights in LDS.** All 60 direct register variants lost on the six test projections. They included packed scale loads, 128-bit reads, half-wave exchanges and duplicated reads. Ten layouts that kept the weights packed in LDS until WMMA also lost all 60 comparisons. Their median penalty was 4.7%.
* **Limit prefetching.** Ten of the 48 longer prefetch schedules failed the resource check. Of the remaining 38, only one improved, by 0.68%. Median latency rose 14.2%.
* **Stream the BF16 input selectively.** We first varied the number of values per thread and how lanes shared the input reads. With thread width held fixed, changing the buffer cache modifier retained the benefit of the striped reads. A prototype single copy for multiple 128-bit vectors failed LLVM lowering. The selected implementation reads each eight-value vector separately and keeps the original contiguous output. All 75 selected boundary cases improved on both compilers. At N=3072 and K=6144 the same strategy regressed by up to 0.72%, so the selector leaves that region unchanged.
* **Test both WMMA operands.** The first sweep tested all 15 alternatives to each existing pair of left and right cache modifiers over 15 projections. The existing left policy stays in place. Extending right modifier 6 to longer reductions improved 112 of 120 comparisons in the second sweep. The eight remaining cases ranged up to 0.71% slower.

## Narrow projection fusion in vLLM

The [R9700 comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/panels.md) tests how much activation conversion can be shared across the columns of a 16-row WMMA block. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-panels-search.json.gz) records 405 candidate builds across the sweeps. ISA checks rejected 31 before timing.

* **Separate conversion.** At M=2048, 4096 and 8192 for N=96 and 576, the best of 100 spill-free standalone WMMA candidates saved at most 1.13% per case. The prepared FP8 core on the 96-column projection at M=8192 took less than a third of the full-layer time.
* **Register pressure.** All ten early 96-column variants holding six tiles at once spilled. Splitting just the LDS writes still left too many accumulators live. All 24 subsequent banded variants passed the ISA screen. Three 32-column passes reuse one converted input with 156–158 VGPRs per lane.
* **Address arithmetic.** Recomputing the scale panel for each 16-column tile slowed down the 16384 × 3072 projection by 1.55% on FlyDSL 0.4.1. Reuse the base panel when the tile fits and compute per-fragment offsets only for the 48-column schedule.
* **Row boundaries.** All 60 sampled BA cases in the selected ranges beat separate conversion on both compilers. At M=257 the 48-column variant cost 30–31% more. At M=513 the 96-column variant cost 49–50% more. At M=2688 fusion lost by 0.5–3.7%. At M=2816 fusion saved 17–19%. We kept conservative cutoffs. An early 48-column prototype wrote part of row 13 twice. We discarded those timings and measured the corrected linear indexing.
* **Short KV-A.** N=256 and N=1280 showed regressions and M=17 lost at N=576. An initial shorter check inside the selected widths had one loss per compiler before the aligned indexing fix. Across all 184 combinations of M=9–16 and N=320–1024 in steps of 32, the longer replay was faster in every case. Geometric mean latency fell 15.3% on 0.4.1 and 14.7% on 0.5.5.

## Alternating K stages in vLLM

The [R9700 comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/striped.md) keeps the existing partition counts. On 64-row tiles with two K partitions, the two workgroups now take turns along K. The selector also drops the Qwen down overrides at M=48 and M=96. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-striped-search.json.gz) includes 518 successful builds across 13 sweeps. Four builds failed the spill checks before timing.

* **Scale storage in LDS.** Converting FP8 scales to FP32 on the producer increased full-layer latency by 1.4–4.2% in geometric mean across 17 projections at M=64. Transposing the scales into 32-bit slots with the original FP8 bits saved 2.1% across 39 comparisons on FlyDSL 0.5.5 and cost 4.2% on 0.4.1. Sharing one word between two scales still lost all 39 follow-ups on 0.4.1. We kept byte storage. The natural FP16 layout triggered an LLVM vector load assertion. The assembler rejected the paired conversion instruction in 32 further builds. Those failures have no timings.
* **Instruction scheduling.** We tested scheduler barriers before WMMA and between K16 steps on eight projections. Four builds with a barrier at every step spilled. None of the ten policies reduced the geometric mean latency on the shapes it completed.
* **Splits and cache policy.** All 38 alternatives to the current global split counts took longer. Their median slowdown was 18.0%. Giving scale loads their own cache policy had no consistent benefit. Changing which output tiles launch together gave little benefit with consecutive K stages.
* **Tile size.** Alternating K stages across four splits at N=2048 and K=8192 lost on both compilers. On 128-row tiles with two splits the results were mixed, including a slowdown on Qwen down at M=128. Those paths keep consecutive stages.

## Short batches and streaming loads in vLLM

The [paired comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/narrow.md) covers the expanded eight-row selector, two workgroups along M for Qwen BA and streaming reads for wider projections. The [sweep archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-narrow-search.json.gz) keeps the rejected alternatives.

* On DeepSeek KV-A at M=5, loading all weight words before the activation reduction increased register pressure. The fastest candidate in this screen used the existing eight-row kernel. We excluded two preliminary variants with spills from timing.
* The fused dot trial moved weight loads across the activation maximum reduction. With the full 486-weight rotation, early reads on Qwen BA helped at M=1 and regressed at M=3–4. We kept the original dot implementation.
* Two eight-row workgroups at M=9–10 were slower than dot on BA. They won from M=11 through 16. On KV-A the extra reads increased time across all tested batches above eight.
* Streaming the weights alone had little effect on the median case. Streaming both weights and scales improved 151 of 152 paired comparisons within the selected range across both compilers. At N=2048, K=8192 the candidate regressed on several short batches and stays disabled.

## Narrow prefill in vLLM

The [prefill study](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/prefill.md) compared smaller row blocks, reversed activation conversion and different buffer load policies. Two 4096-row blocks saved around 1% on Qwen BA at M=8192. Smaller blocks generally added latency on BA and DeepSeek KV-A. A single reverse pass with eight BF16 values per lane and cache modifier 6 improved all 44 BA comparisons at M=3072–12288. Sharing one conversion across QKVZ and BA remains a separate experiment because only their caller can establish that the projections have identical input requirements.

## Column waves and full-panel fusion in vLLM

The [geometry comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/geometry.md) keeps the original standalone WMMA kernel. A smaller K stage, two unrolled steps and four column waves worked together near 256 workgroups at M=64. At K=2048, one fused workgroup can handle a full 64-column panel for short batches. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-geometry-search.json.gz) includes the following rejected alternatives.

* Direct packed-scale reads bypassed the scale array in LDS. At M=64 the best candidate per projection took 5.1% longer on the median of 17 projections on 0.5.5. Qwen linear QKVZ improved, but the existing WMMA kernel with a different schedule also improved on that projection. With K=5120, switching to 64-element stages reduced LDS from 16896 to 8448 bytes per block.
* Register staging for weights included direct and paired loads with a half-wave exchange. Seven of 240 builds had spills or scratch and were excluded. The best remaining variant per projection lost on seven of eight shapes. Starting workgroups at different K offsets raised median latency by 4.5% at M=64 and 15.1% at M=128, even using the best tested offset count per projection.
* The first multi-block fused prototype wrote past its 16-row tile when a workgroup had extra waves. We excluded those results. After bounding writes by the tile and M, the fastest M=64 variant for N=5120 and K=2048 still took 45% longer. Replicating the weight reads across row blocks outweighed eliminating the activation launch.
* At N=5120, K=3072 the 64-column variant lost in 15 of 16 checks on 0.4.1 and all 16 checks on 0.5.5 for 9–16 tokens. The preceding 32-column path stays in use. At K=2048 a 64-column tile regressed at N=1024, 6400, 7168 and 8192 in the 0.5.5 sweeps.

## Sharing activations across two WMMA tiles in vLLM

In the [full BF16 comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/tiles.md), 32-column blocks recovered the cost of fused conversion at 9–16 tokens for K=3072, 3840 and 4096. At K=5120 and 6144 the best tested two-tile variants were still 11.9% and 9.0% slower on the median case on 0.5.5. Both keep separate conversion. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-tiles-search.json.gz) also covers the activation load trials.

* Prefetching the packed scales before the row maximum reduction won on Llama QKV. Moving the reads after FP8 packing lost the benefit. At K=3840 the 96-value schedule used 128 VGPRs and won more consistently across output widths than the 160-value schedule with 212 VGPRs.
* Interleaving activation reads and writes across a wave or a workgroup improved some isolated converter timings. The full-layer checks at nearby token counts supported two changes to contiguous conversion width. The selector keeps the original indexing.

## Loading FP8 group scales in vLLM

The [paired measurements](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/scales.md) compare the fused WMMA kernel with the same kernel fetching four adjacent scale bytes before the token maximum reduction. This pass used packed scales only in the eight-row path. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-scales-search.json.gz) includes these additional trials.

* In standalone WMMA we tried selecting a byte directly in `v_cvt_f32_fp8` and using paired conversion. The assembler rejected the emitted `v_cvt_pk_f32_fp8_e32` form in 102 builds. A high-half conversion and explicit 64-bit instruction encoding compiled, but 31 of 102 candidates in the paired sweep failed the register or scratch checks. The M=64 medians for the survivors were within 0.5% of the control and some larger tiles slowed down. We kept the original implementation. Two exploratory runs overlapped at the end of the byte-selection sweep. No timing from that overlap was used to select a schedule.
* In the fused kernel, a vector load of weights requires exchanging K8 halves across lanes. On SmolLM2 at M=3–8 the simpler change of fetching scale words alone cut median time by 6.9% on 0.5.5. Adding aligned weight loads and shuffles saved 6.3% with 208 VGPRs versus 173.
* On 0.4.1 the eight-row K=2048 trial regressed in 31 of 35 comparisons. The 16-row version with packed scales also lost 15 of 21. We kept the original 16-row K=2048 schedule. For longer K, extending the 16-column fused kernel to 9–16 tokens lost on the median of every tested projection on 0.5.5.

## WMMA tiles for medium batches in vLLM

The [paired comparison](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/retile.md) keeps two changes to existing schedules. We shortened the workgroup reduction for DeepSeek KV-A and assigned four waves to rows on selected QKV widths.

* At M=128, N=96, K=5120, ten waves with a 32-row register tile reduced latency by 6.3% on one R9700 with FlyDSL 0.4.1. The same inputs on the other card took 3.7% longer. Both compilers showed this reversal. We kept the previous tile.
* At N=96 and 576 the 64-row, eight-wave register tile with K128 spilled two VGPRs under 0.4.1. Of 126 deeper or wider LDS variants under 0.5.5, 23 failed the spill or scratch checks. None entered the timing pool.
* Four row waves helped N=5120, K=2048. Extending that choice to N=7168, K=5120 regressed on 0.4.1. Wider activation copies, unpacked scales in LDS, 16-byte decoded weight stores and earlier epilogue scale loads did not show enough consistent benefit to change the kernel.

## Small-batch activation conversion in vLLM

We tried prefetching the first 16 columns of weights and scales during BF16 conversion, then loading aligned 16-byte chunks and exchanging values across the wave. At M=8, N=5120 and K=6144 the best prefetch trial took 37.86 µs versus 33.71 µs for the previous selector. The best aligned load took 36.67 µs versus 33.80 µs. Eight candidates with spills or scratch were excluded across both sweeps.

The next experiments shared conversion of each active row between four lanes. This helped both attention projections. Trying to store only four accumulator entries per lane in LDS produced non-finite results. The selected kernel preserves all eight entries and writes only the valid output rows. See the [paired timings and ISA checks](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/eight.md).

## LDS tuning

The [lesson 08 sweep](lds-tuning/README.md) compares padding, stage-local XOR and paired producer lanes against lesson 07. It includes both projection shapes through M=8196, the fixed-tile controls, the retuned presets and the limits of the gfx1201 bank counters.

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

## KV-A conversion and prefill boundaries in vLLM

The [KV-A report](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/kv-reads.md) uses a fresh comparison after selection. The [search archive](../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/results/gfx1201-vllm-kv-reads-search.json.gz) keeps the exploratory graph timings and build checks. Series ending in 13 used FlyDSL 0.5.5 and 41 used 0.4.1. The control has ID −1 where the records use an option number. Times are microseconds per layer.

* **Converting several rows in one workgroup (a).** The original grid assigns one row to the entire group. IDs divided by three and rounded down choose the whole group, 128, 64 or 32 lanes per row. The remainder chooses a scalar maximum, packed maximum, or packed maximum with split reciprocal. One of 33 builds used scratch and was excluded. At M=8192, sharing a group across rows cost at least 6% on both cards. We kept the mixed kernel unchanged.
* **First conversion (b, c, e).** In b, each group of eight IDs selects 8, 16 or 32 BF16 values per lane. The low three bits select a split reciprocal, reverse order and streaming reads. In c, ID 1 uses the original reduction with 16 values and streaming reads. ID 2 uses eight. IDs 3–5 repeat the three policies with packed maxima, reverse order and split reciprocal. Streaming a 768-row first chunk lost about 2% at M=2048. Series e tested 1,280 rows and above on full rotations. Larger chunks consistently benefited.
* **Qwen BA at N=96, K=5120 (d, f).** At M ≥ 2688 we tried three 32-column passes and two 48-column passes with ordinary or streaming activation loads and several weight cache policies. The packed maximum reduced register use to 94–96 VGPRs on three-pass variants. The fastest average of the 18 variants still cost 1.14% more across both cards. The 40 smaller-batch builds varied cache policies on 16-, 32-, 48- and 96-column grids. None justified changing the BA selector.
* **Overlap and grid boundaries (g–j).** Series g compared different chunk sizes with streaming enabled on long initial conversions. An empty list means a single conversion followed by WMMA. Series h and j tested standalone streaming with the full rotation through M=2048. The crossover moved from 1696 to 1793. Series i tested 1152 initial rows at M=2177–2304, 1280 at M=2817–2944 and 1536 in longer grids that had started with 768. We dropped the last change after losses across partial grids.
* **Load width and repeats (k–m).** In k, signed widths distinguish streaming (positive) from ordinary reads (negative). At 224–288 tokens the 32-value ordinary read regressed on six of eight sizes on 0.5.5 in the full rotation (l). We retained 16 values there. At M=1024 the 32-value read won 13 of 16 full-rotation comparisons. Series m tested streaming on the 1024-row first chunk at 18 sizes. It improved the median on both compilers at all 18.
