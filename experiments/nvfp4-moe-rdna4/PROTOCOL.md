# RDNA 4 NVFP4 MoE measurement contract

## Scope

Use one gfx1201, the course Pixi lock and the five [RDNA 3 selector workloads](../nvfp4-moe-selector/README.md). Reuse the exact draw order and seeds. Each model has 14 token counts, powers of two from 1 to 8192. The tuning and selector tables are local to RDNA 4. Do not time other jobs on this GPU concurrently.

Start with resident BF16 tokens, two packed checkpoint projections, E4M3FN block scale bytes, FP32 expert factors, router IDs and coefficients. The endpoint is a reduced BF16 hidden state. Include all activation quantization, weight layout work, scheduling, both projections, gate nonlinearity, route weighting and reduction. No prepacked weight cache. Keep allocation, compilation, graph capture, fixture generation, checking and router scoring outside graph timings. Rotate checkpoint addresses over at least 64 MiB of active weights and scales per graph, including at M=1. Use identical addresses for the two sides of a comparison. For an eager-only predecessor, measure both sides eagerly to completion.

## Which cases qualify a lesson?

* The expanded-weight teaching exercise uses small examples. Extend the first projection through activation and down to give the predecessors and candidates the same final output. Cover all three activations, repeated and invalid routes, zero rows and partial tiles.
* The common packed path must work across the grid. Check both extremes and a mixed batch for each geometry against the expanded layer. Run the complete 70-case sweep against the common packed path for dispatch.
* Tiny decode covers M = 1, 2, 4, 8, 16 on each model. Batched decode covers 32, 64, 128. Prefill covers 256, 512, 1024, 2048, 4096, 8192. Branches share the last common lesson as predecessor. Candidate experiments can target more specific row counts but may not erase a losing case from an existing comparison.
* Integrating winners in a selector is a routing decision. Count a reused implementation as unchanged. Do not claim a speedup for an identity dispatch. Verify actual automatic dispatch against the pinned choice.
* Compare the same precision and inputs in repeated interleaved measurements with alternating order. Require a lower median, positive median paired saving and a strict majority of wins on **each** declared case. Rerun noisy results with more samples. Preserve trials even if a kernel fails promotion. A faster average cannot rescue a regression.
* Use an independent direct PyTorch calculation with exactly the same dynamic FP8 activation boundaries and BF16 intermediate rounding. Verify graph replay with changed route counts, invalid IDs and reused scratch. Reject nonfinite outputs.

## Limits

As in the RDNA 3 study, count 6 × M × top-k × H × I useful FLOPs, and ideal bytes of 3 × U × H × I × 9/16 + 4 × M × H + 8 × M × top-k + 8 × U for U distinct active experts. Use the fastest sustained streaming median and the fastest dense FP8 matmul median for WMMA or register dot4 median for dots, all on this GPU. The larger of memory time and compute time divided by observed time gives the roof fraction. Report the 85% and 95% cutoffs per case. Also show a separate WMMA compute control with K16 decode and scaling included. Keep the unadjusted dense reference visible even when the additional work makes it unattainable.

## Selection and confirmation

The initial screens rotate at least 64 MiB. The packed predecessor tuning, whole-grid ranking and final paired runs rotate **at least 256 MiB of active checkpoint bytes** per graph. This reduces cache sensitivity on the shortest calls. The calibrated constants are the maximum sustained medians from the two independent calibration passes. Keep both calibration files.

An isolated projection timing can nominate a layout. It cannot qualify it. In particular, a standalone down screen uses substitute inputs and some split-K candidates consume permuted activation groups. Retest those layouts using actual gate/up, the required activation order, the full route coefficients and the complete layer reference.

The first standalone sweep serves as the incumbent. Retest the strongest challengers with it on identical inputs. Evaluate the direct and batched specialists in their respective domains and the integrated selector over the union. Favor the incumbent on a tie or a split decision. Compare the final standalone source against both the fixed and tuned lesson 04 again. If a preset is shared by the specialist and selector, require bitwise agreement on the matched draw. Check automatic dispatch against its pinned preset in all 70 cases.

Recorded Qwen4 routes are a separate check of schedule interpolation and real routing skew. Keep them out of the uniform 70-case scorecard. The NPZ files supply only IDs and coefficients. The checkpoint and BF16 activations are synthetic, as in the RDNA 3 comparison.

## Repeat the selected table on the other card

GPU 1 sets the final ranking. After the independent searches on GPU 0, repeat the calibration and the lesson 04 tuning on GPU 0. Freeze the source and presets from the GPU 1 selection before comparing them with those local baselines on GPU 0. Use the same 70 draws, 256 MiB minimum rotation, 40 rounds and 9,400 µs target per graph as on GPU 1. Verify automatic dispatch, the pinned choice, the specialist and changed routing again. Use each card's own controls to compute its roof percentages, and keep the paired samples separate. This checks how the same dispatch performs on another unit of the same GPU model.
