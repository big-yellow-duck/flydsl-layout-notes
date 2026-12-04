# One or two LDS slots for repacked MXFP4 on gfx1151

Both paths multiply synthetic BF16 activations by layer-zero Qwen3.8-27B Quark MXFP4 projection weights on Radeon 8060S (`gfx1151`, 20 PyTorch multiprocessors). Down uses `(N,K) = (5120,17408)` and merged gate/up uses `(34816,5120)`. The benchmark verifies the checkpoint byte hashes before preparing weights. The results record FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, and checkpoint revision `93245f7c00f1a8964b66a97c6e02e2fd09080be4`. [Weight layout](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/06-repacked-weights/README.md)

## Method

- **Matched.** Each of the 22 rows reuses lesson 06's measured tile, wave geometry, traversal, split-K, unroll, cache modifiers, A placement and LDS row mode. Lesson 06 and both lesson 07 buffer counts use the same GPU-resident prepared tensors. Two slots fit for 13 rows. The other nine require 108 KiB per workgroup and keep one slot.
- **Retune.** Screen the inherited schedule, K32 and K64 variants of it, and up to three prior lesson 06 finalists. Compare both buffer counts on each legal geometry. Screen on one activation seed and retest the fastest config for each count on three held-out seeds. Retest the two-slot finalist with one slot on the same settings and time the original lesson 06 kernel again.
- **Checkpoint to output.** Repack the same checkpoint weights and scales inside every graph replay, then run the matmul. Compare the original lesson 06 kernel with the two-slot retuned finalist. Both paths include preparation.

GPU events inside each warmed CUDA graph time one forward. The retest uses nine shuffled batches of three replays per activation seed. Reported latencies are medians across the three seed medians. Paired changes use the median of within-batch latency ratios for each seed. Qualification requires a latency reduction greater than 1% in every held-out seed against the original lesson 06 and all relevant one-slot controls. Each graph must pass the BF16 reference, sign-flip and scale-change replay checks, and output sentinels. [Matched samples](lds-buffers-matched-gfx1151.json.gz) · [Retune and checkpoint-to-output samples](lds-buffers-retune-gfx1151.json.gz)

## Same launch schedule

Two slots were slower on all three seeds for 12 of the 13 legal fixed-schedule cases. Gate/up at M=32 was near parity. The largest regression was down at M=128. That schedule uses a 128×128×32 tile and grows from 20 to 40 KiB of LDS per workgroup.

| Projection | M | LDS KiB, one → two | Lesson 06 ms | Lesson 07 one ms | Lesson 07 two ms | Paired Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 5 → 10 | 0.237 | 0.236 | 0.294 | +24.3% |
| Down | 16 | 18 → 36 | 0.261 | 0.259 | 0.338 | +31.1% |
| Down | 32 | 12.5 → 25 | 0.298 | 0.297 | 0.351 | +20.2% |
| Down | 64 | 5 → 10 | 0.364 | 0.363 | 0.367 | +1.2% |
| Down | 128 | 20 → 40 | 0.631 | 0.631 | 1.524 | +141.3% |
| Down | 256 | 54 → 108 | 1.106 | 1.101 | Exceeds 64 KiB | — |
| Down | 512 | 54 → 108 | 2.264 | 2.267 | Exceeds 64 KiB | — |
| Down | 513 | 20 → 40 | 3.101 | 3.049 | 6.039 | +96.9% |
| Down | 768 | 30 → 60 | 3.447 | 3.433 | 3.813 | +11.4% |
| Down | 1,024 | 54 → 108 | 4.600 | 4.592 | Exceeds 64 KiB | — |
| Down | 2,048 | 54 → 108 | 8.944 | 8.943 | Exceeds 64 KiB | — |
| Gate/up | 1 | 12 → 24 | 0.413 | 0.412 | 0.523 | +26.0% |
| Gate/up | 16 | 12 → 24 | 0.415 | 0.415 | 0.527 | +26.9% |
| Gate/up | 32 | 9 → 18 | 0.679 | 0.675 | 0.673 | -0.2% |
| Gate/up | 64 | 15 → 30 | 0.680 | 0.679 | 0.842 | +23.5% |
| Gate/up | 128 | 20 → 40 | 1.271 | 1.269 | 1.355 | +6.6% |
| Gate/up | 256 | 54 → 108 | 2.310 | 2.308 | Exceeds 64 KiB | — |
| Gate/up | 512 | 54 → 108 | 4.633 | 4.628 | Exceeds 64 KiB | — |
| Gate/up | 513 | 20 → 40 | 6.166 | 6.185 | 6.214 | +0.6% |
| Gate/up | 768 | 54 → 108 | 6.975 | 6.958 | Exceeds 64 KiB | — |
| Gate/up | 1,024 | 54 → 108 | 9.436 | 9.432 | Exceeds 64 KiB | — |
| Gate/up | 2,048 | 54 → 108 | 19.025 | 18.902 | Exceeds 64 KiB | — |

Paired Δ compares lesson 07 with two slots against lesson 07 with one slot.

## Retune the schedule

The screen measured 146 legal shape/config pairs. No two-slot finalist qualified for a default change. Down M=512 gained the most from a second slot on the same geometry. Its 256×128×32 tile was 25.4% faster with two slots in the paired comparison, and the tuned K64 lesson 06 kernel still took less time.

| Projection | M | Two-slot tile | Lesson 06 ms | Retuned one ms | One on two-slot tile ms | Retuned two ms | Paired Δ on two-slot tile |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Down | 16 | 16×64×32 | 0.263 | 0.242 | 0.241 | 0.237 | -1.3% |
| Down | 512 | 256×128×32 | 2.229 | 2.209 | 3.343 | 2.519 | -25.4% |
| Down | 1,024 | 256×128×32 | 4.578 | 4.568 | 5.477 | 5.138 | -4.7% |
| Gate/up | 1 | 16×256×16 | 0.411 | 0.410 | 0.422 | 0.411 | -2.6% |
| Gate/up | 256 | 256×128×32 | 2.281 | 2.298 | 2.667 | 2.455 | -7.8% |

At down M=16 the 16×64×32 schedule was faster than lesson 06's 16×128×64 baseline even with one slot. Switching to two slots on the retuned schedule reduced latency by 1.3% in the paired median. The three seed-wise reductions were 1.70%, 1.27%, and 0.05%.

When both graphs repack on every replay, the down M=16 medians are 2.025 ms for lesson 06 and 2.017 ms for the retuned two-slot path. At down M=512, those medians are 3.925 and 4.305 ms. The prepared-forward comparison above measures the separate repeated-inference case.

## Reproduce

Run from the repository root. Set `weights` to the directory with `mlp_down.weight.u8`, `mlp_gate_up.weight.u8` and the corresponding `weight_scale.u8` files. [Checkpoint extraction helper](../fetch_qwen38_quark_linears.py)

```bash
worker=experiments/mxfp4-w4a16-optimization/benchmark_lds_buffers.py
pixi run --locked python "$worker" --phase matched --weights "$weights" > /tmp/lds-matched.json
pixi run --locked python "$worker" --phase retune --weights "$weights" > /tmp/lds-retune.json
```
