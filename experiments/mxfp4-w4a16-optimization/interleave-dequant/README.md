# Archived · Interleave MXFP4 decode and WMMA

The fused matmul prefetches packed words for the next K stage while the current BF16 tile is in LDS. Those packed words and scales can be decoded independently of the current WMMA accumulator. This lesson schedules that work between current-stage K steps and measures the effect on the tuned Qwen tiles. [Fused B staging](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/README.md) · [Tile tuning](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-tune-matmul/README.md) · [AMD WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/)

## Follow lane 0 from stage 0 to stage 1

Use `(M,N,K) = (33,65,96)` with BF16 `A[33,96]`, packed `b_packed[65,48]`, and E8M0 `b_scales[65,3]`. The `32×64×32` tile uses four wave32s along N, one wave group, and one K split. The launch has four workgroups with 128 threads each. Follow the first workgroup, where stage 0 uses K=0–31 and stage 1 uses K=32–63.

![Lane 0 decodes two next-stage words in registers between current WMMA steps, then writes them to LDS after the reader barrier.](decode-between-wmma.svg)

1. **Prefetch the next words.** Each lane owns `64 × 32 / (8 × 128) = 2` eight-weight words. For slot `s`, lane `l` owns word `s * 128 + l` in the staging tile. Four words fit in each channel row, so lane 0 owns word 0 for channel 0 and word 128 for channel 32. In stage 1 both words cover K=32–39. Their first packed byte is at column 16, and their scale is at column 1.
2. **Decode between K steps.** WMMA reads K=0–15 from the current LDS tile. Lane 0 decodes next slot 0 into private registers. WMMA then reads K=16–31, and the lane decodes next slot 1. Both slots contain packed bytes `0x22` and scale byte 128, so every decoded BF16 value in them is 2.0.
3. **Publish and consume.** After all current LDS readers finish, each lane stores its decoded words into the shared B tile. The publication barrier orders those stores before the next WMMA step. The initial stage decodes during publication, and the last stage drains the final WMMA steps.

The fixture selects K=0 and K=32 in every row, also selects K=48 in rows 16–32, and selects K=64 in row 32. Channel 0 has stage scales 0.5, 2, and 4. The reference therefore gives `C[0,0] = 2.5`, `C[16,0] = 4.5`, and `C[32,0] = 8.5`.

## Divide the next-stage words among WMMA steps

For step `i`, the fused kernel decodes slots in the half-open interval `[word_boundaries[i], word_boundaries[i+1])`. Integer division distributes `words_per_lane` over the `stage_k // 16` steps. `(0, 1, 2)` assigns one word to each of two steps. `(0, 0, 1)` gives step 0 an empty interval and assigns the only word to step 1.

The fused loop uses the boundaries as compile-time values. Each BF16 register destination is indexed by its position within the eight-weight word and by its lane-local slot. [Fused kernel](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/solution.py)

```python
# After fx.gemm for this current-stage K step.
first_slot = DECODE_WORD_BOUNDARIES[inner_k]
stop_slot = DECODE_WORD_BOUNDARIES[inner_k + 1]
for slot in fx.range_constexpr(first_slot, stop_slot):
    values = decode_b_slot(slot)
    for value_id in fx.range_constexpr(8):
        b_decoded_staging[(value_id, slot)] = values[value_id]
```

The interleaved launcher puts a compiler scheduling fence on each side of a nonempty decode interval that precedes another WMMA step. Its `0x94` mask lets scalar ALU, vector-memory, and LDS instructions cross. The reader and publication barriers handle workgroup synchronization. [LLVM AMDGPU scheduling intrinsics](https://llvm.org/docs/AMDGPUUsage.html#llvm-ir-intrinsics)

## Compare compiled schedules and timings

The benchmark holds geometry, cache modifiers, and split-K fixed within each comparison. It starts from the original Quark packed weights and scales, uses the same BF16 activations, and times through BF16 output. The baseline decodes during LDS publication. Two register-staged controls decode the whole next stage after the first or last WMMA step. The interleaved variants split the same words across the steps, with and without scheduling fences. [Benchmark script](../benchmark_interleaved_dequant.py)

For both M=512 projections at `256×128×32`, the emitted steady-state loop groups 32 `v_wmma_f32_16x16x16_bf16` sites before 16 `v_ldexp_f32` sites in both the baseline and unfenced variants. The fence gives 16 WMMA, 8 scale, 16 WMMA, and 8 scale sites in that order. Reported VGPR use goes from 191 to 215 per lane. Each uses 28 KiB LDS and zero scratch. The ISA establishes instruction order, and the GPU events measure end-to-end GEMM latency.

These medians use the original Quark down `(N,K) = (5120,17408)` and merged gate/up `(34816,5120)` weights on Radeon 8060S (`gfx1151`). Two activation seeds each use seven shuffled batches of warmed graph replays. The checker validates the full BF16 output against an FP32 reference, then replays with the weight signs flipped and restored. [Raw samples, schedule controls, and ISA counts](../results/interleaved-dequant-gfx1151.json)

| Projection | M | K stage | Publication ms | Unfenced interleave ms | Fenced interleave ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 16 | 64 | 0.436 | 0.434 | 0.439 |
| Down | 128 | 32 | 0.809 | 0.829 | 0.936 |
| Down | 512 | 32 | 2.983 | 2.973 | 3.099 |
| Down | 512 | 64 | 3.164 | 3.223 | 3.863 |
| Gate/up | 16 | 64 | 0.900 | 0.900 | 0.922 |
| Gate/up | 128 | 64 | 1.750 | 2.166 | 1.907 |
| Gate/up | 512 | 32 | 6.299 | 6.350 | **6.042** |
| Gate/up | 512 | 64 | 6.575 | 6.661 | 7.687 |

In the four-seed M=512 K32 confirmation, fenced gate/up went from 6.278 to 6.039 ms and won all 28 paired batches. Its paired latency reduction was 3.9–5.2% across the seed medians. Fenced down went from 3.024 to 3.114 ms and took longer in 27 of 28 batches. At K64, the extra scheduling constraints raised M=512 latency on both projections.

The follow-up tunes each schedule independently across six M sizes for both projections and checks matched ROCprofiler counters. [Full tuning and profiler tables](../results/interleaved-retune-gfx1151.md)

To repeat the sweep, use the checkpoint byte dumps from the tuning lesson.

```bash
experiment=experiments/mxfp4-w4a16-optimization
pixi run python "$experiment/benchmark_interleaved_dequant.py" \
  --weights /tmp/qwen38-quark-weights --output /tmp/mxfp4-interleave.json
pixi run python "$experiment/benchmark_interleaved_dequant.py" \
  --weights /tmp/qwen38-quark-weights --output /tmp/mxfp4-interleave-confirmation.json \
  --m 512 --stage-k 32 --schedule publish --schedule fenced_interleave \
  --seeds 7421 7422 7423 7424
```

To inspect one variant, set `FLYDSL_DUMP_IR=1` and `FLYDSL_DUMP_DIR` and add `--projection mlp_gate_up --m 512 --stage-k 32 --schedule fenced_interleave --seeds 7421`. Read the steady-state loop in `22_final_isa.s`, then repeat with `--schedule publish` or `--schedule interleave` in a separate dump directory.

## Practice

Fill in the two assignments that build the schedule. The fused launcher, fences, and reference checker are supplied. [Practice](practice.py) · [Worked solution](solution.py)

1. Set `words_per_lane` to the number of eight-weight words in the B stage divided by `config.compute_threads`. Use the group tile's N and K sizes.
2. Set `word_boundaries` to a tuple of `wmma_steps + 1` offsets. For boundary `i`, multiply `i` by `words_per_lane` and divide by `wmma_steps` with `//`.

The checker verifies the two-word and one-word schedules. It also runs both decode schedules on the full `33×65×96` fixture, checks every BF16 output, and verifies an output guard. Expect `C[0,0] = 2.5` and `C[32,0] = 8.5`.

```bash
mxfp4=experiments/mxfp4-w4a16-optimization/interleave-dequant
pixi run python "$mxfp4/practice.py"
pixi run python "$mxfp4/solution.py"
```

## Revision question

What would happen if lane 0 stored the decoded next slot 0 into the current B tile immediately after the first WMMA step?

<details><summary>Answer</summary>

Another wave could still be reading the current tile. An early store would allow that wave to consume stage 1 weights in a stage 0 calculation. Holding the values in private registers lets all waves finish with stage 0 before they reuse the shared tile.

</details>

[MXFP4 W4A16](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/README.md) · [Experiment archive](../README.md)
