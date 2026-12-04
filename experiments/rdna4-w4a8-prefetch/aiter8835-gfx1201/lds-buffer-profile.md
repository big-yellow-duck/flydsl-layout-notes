# LDS buffering on the R9700

Lesson 13 ships one and two LDS slots. The initial folded R9700 selector used two for GDN B/A at M=1024 and M=4096. A third slot with B prefetched two tiles ahead improved evicted latency at M=4096, but gave little consistent improvement across both cache conditions and both boards. [Current per-shape selector](../lesson13-gfx1201/README.md) · [Lesson source](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/13-double-buffered-lds/solution.py) · [Measurements and per-dispatch trace summaries](lds-buffer-profile.json.gz)

## Matched kernel timings

Both Radeon AI PRO R9700s used the same checkpoint bytes, FP8 activations, BF16 output and PR 1374 revision. The lesson tile is 64×32×256, four waves along M, direct A, vector-loaded B in fragment LDS, K unroll 2, traversal group 4 and one K split. Each cell shows hot / evicted latency in µs, using the median of four run medians from two physical GPUs and two activation seeds. Each run had 51 interleaved rounds, changed-input graph replays and a full-output FP32 reference check. Weight repacking, compilation and the 256 MiB eviction read are outside the timed forward.

| (M, N, K) | One slot | Two slots | Three slots, two-ahead B | Selected FlyDSL PR |
| --- | ---: | ---: | ---: | ---: |
| (1024, 96, 5120) | 13.42 / 17.34 | **13.14 / 15.74** | 13.18 / 16.00 | 13.51 / 16.96 |
| (4096, 96, 5120) | 35.54 / 51.46 | **33.65** / 49.64 | 33.91 / **48.50** | 30.59 / 50.12 |

Two slots beat one on every board/seed pair in both regimes. At M=1024 the evicted reduction ranged from 8.6% to 9.4%. At M=4096 it ranged from 3.3% to 4.0%. The PR still leads hot at M=4096. A separate public-launcher run with a third seed compared the promoted schedules with the archived lesson 12 configs, including their original tile and split-K choices. Balanced latency fell from 19.62 to 14.20 µs and from 42.26 to 40.17 µs respectively.

The three-slot prototype primes B0 and B1, then fetches B(t+2) and A(t+1) before computing tile t. It publishes B into the third slot and drains the last two tiles explicitly. All three schedules load the same compressed checkpoint representation. To check sensitivity to modulo-three bookkeeping we also screened unrolls 3 and 6 for three slots, and 3, 4 and 6 for two slots. On a fresh seed at M=4096, three slots/unroll 3 versus two slots/unroll 4 gave **39.95 vs 40.11 µs** balanced on GPU 0 and **41.17 vs 40.93 µs** on GPU 1. The small difference reversed between boards. At M=1024 the best two-slot result beat three slots/unroll 3 on both boards. [Prototype patch](../lds-three-slot.patch) · [Exact configs](lds-buffer-configs.json)

## Occupancy and barrier costs

These are dispatch-counter medians over seven hot launches on GPU 0 under standard profiling clocks. Occupancy is rocprofv3's measured `OccupancyPercent`, averaged across the dispatch. The active-CU column uses `MeanOccupancyPerActiveCU`. Each workgroup has four waves. M=1024 launches 48 groups and M=4096 launches 192. All six cases recorded zero scratch bytes and zero LDS bank conflicts.

| M | Slots | LDS / group | VGPRs | GPU occupancy | Waves / active CU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1 | 8.5 KiB | 152 | 6.24% | 3.99 |
| 1024 | 2 | 17 KiB | 216 | 6.00% | 3.84 |
| 1024 | 3 | 25.5 KiB | 248 | 6.07% | 3.88 |
| 4096 | 1 | 8.5 KiB | 152 | 29.46% | 19.43 |
| 4096 | 2 | 17 KiB | 216 | 29.29% | 19.33 |
| 4096 | 3 | 25.5 KiB | 248 | 16.66% | 10.72 |

The larger grid exposes the residency cost of three slots. As a control on GPU 1, reserving space for a third slot while executing the two-slot schedule also produced 248 VGPRs and about 17% occupancy at M=4096. The compiler changed register allocation along with the LDS reservation, so the measurement cannot partition the occupancy loss between the two resources. The true two-ahead variant at unroll 3 also measured about 17%.

### Prefetch and synchronization time

Advanced Thread Trace sampled SIMD 0 at target CU 0 in two shader engines. Each row is a median over five tagged hot dispatches. Within a dispatch, instruction cycles and hits are summed over traced waves and divided by the number of completed waves. The sample typically contained 3–4 waves at M=1024 and 11–12 at M=4096. These are **cycles per traced wave across the full K loop**. They cannot be added to obtain end-to-end GPU latency because waves and operations overlap.

| M | Slots | Buffer-load instruction cycles | Load-counter wait cycles | LDS-only wait cycles | Barrier waits / wave | Barrier-wait cycles |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1 | 405 | 30,835 | 2,566 | 40 | 2,686 |
| 1024 | 2 | 666 | 28,306 | 2,606 | 21 | 1,899 |
| 1024 | 3 | 604 | 28,216 | 1,586 | 21 | 2,394 |
| 4096 | 1 | 3,502 | 45,260 | 3,185 | 40 | 15,720 |
| 4096 | 2 | 8,393 | 53,540 | 4,221 | 21 | 14,210 |
| 4096 | 3 | 754 | 53,180 | 1,717 | 21 | 5,053 |

Buffer-load cycles cover all `buffer_load_*` instructions, including activation, packed-weight, scale and epilogue loads. Asynchronous loads can be in flight while WMMA runs. The load-counter column measures exposed time in `s_wait_loadcnt*`, including combined load/LDS waits. LDS-only measures `s_wait_dscnt`. Barrier-wait cycles use the full ATT latency of `s_barrier_wait`, which captures time at the barrier even when the hardware pipe could issue the instruction immediately. ATT’s separate issue-stall column is preserved in the raw summaries. Individual A/B memory round-trip times cannot be isolated from these instructions. [ROCm instruction-timing definitions](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-10.2.0/how-to/using-thread-trace.html)

At M=1024 two slots remove 19 overwrite barriers across the 20 K tiles and reduce both hot load-counter waits and barrier time. At M=4096 the third slot reduces synchronization time substantially, but fewer waves are resident. With evicted weights the load-counter waits fall from **120,491 to 93,913 cycles per wave** going from two to three slots. That is where the deeper prefetch shows its clearest benefit. With hot weights the corresponding counts are almost equal.

## Reproduction

Set `WEIGHTS` to the tuning checkpoint directory and `PR_SRC` to the FlyDSL checkout at `0556505ab5877ba66b794f73bf1a8cbd4f36a1a3`. Run from the repository root. The three-slot option is restricted to the experimental copy.

```bash
exp=experiments/rdna4-w4a8-prefetch
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/13-double-buffered-lds/solution.py
trial=$(mktemp -d)
cp "$lesson" "$trial/solution.py"
patch -d "$trial" -p1 < "$exp/lds-three-slot.patch"
args=(--lesson "$trial/solution.py" --extra "$exp/aiter8835-gfx1201/lds-buffer-configs.json"
      --weights "$WEIGHTS" --flydsl-src "$PR_SRC" --m 1024
      --kernel one one "$lesson" --kernel two two "$lesson")
export HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
pixi run python "$exp/hand_tune_gdn.py" "${args[@]}" --labels pr one two three \
  --rounds 51 --seed 31819 --output "$trial/timings.json"
clock=(python "$exp/with_profiling_clocks.py" /dev/dri/renderD128)
profile=(pixi run rocprofv3 --selected-regions --kernel-rename --marker-trace -f csv)
runner=(python "$exp/hand_tune_gdn.py" "${args[@]}" --labels one two three --profile)
"${clock[@]}" "${profile[@]}" -d "$trial/pmc" --pmc 'OccupancyPercent MeanOccupancyPerCU MeanOccupancyPerActiveCU SQ_WAVES_sum' \
  --pmc 'WAVE_DEP_WAIT WAVE_ISSUE_WAIT' --pmc 'SQ_INST_CYCLES_VMEM SQ_WAVE_CYCLES' \
  --pmc 'MemUnitBusy SQC_LDS_BANK_CONFLICT FetchSize' -- "${runner[@]}" --rounds 7
"${clock[@]}" "${profile[@]}" -d "$trial/att" --att --att-gpu-index 0 --att-target-cu 0 \
  --att-simd-select 0 --att-shader-engine-mask 3 --att-library-path "$ROCM_PATH/lib" \
  -- "${runner[@]}" --rounds 5
```
