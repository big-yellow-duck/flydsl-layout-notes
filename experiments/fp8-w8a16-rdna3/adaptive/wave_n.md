# FP8 WMMA wave groups along N

The [experimental dispatcher](grouped.py) uses the same fixed 8 × 512 weight panels for every M. Only the 5120 × 6144 output projection at M = 33–64 gets a different launch. All other shapes keep the [fixed schedules](fixed.md), including the small-M dot kernel.

```python
from grouped import matmul_fp8, prepare_grouped

weights = prepare_grouped(b)  # ordinary E4M3FN bytes
for x in batches:
    y = matmul_fp8(x, weights, scales)
```

Use `rotated=True` during preparation to try the [rotated encoding](rotation.md). Both formats take one byte per padded weight. Matrix shape and encoding determine preparation. Changing M selects a compute schedule without a weight conversion or extra kernel.

**The register schedule won on all 32 output-projection row counts.** With ordinary FP8 bytes it ran 1.314× as fast as the fixed reader and 1.431× as fast as lesson 03 on a Radeon 8060S (gfx1151). The gain also appeared with a single N group. The experiment stays outside the lesson progression because the improvement is specific to a subset of the workload.

The [range run](results/wave-n/out-range.json) checked every integer M from 33 through 64 using fresh seeds. All 32 cases met the win rule against each baseline. The smallest paired speedup over the fixed reader was 1.253×. Rotation improved the direct schedule by a further 1.007× on average, with zero clear wins, so the example keeps the original bytes. The table shows median microseconds per projection.

| M | Lesson 03 | Fixed 8 × 512 | Two groups, plain | Two groups, rotated |
| ---: | ---: | ---: | ---: | ---: |
| 33 | 268.1 | 246.3 | 177.8 | 175.6 |
| 48 | 250.4 | 228.4 | 178.7 | 177.8 |
| 64 | 266.8 | 242.0 | 191.7 | 191.3 |

## How much came from grouping?

Hold the direct WMMA path, N32 per wave, K32 stage and four K splits constant. Compare one group with two at M = 33, 40, 48, 56 and 64. Each cell is the geometric mean of the five paired median speedups. A value above one favors the two-group kernel.

| Projection | Two groups over fixed, plain | Two groups over one, plain | Two groups over one, rotated |
| --- | ---: | ---: | ---: |
| [Output](results/wave-n/out-matched.json) | 1.3197× | 0.9913× | 0.9966× |
| [QKV](results/wave-n/qkv-matched.json) | 0.9242× | 0.9615× | 0.9647× |
| [QKVZ](results/wave-n/qkvz-matched.json) | 1.0173× | 0.9690× | 0.9732× |

Adding the second group never won decisively against the matching one-group kernel. It doubles split reduction storage from 32 to 64 KiB. The two-group example makes the N ownership explicit. A single group remains a good choice when minimizing LDS use.

## Ownership

In the [kernel](adaptive.py), `block_n` is the physical output width. Each group owns `block_n // wave_groups_n` contiguous columns. `waves_m` and `waves_n` arrange cooperating waves inside one group and K partition. The existing `group_m` changes grid traversal. All N groups in a block use the same physical block column for K staggering.

The 64 × 64 register launch has two independent N groups, each computing 64 × 32 with four K partitions. Each of the eight waves owns one group and partition. For each K32 stage it performs two K16 steps. The WMMA tiled copies select A and B rows directly for each lane. Each B copy reads 16 FP8 codes, expands four words into eight BF16 pairs, and feeds the WMMA fragment. The two halves of a wave duplicate input values as required by the gfx11 WMMA layout.

No operand is staged in LDS on this path. The four FP32 partial tiles occupy 64 KiB in total. Each group reads its own partials after a workgroup barrier. Split zero reduces them, applies the FP32 scales and writes the BF16 output. The direct path needs complete K panels. The LDS path retains K-tail guards.

## Other schedules

The [screen and tuning driver](wave_n.py) also compares private A and B panels with a shared A panel. A group with private panels and a single wave per split uses subgroup barriers for panel reuse. Multiple cooperating waves and shared A require workgroup synchronization. The split reduction always synchronizes the block.

The first [output](results/wave-n/out-screen.json), [QKV](results/wave-n/qkv-screen.json) and [QKVZ](results/wave-n/qkvz-screen.json) screens used six rounds. We then varied K width, split count and columns per wave, and tried wider N256 blocks for large M. See the [output](results/wave-n/out-tune.json), [QKV](results/wave-n/qkv-tune.json) and [QKVZ](results/wave-n/qkvz-tune.json) tuning data. The screens guide selection only.

Across the [output](results/wave-n/out-test.json), [QKV](results/wave-n/qkv-test.json) and [QKVZ](results/wave-n/qkvz-test.json) validation runs, the direct two-group N32-per-wave schedule beat plain fixed panels decisively at output M = 48 and 64. At output M = 32 its paired ratio was 0.858×. The other projections did not show a clear win for this schedule.

| Comparison | Cases | Geometric mean of paired speedups | Clear wins |
| --- | ---: | ---: | ---: |
| Two private groups over one, both with subgroup barriers | 18 | 1.0044× | 0 |
| Two register groups over one, N16 per wave | 18 | 0.9463× | 0 |
| Two shared-A groups over one, plain bytes | 31 | 1.0031× | 0 |
| Two shared-A groups over one, rotated bytes | 31 | 1.0063× | 0 |
| Four shared-A groups over one, rotated bytes | 27 | 1.0048× | 0 |

For M = 512, 768, 1024 and 2048, two groups sharing A with rotated bytes averaged 1.0186× against the plain baseline and 1.0137× against the rotated baseline. None of the twelve comparisons against either baseline passed the win rule. The large-M dispatcher stays unchanged.

## Profiler

The [rocprofv3 run](results/wave-n/counters.json) collected four counter sets separately from timing. Values below are medians of three dispatches per counter. Counts cover the whole dispatch. LDS wait counts are hardware events and do not measure elapsed time.

| Projection and M | Schedule | VGPRs | Scratch bytes | LDS KiB | VALU instructions | LDS instructions | LDS wait count |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Output 64 | Plain fixed | 248 | 0 | 56 | 4,698,560 | 1,861,120 | 9,563,659 |
| Output 64 | Plain direct, two groups, N32 | 256 | 0 | 64 | 7,393,920 | 17,920 | 1,635,365 |
| Output 64 | Rotated direct, two groups, N32 | 256 | 0 | 64 | 6,410,880 | 17,920 | 1,689,601 |
| Output 512 | Plain fixed | 256 | 12 | 48 | 11,758,720 | 4,669,440 | 15,080,087 |
| Output 512 | Rotated shared A, two groups | 256 | 16 | 48 | 10,772,480 | 4,669,440 | 14,651,698 |
| Output 512 | Rotated shared A, four groups | 256 | 0 | 48 | 10,813,440 | 5,652,480 | 6,859,760 |

At output M = 64, bypassing operand LDS cut LDS instructions by 99.0% while increasing VALU work. Rotation cut VALU instructions by 13.3% within the two-group direct schedule. The QKV baseline already used A and B efficiently. At M = 64, its TEX load count rose from 287,168 to 1,434,048 with the two-group N32 direct kernel. These counters help explain why the projection matters.

## Reproduce

The [report](wave_n_report.py) recomputes 1,506 directional comparisons from the saved samples against a budget of 1,620. It also checks the LDS allocations for all 82 profiled configurations.

Run from the repository root on gfx11 with the checkpoint available. Run each command separately. Each benchmark reuses three real layers per projection and excludes one-time preparation, allocation and compilation. The validation scripts check FP32 references, output guards, changed weights and changed scales. They take eleven interleaved timing rounds per seed over three seeds. Each speedup divides the control time by the candidate time within a round. A win requires all three seed medians above 1.05× and the corrected lower bound above 1.02×.

```bash
a=experiments/fp8-w8a16-rdna3/adaptive
pixi run --locked python "$a/check_wave_n.py"
pixi run --locked python "$a/wave_n.py" --screen
pixi run --locked python "$a/wave_n.py" --tune
pixi run --locked python "$a/wave_n.py"
pixi run --locked python "$a/wave_n.py" --matched
pixi run --locked python "$a/wave_n_projection.py"
pixi run --locked python "$a/profile_wave_n.py"
pixi run --locked python "$a/wave_n_report.py"
```
