# Exploring NVFP4 MoE layouts on gfx1201

Start with [the preset tuner](../TUNING.md#rerank-a-model-on-the-current-card) for an existing layer. This directory contains the broader experiments that led to the presets. Some schedules were slower. Some failed correctness checks. The [inventory](../search.csv) includes those trials so that an apparent projection win can be traced through its full-layer comparison.

## Follow one experiment

The `ahead` experiment asked whether the wave should request the next weight panel earlier. [ahead.py](../ahead.py) varies the lead distance, masking and the output code. [advanced.py](../advanced.py) screens the compiled projections. [The layer driver](../extensions.py) combines them with the current best gate/up or down tile. [explore.py](../explore.py) tests combinations and [confirm.py](../confirm.py) repeats the comparison against the previous table. Only the last of those measurements can change a preset.

An example from the original confirmation is Inkling at M = 256. The challenger won 40 of 40 rounds, with median paired savings of 0.73%. At M = 1,024 the Inkling incumbent survived. Applying the change to the full model would have lost that distinction.

Run these commands from the notes repository root in Bash. They extract the saved kernels and measurements, then test the two Inkling cases in a new directory. Run the GPU steps sequentially on the idle card. Keep the archived kernel and its compiler metadata together.

```bash
export ROCR_VISIBLE_DEVICES=1 FLYDSL_GPU_ARCH=gfx1201 OMP_NUM_THREADS=4
p=experiments/nvfp4-moe-rdna4
export PYTHONPATH="$PWD/$p:$PWD/$p/search${PYTHONPATH:+:$PYTHONPATH}"
out=$(mktemp -d)
pixi run --frozen python "$p/records.py" "$out/archive"
raw=$out/archive/results
src=$out/archive/prototypes/ahead_all.py
base=$raw/nineteenth.jsonl
cp "$raw/ahead-isa.jsonl" "$out/"
cases=(--models Inkling --ms 256 1024)
pixi run --frozen python "$p/advanced.py" "$src" ahead "$out/ahead.jsonl" \
    "${cases[@]}" --rounds 6 --time-us 2000
pixi run --frozen python "$p/extensions.py" "$src" ahead "$out/layer.jsonl" \
    "${cases[@]}" --stages "$out/ahead.jsonl" --base "$base"
pixi run --frozen python "$p/explore.py" "$src" cross "$out/cross.jsonl" \
    "${cases[@]}" --first "$out/layer.jsonl" --rounds 14 --time-us 6500
pixi run --frozen python "$p/confirm.py" "$src" "$out/test.jsonl" \
    "${cases[@]}" --baseline "$base" --test "$out/layer.jsonl" "$out/cross.jsonl" \
    --rounds 40 --time-us 7900
pixi run --frozen python "$p/history.py" "$out/table.jsonl" "$base" "$out/test.jsonl"
```

Compare `$out/test.jsonl` with `$raw/ahead-final.jsonl`. Inspect the `runs` array, both `changes` entries and the two resulting plans. A null change preserves the incumbent. Unmeasured keys pass through to `table.jsonl`. The public selector has a separate, readable [preset table](../presets.json). Experimental bit fields only have meaning in the source snapshot that produced the measurement.

## Other questions in the search

| Question | Examples |
| --- | --- |
| Where does a direct dot stop winning? | [Direct layouts](../vectorize.py), [grouped alternatives](../mix.py), [crossover](../crossover.py), [transfer between M values](../transfer.py) |
| How can a short expert tile use the available waves? | [Split K](../wavepairs.py), [partial sums](../exchange.py), [output writes](../writes.py) |
| Which shapes fit in registers and workgroup memory? | [Wide panels](../width.py), [tails](../ragged.py), [register pressure](../occupancy.py), [other divisors](../irregular.py) |
| Where should scales be fetched? | [Cache choices](../cache.py), [scale rows in LDS](../scalebank.py), [paired conversion](../scalepair.py), [half-wave exchange](../halves.py), [short first group](../peel.py) |
| Can the next slice overlap arithmetic? | [Pipeline distance](../ahead.py), [late instructions](../delay.py), [instruction grouping](../interleave.py), [multiple streams](../parallel.py) |
| How do the two projections share work? | [Sorted scale and coefficient pairs](../metadata.py), [whole-row conversion](../rowfusion.py), [resident down inputs](../hold.py), [aligned tiles](../aligned.py) |
| Can the reduction save reads or stores? | [Paired stores](../zipped.py), [register transpose](../vector.py), [slot indexing](../join.py), [masked loads](../zero.py) |
| Can an earlier alternative beat the latest combination? | [Revisit previous winners](../reconcile.py), [remove features](../ablate.py), [combine stages](../weave.py) |

## Check the new column count

[Transferring a tile](../peers.py) to another model changes the number of workgroups across the output. On Gemma4, the 704 intermediate channels give 11 groups of 64 channel pairs. A schedule that swaps adjacent groups on odd rows would send group 10 to 11, past the end of the row. A transpose in groups of four would also leave some columns unwritten.

The first transfer sweep stopped with an illegal memory access at M = 2,048 on that geometry. Among its completed trials the [column check](../visit.py) flags all 29 incorrect outputs and clears all 931 correct ones. It requires each row to contain complete groups for the proposed transpose or XOR. When the width fails that check, keep the tile and visit columns in linear order. Apply the same check after splitting down into output windows. The selector also restricts pinned presets to their original expert geometry.

## Choose new pairs of projections

A fast gate/up kernel can be hidden by a slow down kernel. [pairing.py](../pairing.py) uses the full-layer records to find combinations that have yet to run together. It keeps worklist construction and token encoding with gate/up. It keeps route encoding and the final sum with down. Both sides must agree on sorted BF16 intermediate rows.

For each geometry and M, use only comparisons with the same input seed and at least 256 MiB of active checkpoint data. For each candidate, take the median of the per-round differences from the fastest candidate in its sweep. Fit a sweep offset and a cost for each half of the layer by alternating weighted least squares. The offset lets two sweeps run at different clock rates. A penalty shrinks estimates based on very few observations. Skip candidates more than 10% behind the fastest graph when fitting. Try up to 40 previously unseen pairs on the GPU. The estimate can nominate a pair. Only [confirmation on new timings](../confirm.py) can change a preset.

To check the ranking method, hold out the stage combinations and crossover measurements up to the `boundary` table. Exclude all final confirmation runs from fitting and remove combinations already seen in training, including aliases. In 271 of 317 groups with at least three unseen combinations, the top prediction beat the group's median latency. Among 39,165 pairs separated by at least 0.5% of their group's median with distinct predicted times, it ordered 30,720 correctly. These numbers describe rankings within the held-out groups. The [full-layer table](../timings.md) reports speedups against the tuned packed implementation.

After the archive extraction above, reproduce the ranking check on the CPU.

```bash
pixi run --frozen python "$out/archive/prototypes/validate_pairs.py" "$raw/boundary.jsonl"
diff -u "$out/archive/observations/pairing-eval.log" \
    <(pixi run --frozen python "$out/archive/prototypes/validate_pairs.py" "$raw/boundary.jsonl")
```

## Inspect a crossover

The `mid` table beat the tuned packed kernel on every case. Its `mid-branches.jsonl` comparison still failed at Qwen4 M = 256. Lesson 06 using the M = 32 preset took 747.24 µs, while the lesson 07 candidate took 757.65 µs. The candidate lost all 48 rounds. This is why the experiment repeats comparisons against earlier specialists after tuning.

At Qwen4 M = 128, [crossover.py](../crossover.py) found a useful combination. In `crossover-final.jsonl`, the graph went from 742.17 µs to 719.68 µs and won all 64 rounds. The median of the paired savings was 3.01%. Dividing the two medians gives 3.03%. The promotion check uses the paired savings, the two individual medians and the win count.

## Finish a short K panel

The [partial-panel search](../ragged.py) considers BK = 128 or 256 when the down width leaves a remainder. The [lesson example](../../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/07-prefill/README.md#finish-a-short-k-panel) traces all 44 scale bytes in one Gemma4 weight row. The `ragged-final.jsonl` record compares the best complete graphs against the previous `boundary.jsonl` table. Ten of 24 cases improved. The table below shows the four Gemma4 changes from that sweep.

| M | Down tile (BM, BN, BK) | Prior µs | New µs | Median paired saving | Wins |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 16, 128, 256 | 672.85 | 648.00 | 3.68% | 40/40 |
| 128 | 16, 128, 256 | 677.39 | 653.67 | 3.52% | 40/40 |
| 256 | 32, 128, 256 | 729.59 | 699.12 | 4.16% | 40/40 |
| 512 | 48, 128, 128 | 834.58 | 831.95 | 0.28% | 34/40 |

The final [presets](../presets.json) can change after additional searches. Keep the two original tables together when reproducing this comparison.

## Change the pitch of an LDS panel

[pitch.py](../pitch.py) maps each group of eight adjacent K values to its own plane in LDS. The gap between planes changes how the lanes use LDS banks. The [prefill lesson](../../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/07-prefill/README.md#change-which-rows-are-neighbors) traces one address. Of the 30 cases in `pitch-final.jsonl`, only Qwen4 M = 4,096 met the promotion rule. Median latency fell from 2,323.63 µs to 2,310.72 µs with 30 wins in 40 rounds and median paired savings of 0.52%. The gate tile also changed from (128, 64, 64) to (144, 64, 128). The result measures the combined change. Down kept its previous tile.

## Rotate the K loop

[stagger.py](../stagger.py) varies the first complete K panel by column, row descriptor or expert. The [Qwen3 example](../../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/07-prefill/README.md#change-which-k-panel-comes-first) traces a 16-panel loop. In `stagger-final.jsonl`, six of the 30 prompts improved over `pitched.jsonl`. All six replacements rotate gate/up. This comparison can also change the tile, loads and epilogue.

| Geometry | M | Prior µs | New µs | Median paired saving | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 256 | 745.55 | 714.14 | 4.19% | 40/40 |
| Qwen4 | 1,024 | 956.78 | 888.26 | 7.17% | 40/40 |
| Qwen3 | 256 | 577.54 | 547.12 | 5.27% | 40/40 |
| Qwen3 | 512 | 669.21 | 614.27 | 8.05% | 40/40 |
| Qwen3 | 1,024 | 967.51 | 946.52 | 2.12% | 40/40 |
| Qwen3.8 | 2,048 | 2,935.37 | 2,914.30 | 0.66% | 38/40 |

For the [matched comparison](../controls.csv), [rotation_control.py](../rotation_control.py) clears just the starting-panel code on those six new layouts. The second run uses the same store policy, weight loads and tiles on both sides. In `rotation-control.jsonl`, rotation won all 64 rounds of each comparison.

| Geometry | M | Start at K = 0, µs | Cyclic, µs | Median paired saving |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 | 256 | 820.34 | 712.44 | 13.15% |
| Qwen4 | 1,024 | 952.50 | 886.55 | 6.89% |
| Qwen3 | 256 | 667.46 | 546.02 | 18.24% |
| Qwen3 | 512 | 735.39 | 609.07 | 17.14% |
| Qwen3 | 1,024 | 972.90 | 936.70 | 3.86% |
| Qwen3.8 | 2,048 | 2,934.87 | 2,898.36 | 1.23% |

The old graph in the first comparison was already tuned. Clearing a single field in its replacement can leave a much slower starting point, as it did on Qwen3 at M = 512. Use the first table to measure progress and the second to decide whether the new layout benefits from rotation.

## Cache the BF16 intermediate

[store.py](../store.py) varies the hint on a buffer store, the order of rows and how many down columns fit into a window. The `store-layer.jsonl` screen measured 2,899 complete graphs. In `store-final.jsonl`, 31 of 35 cases improved over the `rotated` table. The four other cases kept their original plans. On Gemma4 at M = 512 the median fell from 831.36 µs to 804.09 µs with 40 wins in 40 rounds.

The compiler records in `observations/storeasm.log` show the actual hints for Qwen4 at M = 1,024. Setting code 3 on both projections emitted `buffer_store_b16` with `th:TH_STORE_WB`. The compiled gate/up body contained eight such instructions and the down body contained sixteen. The hint applies to the intermediate BF16 data. The final output, original checkpoint format and arithmetic stay the same.

[store_control.py](../store_control.py) uses the exact same masked stores in both graphs. It changes just their cache hints. For the five cases in `store-control.jsonl`, take the complete graph from `cached.jsonl` and compare it against a copy with both hints cleared.

| Geometry | M | Gate, down codes | Both cleared, µs | Selected, µs | Median paired saving | Wins |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Qwen4 | 1,024 | 3, 3 | 891.85 | 872.84 | 2.06% | 64/64 |
| Qwen3 | 512 | 3, 3 | 615.48 | 602.75 | 2.12% | 61/64 |
| Qwen3.8 | 2,048 | 0, 7 | 2,880.46 | 2,882.58 | −0.05% | 31/64 |
| Inkling | 256 | 3, 3 | 997.04 | 957.03 | 4.03% | 64/64 |
| Gemma4 | 512 | 7, 7 | 829.36 | 800.25 | 3.51% | 64/64 |

The hint alone failed on Qwen3.8. Its earlier full-graph win also changed the windowing. On Inkling, setting only the gate/up hint saved 2.29% and setting only the down hint saved 1.77%. Measure both together before choosing.

## Overlap down with reduction

[parallel.py](../parallel.py) measured 759 complete calls across 30 cases. The confirmation in `parallel-final.jsonl` promoted 11 graphs over `cached.jsonl`. Seven use a single stream. On Qwen3.8 at M = 1,024, two windows on a single stream reduced the median from 2,498.46 µs to 2,438.90 µs with 40/40 wins.

The other four use a second stream. The following comparisons include changes in window width, row order or reduction where those were selected. The [prefill lesson](../../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/07-prefill/README.md#follow-one-down-window) explains the buffer count.

| Geometry | M | Windows | BF16 buffers | Prior µs | New µs | Median paired saving | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 | 4,096 | 5 | 3 | 4,665.92 | 4,621.27 | 0.65% | 32/40 |
| Inkling | 2,048 | 2 | 2 | 2,642.38 | 2,624.05 | 0.56% | 34/40 |
| Gemma4 | 2,048 | 2 | 2 | 2,058.46 | 2,045.91 | 0.55% | 26/40 |
| Gemma4 | 8,192 | 11 | 3 | 7,067.58 | 6,990.14 | 1.03% | 26/40 |

It is also possible to overlap gate/up with the conversion of activated BF16 rows to FP8. [convert.py](../convert.py) partitions the gate output into bands of descriptors. With two buffers, the producer writes band 1 while the consumer reads band 0, then waits for the consumer before overwriting buffer 0. This experiment tried 1,722 choices including the controls on 20 shapes. Nine had a challenger with a lower median in the short screen. In the 40-round confirmation, the incumbent had the lowest median in all 20 cases. See `convert-layer.jsonl` and `convert-final.jsonl` in the archive.

## Change register allocation without changing the arithmetic

The running sum for each output is a sequence of FP32 multiply-adds, one per 16 input channels. [tie.py](../tie.py) groups two, four or eight sums into a vector at different points in the loop. An empty assembly expression with the input tied to the output asks LLVM to allocate the vector in consecutive registers. The assembly itself adds no arithmetic.

In `tie-final.jsonl` eight of 30 proposed graphs beat their predecessors. [binding_control.py](../binding_control.py) then kept those eight layouts and disabled just this grouping. Every pair ran for 64 interleaved rounds. Five passed the full test and both half tests. Here are two contrasting down projections.

| Geometry | M | Placement | Without grouping, µs | With grouping, µs | Wins | Median paired saving |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Qwen4 | 256 | Groups of two at the end of the multiply | 691.55 | 691.90 | 15/64 | −0.05% |
| Qwen4 | 4,096 | Groups of eight at the end of the multiply | 2,321.60 | 2,249.89 | 64/64 | 3.13% |

Read the [matched controls](../controls.csv) to distinguish the effect of the register grouping from other layout changes. The `partition` experiment is another example. Changing the tile and the order of 16-row fragments together saved 0.98% for Inkling at M = 8,192, winning 27 of 40 rounds. In the [second experiment](../fragment_control.py), changing the fragment order alone won 31 of 64 rounds and lost 0.14% by the median of paired savings. The combined result gives no evidence for a benefit from the order alone.

## Separate wave order from the choice of tile

On Gemma4 at M = 8,192, [waves.py](../waves.py) found a gate/up layout that took the full layer from 7,592.69 to 7,172.11 µs. It won 40 out of 40 paired rounds. The new layout reduced BK from 128 to 64, changed how the FP8 panels were stored and read, and reversed the column assignment of the waves. The down and reduction settings stayed the same.

The [wave order control](../wave_control.py) kept the new tile and its matching input conversion. It compared the two possible orders on that tile alone. The original order took 7,031.20 µs. The reversed order took 7,832.19 µs, losing all 64 rounds. The 5.69% improvement observed in the first run applies to the whole change. To estimate the effect of reversing the waves, compare only runs with the same layout and buffer settings.

## Test more than one panel change

In the [crossover search](../corners.py), start with a full layer and change one part at a time. Next combine the best projection choices with several worklists, FP8 conversions and reductions. Keep the baseline in each comparison. At Qwen4 M = 1,024 the first pass checked 906 complete configurations and the second checked 458. At Inkling M = 256 the corresponding counts were 1,240 and 434. These are counts of timed candidates and include repeats.

Qwen3.8 at M = 2,048 added 1,331 trials in the first pass and 580 in the second. Its best confirmed configuration reduced the median from 2,900.05 to 2,855.64 µs, saving 1.48% by paired round. For this geometry, 85% of the measured roof requires 2,674.95 µs or less.

The confirmation on these three cases interleaved the finalists with the `concurrent` table for 128 rounds. In the archive, `corners-qwen4-final.jsonl` records 876.07 → 822.10 µs and `corners-inkling-final.jsonl` records 959.69 → 921.82 µs. Both changes won every round. For Inkling, the standalone then faced the fastest preset from the batched branch in two fresh runs.

| Scratch placement | Earlier lesson 06, µs | Prefill, µs | Wins | Median paired saving |
| --- | ---: | ---: | ---: | ---: |
| Separate | 953.23 | 919.02 | 128/128 | 3.56% |
| Shared matching buffers | 953.20 | 919.14 | 128/128 | 3.59% |

The outputs must pass first. See [the scale check](../TUNING.md#check-the-panel-and-its-scale) for the incorrect standalone version that failed before those measurements. Subsequent sweeps can choose different presets. Read [the final comparisons](../branches.csv) to see what the standalone lessons kept.

## Intermittent failures

The [transition sweep](../transition.py) also tested two ways to avoid work on an inactive row. Both skip the global load. Mode 2 still executes the store to LDS. Mode 3 predicates that store on the row being live.

Of 1,280 complete layers using mode 3, 552 produced NaNs on the matched inputs and received no timing. The other 728 passed this check. Every one of the 3,472 proposals without mode 3 passed. These outcomes in `transition-layer.jsonl` isolate the affected option. They do not establish why the generated code failed. The [tuner](../tune.py) excludes mode 3 from new combinations and the [audit](../audit.py) checks that neither projection uses it in the retained tables.

The first version that kept all down inputs in shared memory could fail on identical replays. An isolated check compared 11 layouts across three repetitions. Fourteen of the 33 calls changed route results. Using a generic workgroup barrier still gave 14 failures. Inserting an explicit `s_wait_dscnt 0` before the barrier cleared all 33 checks. This matters when one workgroup overwrites the same shared panel across multiple groups of output columns.

The archive keeps the three logs under `observations/probeheld*.log`. It also contains `prototypes/hold_initial_all.py`, `prototypes/strict_all.py`, `prototypes/wait_all.py` and the diagnostic `prototypes/probeheld.py`. Only the corrected version proceeds to the full-layer screen. The [replay tests](../skew.py) exercise the final presets with poisoned scratch and changing route counts.

## Inspect a stalled down projection

The first `refit` screen stalled during capture on Qwen3 at M = 256. Two isolated trials timed out. The neighboring controls completed. See `observations/refit-incident.log` and `observations/refit-probe.jsonl` in the archive. The interrupted files retain the 13 complete projection screens before the stall and 9 from a retry stopped to widen the exclusions. Neither contributes a winner.

Both stalled layouts used BM = 64, BN = 128, BK = 64 and a 32 × 32 wave tile. The single-stage loop shortened the number of output rows computed by each wave and skipped loads and shared-memory writes for unused rows. In the first kernel, [the disassembler](../barriers.py) found this sequence.

```asm
s_and_not1_b32 exec_lo, exec_lo, s35
s_cbranch_execz 511
s_wait_dscnt 0x0
s_barrier_signal -1
```

A workgroup barrier needs all its waves to participate, including waves with no useful output. This branch can jump past a signal if its wave has no active lanes. The instruction sequence is a warning sign. Disassembly alone cannot establish which lanes ran. The [projection screen](../advanced.py) excludes the two timed-out configurations and 14 others with the same tile, loop and branch pattern. The `blocked` field records the reason for each exclusion.

In the control, the workgroup still skips global reads for inactive rows and publishes its panel to LDS unconditionally. All 16 control builds lost the branch immediately before the signal. Check this without running any of the suspect kernels using the paths from [the example](#follow-one-experiment).

```bash
for stage in refit hybrid; do
    pixi run --frozen python "$p/barriers.py" \
        "$out/archive/prototypes/${stage}_all.py" \
        "$out/archive/results/$stage-isa.jsonl" "$out/$stage-barriers.jsonl"
done
```

[unmasked.py](../unmasked.py) tests the revised layouts in complete calls. Each trial keeps the existing gate/up and uses either a contiguous down buffer or compatible windows. Regaining a runnable loop is only the first check. The paired timings determine promotion.

## Check the scale and coefficient layout

[fold.py](../fold.py) tests combining the dynamic scale with the route coefficient before down. The ordinary kernel reads a pair of FP32 values for each sorted row. The combined path writes only one value per row. In the first test, the stored scales were correct but the consumer produced NaNs. With the early return in the nested helper, the generated consumer still read pairs. The fix uses an explicit `fx.const_expr` branch and returns the two results after both code paths have assigned them. A combined row supplies a coefficient of one. For the failing Qwen4 tile the disassembly had 16 global 64-bit loads. After the change it had none. The count of global 32-bit loads went from 16 to 32. See the instruction counts in `observations/foldasm.log`.

The archive includes `results/check-rows-initial.jsonl`, `observations/check-rows-initial.log` and the before and after `observations/probefold*.log` files. All 81 cases in `results/check-rows.jsonl` then passed with changed and restored routes. The test includes both activation layouts and combined scale layouts across three expert geometries. A passing layout still has to win a full-layer timing comparison.
