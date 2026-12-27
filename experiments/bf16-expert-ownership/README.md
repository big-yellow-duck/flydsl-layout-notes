# BF16 expert ownership and grouped prefill experiments

These runs on Radeon 8060S (`gfx1151`) helped choose the [short sequence lessons](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/README.md) and [prefill lessons](../../lessons/01-gpu-programming/15-bf16-moe/prefil/README.md). Short screens can reject an idea. Promotion requires a separate comparison against the preceding lesson with a lower median and a strict majority of paired wins on **every** declared case. See the [complete graph comparison and raw runs](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md).

## Workgroup scheduling

[Replay the Qwen4 routing study](08-counted-decode/README.md) to compare live workgroup assignment with ownership 07 and vLLM Triton. Its controls include the [earlier grid stride](08-fused-grid-stride/README.md), a compact list with no staggering and a single-wave worker.

## Live grouping results

In `grouplive` on FlyDSL 0.4.1, each workgroup reads the tile count for its expert. The control uses 128 × 64 × 64 tiles with four row waves and groups up to four row tiles together. For an expert with eight or more row tiles, `hc8g2d1` groups two tiles for gate/up and one for down. The other experts keep the control order.

Three of eight alternatives beat `TritonExperts.apply` on all nine cases. None beat the fixed grouping on every case. The table shows a single setting across the [screen](screening.csv), with median milliseconds per captured graph. The last columns count pairs won by `hc8g2d1`.

| Case | Fixed | Live | Triton | vs fixed | vs Triton |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q1023h` | 2.676 | 2.731 | 3.131 | 1/11 | 11/11 |
| `q2048h` | 5.262 | 5.269 | 5.762 | 5/11 | 11/11 |
| `q4096h` | 10.313 | 10.208 | 10.675 | 10/11 | 11/11 |
| `q6144h` | 15.460 | 15.287 | 15.478 | 10/11 | 10/11 |
| `q6144r` | 21.858 | 21.886 | 22.385 | 5/11 | 11/11 |
| `q6144s` | 24.301 | 24.082 | 25.576 | 10/11 | 11/11 |
| `q8192h` | 20.890 | 20.530 | 20.570 | 10/11 | 7/11 |
| `q8192r` | 26.876 | 26.774 | 27.470 | 7/11 | 11/11 |
| `q8192s` | 28.763 | 28.362 | 29.856 | 9/11 | 11/11 |

The separate [packed-down](06-packed-down/README.md) and [half-height](07-half-height/README.md) screens also remain experimental.

## Scheduling and compiler checks

- [Grid stride over expert tiles](04-grid-stride/README.md) includes the four-workgroup example, a one-block-per-expert control, Qwen4 sweeps, counters and runnable code. The GPU resolves an expert, row tile and column tile from each task ID. No scheduler wave or atomic task counter is needed.
- [Grid stride over fused batches](08-fused-grid-stride/README.md) tests the same assignment rule with both projections inside one workgroup. At 512 skewed tokens this helped. It lost with 384 random tokens. The [medium lesson](../../lessons/01-gpu-programming/15-bf16-moe/prefil/medium/README.md) uses the fused workers for short tiles and assigns larger ones to grouped projections.
- [Repeating the last row](04-repeat-padding/README.md) won twice with FlyDSL 0.4.1 but failed the cross-check with 0.5.5. It remains a separate exercise. Its 16,384-token skewed diagnostic compares both GPU backends and the Torch reference.
- [Split worklist](02-split-worklist/README.md) and [compact grouped index](02-grouped-index/README.md) try to remove idle workgroups on medium prompts. Both lost on at least one compiler.
- [SonicMoE](sonicmoe/README.md) compares AITER's published gfx1151 settings, alternate tiles and a separate constant-weight layout. It also isolates two BF16 rounding differences. The main baseline remains vLLM Triton.
- [All-hot routing](all-hot-triton.json) gives every token the same eight experts. Across 16 sizes this stress test finds losses to vLLM that a standard balanced, skewed and random sweep misses.

## Read the data

- [screening.csv](screening.csv) contains the per-round samples for the completed screens. Compare rows within one `sweep` and `case`. One number in `samples_us` is the synchronized time in microseconds per complete captured replay, averaged over `replays` submissions. Numbers at the same position are paired. Each round shuffles the candidates with a seeded generator. Graph creation, warmup and Torch validation are outside the timing boundary. Every call includes route preparation, both projections, activation, weighting and reduction. `max_abs_error` is relative to the independent BF16-aware Torch computation, with tolerances of 0.008 absolute and 0.018 relative.
- [profile-screening.csv](profile-screening.csv) records dispatches from two separate rocprofv3 probes. `stage` counts launches within one warmed call. `FETCH_SIZE` is in KiB. Waves, LDS instructions and wave cycles are counts. The later [ownership](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/counters.csv) and [prefill](../../lessons/01-gpu-programming/15-bf16-moe/prefil/results/counters-04.csv) profiles repeat each call three times. Only the graph runs supply latency.
- [incomplete.csv](incomplete.csv) keeps the printed medians from interrupted trials. They are excluded from promotion.

`qT` is the Qwen4-35B-A3B expert shape with T tokens. The plain label balances assignments, `s` concentrates most on the same eight experts, `r` selects random top-8 IDs and `h` assigns every token to the same eight experts. `cT` uses the original ownership course's routing and weights. See the [exact fixtures](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#inputs-and-correctness). The controls `04`, `06` and `07` are the numbered ownership lessons. `team`, `clamp` and `ranked` are drafts of 05, 06 and 07. `triton` calls vLLM's BF16 `TritonExperts.apply` in the hot-routing, transfer, grouping and count-guard screens. The earlier screens used `fused_experts`. The files preserve which FlyDSL version ran each screen.

## Sweep the retained kernels

[sweep.py](sweep.py) takes one or more `--variant` arguments. It uses the same input, graph capture, changed-ID checks, timing boundary and paired test as the [comparison tool](../../tools/compare_expert_ownership.py). It compares each alternative with the default separately. The JSON includes raw samples and the variants that beat that default on every requested case. A sweep never changes a lesson or selects a variant based on device-side routing.

From the repository root, run the following commands on an idle GPU.

```bash
pixi run python experiments/bf16-expert-ownership/sweep.py ownership \
  --cases q16 q16s --variant 2,4 --variant 4,8 > /tmp/ownership-sweep.json
pixi run python experiments/bf16-expert-ownership/sweep.py prefil-03 \
  --cases q2048 q2048s --variant 64,64,64,4,4 \
  --variant 64,32,128,4,4/64,64,64,4,4 > /tmp/prefil-sweep.json
pixi run python experiments/bf16-expert-ownership/sweep.py medium \
  --cases q512 q512s q512r --variant 3072 --variant 4096 > /tmp/medium-sweep.json
pixi run python experiments/bf16-expert-ownership/sweep.py prefil \
  --cases q2048 q2048s --variant 64,64,64,4,4 \
  --variant 64,32,128,4,4/64,64,64,4,4 > /tmp/prefil-05-sweep.json
```

Use `prefil` to sweep [05 · Valid routes](../../lessons/01-gpu-programming/15-bf16-moe/prefil/05-valid-routes/README.md). The `prefil-03` and `prefil-04` targets select the corresponding earlier lessons. The saved sweeps identify each source by path and SHA-256.

The [ownership example](ownership-sweep.json) gives waves and stripes for lesson 07. Both variants lost. The [prefill example](prefil-sweep.json) gives M, N, K, row waves and row-tile grouping for lesson 03. A single tile applies to both projections. A second tile after `/` overrides down and must keep the same M. The split schedule won the two 2,048-token cases, by 0.15% and 1.85%. These two cases alone do not establish an improvement across the track. With [the same settings on prefill 04](prefil-04-sweep.json) the split schedule won all 11 skewed pairs and only three balanced pairs.

In the [prefill 05 sweep](prefil-05-sweep.json), the split schedule won 9 of 11 skewed pairs and 5 of 11 balanced pairs. In the [medium sweep](medium-sweep.json) both 3,072 and 4,096 fused workgroups beat the default 4,224 on all three 512-token cases. In an earlier run with the original private kernel name (`workers-before-rename` in [screening.csv](screening.csv)), neither alternative passed all three cases. For 512 balanced tokens the 3,072-worker variant then had the slightly lower median of 9.190 versus 9.192 ms and won only 5 of 11 pairs. We kept the original worker limit.

### Replay with new routing

[check_replays.py](check_replays.py) fills scratch buffers with invalid data, changes the IDs in place and replays each capture on duplicate, empty, mixed and skewed assignments. The checks include offset views, buffer overlap and a guard around the output. For tile dispatch the test also poisons the activation workspace, verifies that only grouped workgroups wrote it and exercises 16-row and 17-row tiles together. The nine lessons and three experiments passed 259 replays and 111 invalid-buffer checks.

```bash
p=experiments/bf16-expert-ownership
pixi run python "$p/check_replays.py" "$p/04-grid-stride/solution.py" "$p/04-repeat-padding/solution.py" "$p/08-fused-grid-stride/solution.py" \
  "$p/02-split-worklist/solution.py" "$p/02-grouped-index/solution.py"
```

## What changed the design

### Every token chooses the same experts

In this stress test all tokens use the same eight distinct IDs. The [usual skewed fixture](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#inputs-and-correctness) spreads one token in five across the rest of the experts. Removing that traffic changes both weight reuse and the number of busy workgroups.

The [retained dispatch](all-hot-triton.json) won **7 of 16** lengths against `TritonExperts.apply`. At 16 tokens it fetched about 49 MiB, close to vLLM. Sixteen workgroups did the matrix products, two eight-row batches per active expert. Splitting the matrix into column tiles exposes more workgroups to the hardware. At 129 tokens, two 64-row tiles and a single-row tail per expert send eight short tails through the fused path. Those tails account for **48 MiB of the 109 MiB** fetched on FlyDSL. At 8,192 tokens the down projection issued 421 million wave instructions versus 157 million on Triton. See the second call in the [counter table](all-hot-counters.csv) and the [worker metadata](all-hot-counters.json).

| Tokens | FlyDSL (ms) | `TritonExperts.apply` (ms) | Triton / FlyDSL | Faster pairs of 21 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1.047 | 1.338 | 1.279× | 21 |
| 16 | 1.067 | 0.850 | 0.797× | 0 |
| 32 | 1.180 | 0.822 | 0.697× | 0 |
| 64 | 1.218 | 0.829 | 0.680× | 0 |
| 128 | 1.418 | 1.305 | 0.921× | 1 |
| 129 | 1.661 | 1.144 | 0.689× | 0 |
| 256 | 0.846 | 1.352 | 1.598× | 21 |
| 512 | 1.667 | 1.967 | 1.180× | 21 |
| 513 | 1.793 | 2.001 | 1.116× | 21 |
| 1,023 | 3.339 | 3.038 | 0.910× | 0 |
| 1,024 | 3.249 | 3.008 | 0.926× | 0 |
| 2,048 | 6.763 | 5.661 | 0.837× | 0 |
| 2,049 | 5.417 | 5.852 | 1.080× | 21 |
| 4,096 | 10.322 | 10.638 | 1.031× | 19 |
| 6,144 | 15.495 | 15.522 | 1.002× | 15 |
| 8,192 | 20.880 | 20.616 | 0.987× | 0 |

To reproduce the stress test in the [comparison environment](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#reproduce), run the following from the repository root. A failed comparison returns a nonzero status after writing the results.

```bash
python tools/compare_expert_ownership.py --track dispatch --triton-experts --rounds 21 \
  --order-seed 42 --cases q8h q16h q32h q64h q128h q129h q256h q512h q513h \
  q1023h q1024h q2048h q2049h q4096h q6144h q8192h > /tmp/all-hot.json
```

### Fix the window before comparing waves

In `win64` the same 64 balanced tokens produced these median milliseconds per graph. The second column uses the original one-wave projection. The other columns assign one wave to gate/up and two to down.

| Routes per window | One wave | Split columns | Split columns and clamp padding |
| ---: | ---: | ---: | ---: |
| 128 | 17.083 | 15.197 | 10.799 |
| 512 | 10.535 | 10.255 | 9.153 |

At 512 routes the two rows of an expert fit in the same window. Sharing weights across those rows explains most of the improvement. The wave split also won with either fixed window. This is why the column lesson discloses the existing window setting and the next lesson teaches clamping separately.

### Switch schedules as the expert fills

In `rankedextra` the two-launch ownership draft took 9.673 ms against Triton's 12.551 at 512 balanced tokens. At 1,024 skewed tokens it lost 17.427 to 15.018 ms. At 2,048 balanced tokens it lost 20.299 to 15.328 ms. The profiler showed repeated weight reads as more batches of 16 selected the same experts. The grouped schedule shares an LDS weight tile among multiple row waves. Its [fixed-tile control](../../lessons/01-gpu-programming/15-bf16-moe/prefil/results/controls.json) varies the row-wave count alone.

### Check all distributions

The [0.4.1](early-041.json) and [0.5.5](early-055.json) checks tested the shorter reduction in prefill 05 on six lengths from 513 to 1,023 with three routing patterns each. It passed 16 of 18 cases against prefill 04 on the first version and 13 of 18 on the second. For example, at 640 skewed tokens prefill 05 took 11.130 ms against 11.118 for 04 and won only 9 of 21 pairs on 0.4.1. The selector keeps 04 throughout this interval. Each run still won all 378 pairs against Triton.

Eight-wide vector loads in the last reduction looked promising at some lengths. In `vectest`, `vec8t64` took 12.101 ms versus 12.083 for `draftB` on 1,024 skewed tokens. In `downmap`, a 128-column, two-row-wave down tile improved 8,192 random tokens from 27.305 to 26.712 ms. It lost on the skewed case and all three 4,096-token cases. Increasing M beyond 128 in `bigrow` lost on all three 8,192-token distributions. A single favorable tile or routing distribution does not justify another lesson.

The [large-prompt counters](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#direct-comparison-with-tritonexpertsapply) suggested reusing the same activation fragment across two down tiles. With `cw02` the 8,192-token random median fell from 26.986 to 26.400 ms in `colreuse`. It also won on FlyDSL 0.5.5 in `col055`, where it lost seven of nine pairs at 4,096 balanced tokens. In `colsmall` widening down to 64 columns with `ctn64k64w4r2` won all nine skewed pairs and lost all nine balanced pairs at 2,048 tokens. Both routes use the same captured graph.

Repeating the last valid row for full K stages still depended on the compiler after sorting the route weights. In `clamp4041`, `cl4smallgate` beat prefill 04 in all eleven cases. In `clamp4055` it lost five. At 1,024 balanced tokens it moved from 10.534 to 10.341 ms on FlyDSL 0.4.1 and from 10.525 to 10.765 ms on 0.5.5. The original guard stays in lesson 04.

The BF16 contribution buffer taught in prefill 02 reduced traffic in the fused kernel as well. At 512 random tokens in `slots041` it lowered the median from 11.144 to 10.934 ms. But the balanced 337-token course case regressed from 29.648 to 31.235 µs. In `slots055` the same case rose from 26.642 to 30.304 µs. That change alone does not qualify as ownership lesson 08.

## Decode the candidate names

The archive preserves measurements of temporary kernels, including designs that did not become runnable lessons. Names below describe the choices made in each sweep. Letters followed by a number encode that setting. For grouped kernels, M is rows, N is output channels and K is the staged reduction width. All matrix tiles are in elements.

| Sweeps | Settings in the labels |
| --- | --- |
| `waves`, `gather`, `cache`, `padlds` | `w` counts column waves. `g1` repeats a valid source row and `g2` also hoists token IDs. `c1` caches routes and weights, `c2` guards the cache fill and `c3` caches IDs. `pad` adds LDS row padding. |
| `size`, `unroll`, `columns` | `r` counts routes per window. `u` and `d` give the gate/up and down loop unroll factors. `stripe` interleaves columns and `cont` divides them into contiguous spans. The two digits give wave counts for the two projections. |
| `coopshort`, `coop64`, `pixicoop`, `win64` | `orig` zero-fills and `fill` clamps padding. In `512x12`, 512 is the route window and 1 and 2 are the wave counts for gate/up and down. `old512` uses lesson 04 at the wider window. |
| `pair`, `both041`, `extended` | Measure the column and clamped-gather drafts on two FlyDSL versions and extend the input sizes. |
| `ballot`, `stripes`, `longwin` | `b` gives the route window, followed by the stripe count after `x`. These pack all matches first. `bconst` unrolls the scan. |
| `compactshort`, `compactlong`, `ranks`, `stripen`, `ranked`, `rankedextra` | `short` and `small` compact only one stripe. `rank` gives window, stripes and rows per batch. `sp` counts stripes and `b` gives rows. The number after `ranked` also counts stripes. `one` assigns work directly by route. |
| `macro`, `winmap`, `bigw` | `m` or `win` gives window × stripes followed by the two wave counts. `win` changes grid traversal. `z` counts windows in units of 1,024 routes, `s` counts stripes, `g` and `d` give wave counts and `o` is the grid-axis order. |
| `foldmap`, `bmscreen` | `f` gives two independent groups of 16-row waves a shared workgroup. `bm` reuses a B fragment across two A tiles. The remaining letters follow `bigw`. |
| `projbase`, `mproj`, `punroll` | `proj` splits packing and projection into separate grids. `pm` and `n` count register tiles in M and N. `w` counts waves, `s` counts stripes, `o` sets grid traversal and `pu` unrolls K stages. |
| `coarse`, `micro` | `cr` gives M followed by `n`, `k`, `p` for prefetch and `g` for row-tile grouping. `cm` adds `w` for row waves and `c` for clamped inputs. |
| `mex`, `medcm`, `halftest` | `j` gives M, then N, K, row waves and grouping. `p` gives LDS padding and `r` reverses wave axes. `h` stores BF16 contributions. |
| `prehoist`, `tiling` | `t1` saves clamped source rows, `t2` guards the save, `t3` saves route IDs and `t4` skips idle compute waves. `t5` and `t6` combine 4 with 1 and 2. `v1`, `v2` and `v3` swizzle A, B or both, with `b` swizzle bits. |
| `drafts`, `axis`, `vectest` | `draft1` is row waves, `draftH` adds BF16 storage, `draftR` saves source rows with FP32 storage and `draftB` combines BF16 storage and saved rows. `x` changes wave layout with `r` column repeats and `o` axis order. `vec` gives reduction load width and `t` threads. |
| `gatemap`, `downmap`, `bigrow` | `gate` and `down` change only the named projection. `long` tries M above 128. Each label gives M, N, K, row waves and grouping. |
| `alignpads`, `guards` | `ld` and `b` give the two LDS row paddings in BF16 elements. `clam` repeats the last valid row on full K stages in the specified projection. `epi` changes output guards, with a full-tile shortcut, arithmetic outside the store guard, or earlier coefficient loads. |
| `repeatrow` | `faboth` repeats a clamped input row in both projections. `faskip` keeps the row guard on large gate/up tiles. `fachoose` repeats only for small gate/up or large down tiles. |
| `barshort`, `barlong` | `bar` limits workgroup barriers to LDS. Suffixes `07`, `raw`, `mix` and `both` refer to ownership 07, prefill 03, `faskip` and `faboth`. |
| `check055`, `raw041`, `raw055`, `metas` | `fa` and `bar` retest padding and barriers. `md` stages down metadata in LDS. `reg` uses registers. `raw` starts from prefill 03 and `mix` from `faskip`. The suffix gives the cached entries and whether loading precedes or follows K. |
| `pack041`, `pack055` | `pack` scatters the coefficient alongside the sorted ID. `coeff` uses a parallel array and `pair` packs the ID with the coefficient. `last` removes the last prefetch-loop barrier. |
| `grids`, `locality` | `gridp` gives the number of workers in the grid stride over prefill 03. `r` sets row grouping to one, `c` traverses by column first and `d` computes a trip count instead of stepping the task ID directly. |
| `jobs` | `jobwave` uses a wave ballot to append batches to a queue. `jobhist` uses histogram, prefix and scatter. Each workgroup runs a complete fused expert batch. The number gives the batch size, `w` gives the waves and `m1` uses all waves for gate/up. |
| `jobgrid`, `middlegrid`, `middlegrid055` | `stride` counts workgroups stepping through histogram jobs of 16 rows each. The fused kernel uses two waves per workgroup. |
| `gridtile`, `gridtilewide` | `gst` gives M, followed by N, K, row waves, grouping and the worker count after `x`. |
| `gridproj` | `gw` gives the gate/up worker count and `d` the down worker count. |
| `sizesort` | `rjob` gives the worker count. `hot` and `cold` order experts by descending or ascending token count. `heavy` and `light` order by descending or ascending task count. `full` and `tail` order by descending or ascending remainder modulo 16. |
| `kunroll` | `sorted4` is prefill 04. `p4u` and `d` give unroll factors of the prefetch loop for gate/up and down. The last incomplete group is peeled. |
| `grid4` | `grid4x` counts workgroups using the grid-stride loop on prefill 04. |
| `midstripes` | `owstripe` sets the number of ownership 07 stripes at 257–512 tokens. The scan window covers 4,096 routes. The larger stripe counts are experimental. |
| `stageorder` | `p4b` stages weights before inputs in gate/up, down or both. `p4kguard` removes the K predicate for complete stages. `p4kfull` also repeats a valid row for padding. |
| `innerslice` | `p4slice` sets the number of consecutive WMMA operations along K in one iteration of a runtime loop over the LDS stage. |
| `colreuse`, `col055` | In `cwGD`, G is the gate/up setting and D is the down setting. 0 is the original wave layout, 1 reverses wave axes, 2 gives a wave two column tiles and 3 does both. |
| `colsmall` | `ctn` gives the down tile width. K, row waves and column repeats follow. Gate/up keeps the lesson 04 layout. |
| `clamp4041`, `clamp4055` | Starting from prefill 04, `cl4gate`, `cl4down` and `cl4both` repeat the last valid row during full K stages of the named projections. `cl4smallgate` applies the change to down and to gate/up when M is at most 64. |
| `jobalignment`, `gaps`, `gap055` | `gap` rounds each expert's fused job count up to a multiple of that many records. `x` gives extra workers beyond the expert count times the alignment. Empty records skip all matrix arithmetic. |
| `spacing`, `aligned041`, `aligned055` | `gp` gives the alignment A. Within a group of A records, slot j resolves batch `(j * s) % A`, where `s` is coprime to A. The grid allows 128 extra workers as in `gap6x128`. `sorted4` uses the grouped prefill schedule on these same medium lengths. |
| `packedjobs`, `packgrid`, `packed055` | `pk` gives batches per worklist record. The grid stride runs over all batch positions, with the same `s` permutation. `w` gives workers. Zero uses the capacity capped at `E * batches + 128`. |
| `slots041`, `slots055`, `stridehalf041`, `stridehalf055` | `slot` gives the named kernel a BF16 contribution buffer. Slot summation stays in FP32. The two `stridehalf` screens use `slot07` as the first control. |
| `validsum041`, `validsum055` | `sum` gives the number of BF16 channels per reduction thread and `t` the thread count. `f1` checks the valid route count once per output to skip ID checks on a full worklist, `f0` always checks each ID. |
| `hybrid` | `hy` gives the largest row count assigned to fused workgroups and `x` the number of task positions per worklist record. The fused grid runs before both grouped projections (`b`), between them (`m`) or after them (`a`). |
| `mixes`, `mixgrid`, `mixes055` | `mx` uses up to 16 rows per fused tile. The number spaces out the eligible task IDs. `g` tests the row count and position together, `f` checks the position first and `k` skips whole workers for aligned grid sizes. `w` overrides the worker limit. `mxc` removes the spare LDS counter. `s1` reads the sorted coefficient and `s0` looks up the original one. |
| `shorter`, `smallmix`, `crossover` | Compare route ranks (`07`), its BF16 scratch variant (`slot07`), medium 01 (`mxc16s1`), prefill 04 (`sorted4`) and prefill 05 (`sum1t128f1`) near the changes of schedule. |
| `compactmix`, `compactlow` and their `055` repeats | `cmix0` stores short tiles in reverse order at the end of the list and reads them back in expert order. `cmix1` reserves a second region in forward order. `cmix2` reads the occupied suffix in increasing address order. `b1` caps the grouped grid by the route count divided by 17. `s` gives the spacing of fused task IDs. |
| `denseindex`, `denseindex055` | `m01` is tile dispatch and `m02` is the experimental split list. `di0` duplicates whole grouped records. `di1` stores one grouped index per record. `s12` changes the fused spacing from 16 to 12. |
| `mixstride`, `mixstride055` | `ms1` strides over all records of medium 01 and skips short tiles. `ms2` strides over the grouped prefix of the split list. `g` and `d` bound worker counts for gate/up and down, in multiples of the number of column tiles. The actual stride is capped by the row-tile capacity times that column count. |
| `hotsmall`, `hotlong`, `transfer`, `biggroup` | `retained` is the shape selector. `p05` and `m01` use their default tiles. `ht` gives prefill 05's M, N, K, row waves and grouping. `hm` applies those settings to medium 01, with `f` giving the maximum fused row count. |
| `hotwave` and `hotwide` | `hw` sets the ownership 07 batch height, `w` sets workgroup waves and `g` sets the waves assigned to gate/up. |
| `flatloads` | Both variants add M−1 rows to the activation buffer. `ltpad` loads down's contiguous tile with a single native copy plan. `ltflat` keeps the original per-row copies but skips the row mask on exact K stages. Only valid rows can contribute to the result. |
| `transposes` and `transpack` | `txgate`, `txdown` and `txboth` exchange the MMA operands for the indicated projections, giving each lane eight channels of one row. `txpack` groups even and odd channels into separate 128-bit stores for down and reverses the permutation in the reduction. `txpair` also exchanges gate/up operands. |
| `livetiles` | `lthalf` executes half-height tiles when at most half of M is live. `ltfull` drops row predicates on full tiles. `ltboth` combines them. The suffix `g`, `d` or `b` specifies gate/up, down or both. |
| `groupsides` and `grouplive` | A 128×64×64 tile and four row waves use independent row grouping for gate/up (`hg` or `g`) and down (`d`). `hc8` changes the grouping only for experts with at least eight row tiles, keeping four otherwise. |
| `packedtiles`, `packedtiles055` | Compare prefill 05 with packed down, half-height tiles after packing and a half-height control without packing. `triton` uses `TritonExperts.apply`. |
| `countguards` | `mt` sends all records to the grouped path when the live worklist is at most that long. `x1` also sends all tiles of multi-tile experts there. `x0` retains the original rule above the threshold. |
| `workers-before-rename`, `medium-before-rename`, `medium-confirm-before-rename`, `medium055-before-rename`, `random101-before-rename` | Earlier graph runs before the private fused-batch helper was renamed for the course. The [medium results](../../lessons/01-gpu-programming/15-bf16-moe/prefil/medium/README.md) use the final files. |

## Failed attempts

The first split-worklist prototype treated a FlyDSL layout extent as an ordinary Python integer. Using `fx.size(...).to_py_value()` for the compile-time capacity fixed the lowering error. No timing from the failed build is included.

An early unroll prototype (`baseunroll`) assumed the reduction length divided evenly into every unrolled group. It failed the 337-token toy reference. A separate split-projection prototype (`pstage`) triggered an HSA GPU memory fault in `_project_2` during the skewed trial. Both were discarded, including their partial timing results for selection purposes. The working kernels use neither prototype. The final graphs and independent exercises ran successfully after those trials.

The `extended04` run recorded balanced, skewed and random inputs for the repeated-row draft. It halted on the 16,384-token skewed case at the unchanged Torch threshold. The [replay diagnostic](04-repeat-padding/numerics-16384.json) found identical results from FlyDSL and Triton. The recorded medians from earlier cases are for review only.

The first 2,560-worker tile sweep (`widestop`) was interrupted after the three 8,192-token cases. Its medians remain separate from the follow-up sweep.

One early runtime K-loop variant failed before timing because the FlyDSL loop needed both copy plans inside a tuple. The corrected run is `innerslice`. A raw-buffer weight-load experiment failed during LLVM compilation. A first FlyDSL 0.4.1 run could not find the ROCm bitcode until `ROCM_PATH` pointed at the SDK. Neither produced timing samples. The corrected comparison is `both041`.

[BF16 MoE](../../lessons/01-gpu-programming/15-bf16-moe/README.md) · [All experiments](../README.md)
