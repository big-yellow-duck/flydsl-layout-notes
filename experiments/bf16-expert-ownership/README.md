# BF16 expert ownership and grouped prefill experiments

These runs on Radeon 8060S (`gfx1151`) helped choose the [short sequence lessons](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/README.md) and [prefill lessons](../../lessons/01-gpu-programming/15-bf16-moe/prefil/README.md). Short screens can reject an idea. Promotion requires a separate comparison against the preceding lesson with a lower median and a strict majority of paired wins on **every** declared case. See the [complete graph comparison and raw runs](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md).

## Scheduling and compiler checks

- [Grid stride over expert tiles](04-grid-stride/README.md) includes the four-workgroup example, a one-block-per-expert control, Qwen4 sweeps, counters and runnable code. The GPU resolves an expert, row tile and column tile from each task ID. No scheduler wave or atomic task counter is needed.
- [Repeating the last row](04-repeat-padding/README.md) won twice with FlyDSL 0.4.1 but failed the cross-check with 0.5.5. It remains a separate exercise. Its 16,384-token skewed diagnostic compares both GPU backends and the Torch reference.

## Read the data

- [screening.csv](screening.csv) contains the per-round samples for the completed screens. Compare rows within one `sweep` and `case`. One number in `samples_us` is the synchronized time in microseconds per complete captured replay, averaged over `replays` submissions. Numbers at the same position are paired. Each round shuffles the candidates with a seeded generator. Graph creation, warmup and Torch validation are outside the timing boundary. Every call includes route preparation, both projections, activation, weighting and reduction. `max_abs_error` is relative to the independent BF16-aware Torch computation, with tolerances of 0.008 absolute and 0.018 relative.
- [profile-screening.csv](profile-screening.csv) records dispatches from two separate rocprofv3 probes. `stage` counts launches within one warmed call. `FETCH_SIZE` is in KiB. Waves, LDS instructions and wave cycles are counts. The later [ownership](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/counters.csv) and [prefill](../../lessons/01-gpu-programming/15-bf16-moe/prefil/results/counters-04.csv) profiles repeat each call three times. Only the graph runs supply latency.
- [incomplete.csv](incomplete.csv) keeps the printed medians from interrupted trials. They are excluded from promotion.

`qT` is the Qwen4-35B-A3B expert shape with T tokens. The plain label balances assignments, `s` concentrates most on the same eight experts and `r` selects random top-8 IDs. `cT` uses the original ownership course's routing and weights. See the [exact fixtures](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#inputs-and-correctness). The controls `04`, `06` and `07` are the numbered ownership lessons. `team`, `clamp` and `ranked` are drafts of 05, 06 and 07. `triton` calls vLLM's BF16 `fused_experts`. The files preserve which FlyDSL version ran each screen.

## Sweep the retained kernels

[sweep.py](sweep.py) takes one or more `--variant` arguments. It uses the same input, graph capture, changed-ID checks, timing boundary and paired test as the [comparison tool](../../tools/compare_expert_ownership.py). It compares each alternative with the default separately. The JSON includes raw samples and the variants that beat that default on every requested case. A sweep never changes a lesson or selects a variant based on device-side routing.

From the repository root, run the following commands on an idle GPU.

```bash
pixi run python experiments/bf16-expert-ownership/sweep.py ownership \
  --cases q16 q16s --variant 2,4 --variant 4,8 > /tmp/ownership-sweep.json
pixi run python experiments/bf16-expert-ownership/sweep.py prefil-03 \
  --cases q2048 q2048s --variant 64,64,64,4,4 \
  --variant 64,32,128,4,4/64,64,64,4,4 > /tmp/prefil-sweep.json
```

Use `prefil` to sweep the latest lesson, [04 · Sorted weights](../../lessons/01-gpu-programming/15-bf16-moe/prefil/04-sorted-weights/README.md). The saved prefill sweep ran before lesson 04 was added and identifies the original source by path and SHA-256.

The [ownership example](ownership-sweep.json) gives waves and stripes for lesson 07. Both variants lost. The [prefill example](prefil-sweep.json) gives M, N, K, row waves and row-tile grouping for lesson 03. A single tile applies to both projections. A second tile after `/` overrides down and must keep the same M. The split schedule won the two 2,048-token cases, by 0.15% and 1.85%. These two cases alone do not establish an improvement across the track.

### Replay with new routing

[check_replays.py](check_replays.py) fills scratch buffers with invalid data, changes the IDs in place and replays each capture on duplicate, empty, mixed and skewed assignments. The checks include offset views, buffer overlap and a guard around the output.

```bash
p=experiments/bf16-expert-ownership
pixi run python "$p/check_replays.py" "$p/04-grid-stride/solution.py" "$p/04-repeat-padding/solution.py"
```

## What changed the design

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

Eight-wide vector loads in the last reduction looked promising at some lengths. In `vectest`, `vec8t64` took 12.101 ms versus 12.083 for `draftB` on 1,024 skewed tokens. In `downmap`, a 128-column, two-row-wave down tile improved 8,192 random tokens from 27.305 to 26.712 ms. It lost on the skewed case and all three 4,096-token cases. Increasing M beyond 128 in `bigrow` lost on all three 8,192-token distributions. A single favorable tile or routing distribution does not justify another lesson.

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

## Failed attempts

An early unroll prototype (`baseunroll`) assumed the reduction length divided evenly into every unrolled group. It failed the 337-token toy reference. A separate split-projection prototype (`pstage`) triggered an HSA GPU memory fault in `_project_2` during the skewed trial. Both were discarded, including their partial timing results for selection purposes. The working kernels use neither prototype. The final graphs and independent exercises ran successfully after those trials.

The `extended04` run recorded balanced, skewed and random inputs for the repeated-row draft. It halted on the 16,384-token skewed case at the unchanged Torch threshold. The [replay diagnostic](04-repeat-padding/numerics-16384.json) found identical results from FlyDSL and Triton. The recorded medians from earlier cases are for review only.

The first 2,560-worker tile sweep (`widestop`) was interrupted after the three 8,192-token cases. Its medians remain separate from the follow-up sweep.

A raw-buffer weight-load experiment failed during LLVM compilation. A first FlyDSL 0.4.1 run could not find the ROCm bitcode until `ROCM_PATH` pointed at the SDK. Neither produced timing samples. The corrected comparison is `both041`.

[BF16 MoE](../../lessons/01-gpu-programming/15-bf16-moe/README.md) · [All experiments](../README.md)
