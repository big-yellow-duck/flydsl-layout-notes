# Split the worklist at both ends

[Tile dispatch](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/medium/01-tile-dispatch/README.md) launches grouped workgroups for every possible tile. Those assigned 16 rows or fewer immediately exit. This [experiment](solution.py) gives the grouped grids a tighter upper bound by storing only their records at the beginning of the worklist. Fused records fill the end in reverse expert order.

## Count the two lists

Suppose an expert has `n` live routes with `BM = 64`. The expert needs `ceil(n / 64)` records. Its grouped projections need `ceil(max(0, n - 16) / 64)` records. Every full tile qualifies and a last tile of 16 rows or fewer drops out. When `BM = 16` every tile uses the fused path.

The prefix sums for earlier experts give `first_dense` and `first_short`. A grouped tile writes record `first_dense + tile`. The first short tile writes `capacity - 1 - first_short`. The sorted rows and the final destinations remain unchanged. The live counts of grouped tiles, valid routes and short tiles are in `tile_count[0:3]`. There is no new scheduler launch or global task queue.

In the worked example each of two experts gets 70 rows. The four records fit exactly and `tile_count` is `[2, 140, 2]`.

| Record | Expert | Sorted rows | Owner |
| ---: | ---: | --- | --- |
| 0 | 0 | 0–63 | Grouped projections |
| 1 | 1 | 70–133 | Grouped projections |
| 2 | 1 | 134–139 | Fused task 0 |
| 3 | 0 | 64–69 | Fused task 16 |

The fused grid reads the occupied suffix in increasing address order. The last row in record 3 still contributes 5.28125 to channel 83. With unused capacity a gap separates the lists. The [replay test](../check_replays.py) poisons this gap and checks that it survives new assignments.

## Bound the grouped grid

Every grouped tile uses at least 17 distinct route slots. The grid can therefore use at most `floor(T * TOP_K / 17)` row tiles, capped by the existing worklist capacity and rounded up to one for very small calls. The device counts ensure that even an all-fused replay skips the grouped computation.

At 512 tokens and top-8 this reduces the row limit from 319 to 240. Gate/up uses 16 column tiles and down uses 64. Together the two grids launch 6,320 fewer workgroups, or 50,560 fewer waves. The fused grid size stays the same.

## Check the counterexample

The first [screen](../screening.csv), `cmix2b1s16` in `compactmix` and `compactmix055`, passed 15 cases from 257 through 512 tokens on both FlyDSL versions. At 320 skewed tokens on 0.4.1 the graph median fell from 9.528 to 9.310 ms. At 320 balanced tokens on 0.5.5 it fell by only 0.006 ms.

The same setting lost at 192 skewed tokens on both compilers. In `compactlow` the median increased from 7.228 to 7.265 ms and the candidate won 6 of 15 pairs. In `compactlow055` it increased from 7.220 to 7.375 ms and won none. The optimization stays in experiments.

The longer, 31-round checks gave the same decision. The split list won 11 out of 12 cases against tile dispatch on each compiler. At 192 skewed tokens it won 10 pairs on [0.4.1](graphs.json) and none on [0.5.5](graphs-flydsl055.json). Both versions beat vLLM on all 12, which still leaves a regression against the preceding lesson.

At 192 skewed tokens the [separate counters](counters.csv) show the effect of the tighter launch bound. The two grouped grids dropped from 178,560 to 57,600 waves. The fused path still fetched around 1,162 MiB of the total 1,230 MiB. Shortening the grouped grids did little for that cost. The [worker report](counters.json) identifies the code and shapes behind those counts.

## Reproduce

Run the standalone check from the repository root. For the timing commands use the [vLLM environment](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#reproduce).

```bash
p=experiments/bf16-expert-ownership/02-split-worklist
pixi run python "$p/solution.py"
python tools/compare_expert_ownership.py --track medium --start 1 --candidate "$p/solution.py" \
  --vllm --rounds 31 --order-seed 65 --cases q129 q129s q129r q192 q192s q192r q320 q320s q320r q512 q512s q512r \
  > /tmp/split.json
```

[Other scheduling experiments](../README.md) · [Medium lessons](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/medium/README.md)
