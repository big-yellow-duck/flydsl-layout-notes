# Give the grouped projections a short list of tile IDs

In [medium 01](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/medium/01-tile-dispatch/README.md), both grouped projections launch workgroups for tiles with 16 or fewer rows and immediately skip them. This [candidate](solution.py) writes the IDs of larger tiles to a compact index. Fused workgroups still read the original list in expert order.

## Follow the second grouped task

The runnable example assigns 70 rows to each of two experts with a 64-row tile. The index kernel writes the same four worklist records and two grouped IDs. Here `tile_count` holds the number of records, number of valid routes and number of grouped records, so its three values are `[4, 140, 2]`.

| Record | Expert | First sorted row | Rows | Grouped index |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 64 | 0 |
| 1 | 0 | 64 | 6 | — |
| 2 | 1 | 70 | 64 | 1 |
| 3 | 1 | 134 | 6 | — |

For the second grouped task, `grouped[1]` is 2. Reading record 2 gives expert 1 and sorted rows 70–133. In each of the two six-row tails the fused workgroup keeps its activation in LDS. The standalone check fills the global activation with NaNs and verifies that those rows stay untouched.

Each grouped record accounts for at least 17 distinct route slots, so there are at most `floor(T * top_k / 17)` records. The launch bound also respects the full worklist capacity and reserves at least one workgroup for an empty grouped list. Changing the routing can move any record between the paths during replay.

The [split worklist](../02-split-worklist/README.md) avoids the extra lookup by moving the records. That changes fused task placement. The compact index trades one int32 per potential group and the lookup for preserving those positions.

## Why it stays here

The `di1` candidate in the [screening data](../screening.csv) beat medium 01 on all 26 initial cases with FlyDSL 0.4.1. At 192 skewed tokens the median was 7.186 versus 7.215 ms and the candidate won 9 of 13 pairs. On 0.5.5 the same case took 7.361 versus 7.237 ms and won only 1 of 13. The reduction in active workgroups did not predict a consistent speedup.

## Reproduce

Use the [comparison environment](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#reproduce). Run from the repository root.

```bash
p=experiments/bf16-expert-ownership/02-grouped-index
pixi run python "$p/solution.py"
python tools/compare_expert_ownership.py --track medium --start 1 --candidate "$p/solution.py" \
  --vllm --rounds 31 --order-seed 65 --cases q129 q129s q129r q192 q192s q192r q320 q320s q320r q512 q512s q512r \
  > /tmp/index.json
```

[Other experiments](../README.md) · [Replay checks](../check_replays.py)
