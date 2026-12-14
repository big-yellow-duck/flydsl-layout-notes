# 14 · Tune the double-buffered GEMM

Use [Lesson 13’s launcher](../13-double-buffered-lds/solution.py) to find a schedule for a specific `(M, N, K)` on your RDNA 4 GPU. The [tuner](tune.py) uses the existing `Config` fields and checkpoints each trial to CSV, following the pattern in [AITER PR #8835](https://github.com/ROCm/aiter/pull/8835).

| Stage | Search space |
| --- | --- |
| `geometry_strategy` | Test the incumbent and shape-aware tiles for cooperating waves and independent wave groups. Refine the four fastest seeds over M and N tiles (16–256), K stage depth (16–256), split-K (1, 2, 4), K unroll (1–16), panel ownership, A/B register or LDS placement, B LDS layout, and one or two LDS slots. Both cache modifiers start at `0` and traversal starts at `1`. |
| `cache` | Take the fastest verified geometries and cross `left_cache_modifier` and `right_cache_modifier` (`0`, `2`, `4`, `6`) with `traversal_group_m` (`1`, `2`, `4`, `8`, capped by the number of M block rows). The other fields stay fixed for each finalist. |

The search checks candidates with Lesson 13’s validator and skips empty K splits. Two slots are useful only when an operand uses LDS and a split can process more than one K tile.

## Follow a trial

The smoke test uses `M=65`, `N=83`, `K=256`. With a `64×64` output tile, the launch has two block rows and two block columns. `traversal_group_m=1` visits tiles `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`. With `traversal_group_m=2`, it visits `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)`. That changes when blocks reuse B without changing their output tiles.

Every trial uses the same synthetic FP8 activations and folded MXFP4 weights for its shape. The tuner checks the eager launch and a graph replay against a dense FP32 reference rounded to BF16. It checks the full smoke output and samples up to 128 rows and columns on larger shapes. Weights are prepared once per shape before timing. HIP events inside the graph measure the hot forward after a priming GEMM, and the median is recorded in microseconds per GEMM.

## Run and resume

From the repository root, run the smoke search in two invocations. The second one restores the geometry trials from the CSV and finishes both stages.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/14-tune-double-buffered-lds
smoke_dir=$(mktemp -d)
pixi run python "$lesson/tune.py" --smoke --csv "$smoke_dir/trials.csv" --max-trials 2
pixi run python "$lesson/tune.py" --smoke --csv "$smoke_dir/trials.csv"
```

For a projection, supply M values at a fixed N and K. `--cache-finalists` controls how many geometries advance to the second stage. Redirect stdout to save the JSON summary of the fastest verified configuration per shape.

```bash
pixi run python "$lesson/tune.py" --m 16 64 --n 16384 --k 5120 \
  --device 0 --csv qkvz-trials.csv > qkvz-winners.json
```

The CSV contains the stage, shape, every `Config` field, status, and median latency or failure detail. Reuse the same `--csv` to resume after a stop. Completed rows with matching GPU, runtime, source, and timing settings are reused. Only rows with `status=ok` can win.

Why do the cache candidates also include the baseline modifiers and traversal width?

<details><summary>Answer</summary>

The geometry stage already measured that configuration. Reusing its latency lets the finalist keep the baseline cache policy if every alternative is slower.

</details>

[Previous](../13-double-buffered-lds/README.md) · [RDNA 4 W4A8](../README.md)
