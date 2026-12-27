# Experiment · Repeat the last valid row on full K stages

This candidate won every case twice with FlyDSL 0.4.1. The 0.5.5 check regressed on three balanced cases, so it remains outside the lesson sequence.

[Reusing source rows](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/03-reuse-rows/README.md) gives every lane a safe row number. Can a lane use it for a real load even when its output row is padding? Yes, if the chunk also fits along K. This removes a check and a zero fill from the inner loop. It can read more data on partial tiles.

## Trace the last six rows of an expert

Use the second projection configuration for `_row_example()` in [solution.py](solution.py). The 70 BF16 tokens each start with 2 followed by 255 zeros. Every token selects experts `[0, 1]` with FP32 weights `[0.75, 0.25]`. The gate/up tensor is `(2, 128, 256)` and down is `(2, 256, 64)`. All matrices have contiguous rows. Only expert 0 has nonzero weights. Its first input gives gate 2 and up 4 for intermediate channel 0. Down copies this activation to channel 83.

The four worklist kernels produce two tiles per expert. The second tile of expert 0 starts at sorted row 64 and has six valid rows. Set `r = sorted_ids[69]` for its last route. This is slot 0 of token `r // 2`, selected by the scatter order. The gate/up grid has eight workgroups of 256 threads. With a `64 × 32 × 128` tile the gate/up path reads two full K stages, producing BF16 activation 7.03125 at `activated[69, 0]`.

## Separate the input and output coordinates

Down uses `Config(64, 32, 64, row_waves=4)`. Its grid has 32 workgroups of 256 threads. Workgroup 5 covers the second row tile of expert 0 and output channels 64–95. Down reduces over 64 intermediate channels, so all eight chunks of eight BF16 values fit.

![Down workgroup 5 uses sorted row 69 for the last valid row and for padding. Only the real rows may store.](../../../assets/experiments/bf16-expert-ownership/04-repeat-padding/prefill.svg)

Eight threads cover a row. Thread 144 starts at row 18, chunk 0, then advances 32 rows to local row 50. The two source indices saved by lesson 03 are both `64 + min(local_row, 5) = 69`. Both reads begin at BF16 offset `69 * 64 = 4416`. They put the same real values into two different rows of LDS.

```python
FULL_K = K % BK == 0
REPEAT_ROW = FULL_K and (not PAIR or BM <= 64)
```

With `REPEAT_ROW` set, each participating lane calls `copy_chunk` directly. If K has a tail, the original zero fill and row and chunk checks apply. For the larger gate/up tile the schedule also keeps these checks. Its token reads can be expensive when most of a tile is padding. See the [experiments on the two projections](../README.md#decode-the-candidate-names).

The WMMA operation keeps the rows independent. The store still uses the **original local row**. Wave 4 writes the valid local row 5 at channel 83. After scaling by 0.75 and rounding, `contributions[r, 83]` is 5.28125. Local rows 18 and 50 cannot write. The last launch adds the two slots and produces 5.28125 for every token at channel 83.

## Check the trade-off

On Radeon 8060S, the [first run](graphs.json) and [independent confirmation](graphs-confirm.json) won all eight cases over prefill 03 with FlyDSL 0.4.1. At 8,192 balanced tokens this reduced 25.280 to 24.759 ms. The [profile](counters.csv) showed the down projection moving from 104 to 96 VGPRs per lane. At 2,048 tokens register usage increased in both projections. See the [profile inputs](counters.json) for tile settings.

The [FlyDSL 0.5.5 run](graphs-flydsl055.json) lost against prefill 03 on balanced inputs at 1,024, 2,048 and 4,096 tokens. At 2,048 it took 12.116 ms versus 11.835 ms, with zero wins out of 21. The default Triton graph still took 15.315 ms.

A [separate diagnostic](numerics-16384.json) checked the 16,384-token skewed fixture. This candidate and prefill lessons 03, [04](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/04-sorted-weights/README.md) and [05](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/05-valid-routes/README.md) agreed with Triton at all 33,554,432 BF16 positions. Each exceeded the Torch threshold at exactly one position, token 7,311 and channel 1,830. Slot 6 routed to expert 60. Its activated channel 308 was 4.59375 in FlyDSL versus 4.6875 in Torch. The final token value was −0.083984375 for both GPU implementations versus −0.07421875 for Torch. Recomputing the token with FP64 dots and the same BF16 rounding steps agreed with Torch. The timing check stopped at the mismatch. No skewed 16,384-token speedup is claimed.

To reproduce the [per-slot diagnostic](diagnose.py) in the combined vLLM environment, run the following command. It checks the captured outputs before replaying the FP32 and FP64 arithmetic for the affected row on CPU. It records no latency.

```bash
python experiments/bf16-expert-ownership/04-repeat-padding/diagnose.py > /tmp/numerics-16384.json
```

To rerun the eight cases in the [comparison environment](../../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md#reproduce), run the following from the repository root. For the confirmation add `--order-seed 123`.

```bash
python tools/compare_expert_ownership.py --track prefil --start 3 --vllm --rounds 21 \
  --candidate experiments/bf16-expert-ownership/04-repeat-padding/solution.py
```

## Practice

In [practice.py](practice.py), complete TODO 1 for `FULL_K`. The scaffold supplies reduction width `K` and stage width `BK`. The predicate must be true for 64 with stages of 64 and false for 64 with stages of 128. Both paths appear in the checker.

```bash
pixi run python experiments/bf16-expert-ownership/04-repeat-padding/practice.py
pixi run python experiments/bf16-expert-ownership/04-repeat-padding/solution.py
```

The starter reports `Practice not finished`. The completed exercise checks the activation at sorted row 69, the contribution to both slots of each token, the final output, invalid IDs, misaligned inputs, odd widths and both prefetch settings.

## Review

Why does a safe row index alone fail for a 64-element down input with `BK = 128`?

<details><summary>Answer</summary>

Columns 64–127 lie beyond the end of the row. Loading them can read a different route or go past the buffer. This case must keep the K predicate and supply zeros to WMMA for those columns.

</details>

[AMD WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) · [Previous](../../../lessons/01-gpu-programming/15-bf16-moe/prefil/03-reuse-rows/README.md) · [Experiments](../README.md)
