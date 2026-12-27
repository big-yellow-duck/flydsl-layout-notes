# Medium prompts · Choose a workgroup schedule for each tile

The dispatch comparison previously used [route ranks](../../expert-ownership/07-route-ranks/README.md) through 512 tokens. This branch tests a different decision for **129–512 tokens** at the Qwen4-35B-A3B text dimensions. It uses the [sorted worklist](../04-sorted-weights/README.md) for the original five tensors. The host sees only their shapes. Workgroups read the actual number of rows in each tile on every replay.

| Lesson | One change | Checkpoint |
| --- | --- | --- |
| [01 · Tile dispatch](01-tile-dispatch/README.md) | Choose fused or grouped execution from the tile's live row count. | Sorted row 50 uses global activation storage. Row 69 stays in LDS. |

Each replay has four worklist launches, a fused grid, the two grouped projections and a reduction. A fused workgroup owns every column for one tile of at most 16 rows. Larger tiles share weights across four row waves in grouped workgroups. The two paths use the same sorted route IDs, FP32 coefficients and BF16 contribution buffer. The grouped tile is `64 × 32 × 128` at this model shape. The only extra launcher setting compared with the grouped projections is `workers=` for the fused grid.

At 128 tokens, ownership 07 scans a 1,024-route window. At 129 it doubles the window to 2,048. In the [short-prompt tests](../../../../../experiments/bf16-expert-ownership/README.md#decode-the-candidate-names) ownership 07 won on every routing pattern at 16, 32 and 64 tokens. At 128 random tokens the two medians were within 0.2%. We kept the existing schedule through 128 and checked the next window separately.

## What changes between replays

At 512 balanced tokens each of the 256 experts gets 16 rows. All 256 tiles fit in a fused batch. With the same shapes and skewed IDs, the busiest expert gets 414 rows. Of 304 live records, 56 go to grouped projections and 248 to fused workgroups. The 56 larger tiles cover 3,303 of 4,096 routes. A single expert can use both paths if it has a short last tile.

The default fused grid has up to `E * 16 + 128` workgroups, capped by worklist capacity times 16. Each record gets 16 candidate positions. Only the first can do matrix work. With 512 skewed tokens the grid has 4,224 workgroups and 4,864 candidate positions. The first 640 groups visit a second position. This balances candidate counts. It does not guarantee equal amounts of arithmetic. Most of those candidate positions skip the projections.

The spacing is empirical. In the [`mixes` screen](../../../../../experiments/bf16-expert-ownership/screening.csv), holding the fused body and the original coefficient lookup fixed, moving from one position (`mx1g`) to 16 (`mx16g`) per tile reduced the 512-token skewed median from 9.961 to 9.682 ms. The lesson uses the sorted coefficient array in both paths. See the [screening guide](../../../../../experiments/bf16-expert-ownership/README.md#decode-the-candidate-names) for the worker limits and placement controls.

## Graph results

The baseline for this branch is the previous **selected implementation at these lengths**, ownership 07. A lesson needs a lower median and a strict majority of paired wins on every case. These median milliseconds per full graph include preparation, the two projection paths and slot reduction. The [full run](results/graphs.json) used 21 interleaved rounds on Radeon 8060S (`gfx1151`), FlyDSL 0.4.1 and vLLM 0.35.0+rocm101 with its default BF16 Triton config. The last two columns divide the two baselines by the new graph time.

| Tokens | Routing | Route ranks | Tile dispatch | Triton | vs 07 | vs Triton |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 129 | Balanced | 8.886 | 8.678 | 12.157 | 1.024× | 1.401× |
| 129 | Skewed | 5.085 | 4.851 | 7.253 | 1.048× | 1.495× |
| 129 | Random | 8.731 | 8.529 | 11.943 | 1.024× | 1.400× |
| 160 | Balanced | 8.941 | 8.713 | 12.204 | 1.026× | 1.401× |
| 160 | Skewed | 7.028 | 6.424 | 8.786 | 1.094× | 1.368× |
| 160 | Random | 8.868 | 8.657 | 12.090 | 1.024× | 1.397× |
| 192 | Balanced | 8.959 | 8.736 | 12.292 | 1.026× | 1.407× |
| 192 | Skewed | 8.357 | 7.228 | 10.395 | 1.156× | 1.438× |
| 192 | Random | 8.976 | 8.771 | 12.306 | 1.023× | 1.403× |
| 224 | Balanced | 9.016 | 8.795 | 12.419 | 1.025× | 1.412× |
| 224 | Skewed | 9.498 | 8.167 | 11.642 | 1.163× | 1.425× |
| 224 | Random | 9.039 | 8.816 | 12.311 | 1.025× | 1.396× |
| 256 | Balanced | 9.059 | 8.840 | 12.469 | 1.025× | 1.411× |
| 256 | Skewed | 10.483 | 9.334 | 13.218 | 1.123× | 1.416× |
| 256 | Random | 9.116 | 8.887 | 12.325 | 1.026× | 1.387× |
| 257 | Balanced | 9.260 | 8.826 | 12.441 | 1.049× | 1.410× |
| 257 | Skewed | 10.754 | 9.306 | 13.146 | 1.156× | 1.413× |
| 257 | Random | 9.339 | 8.875 | 12.396 | 1.052× | 1.397× |
| 320 | Balanced | 9.379 | 8.930 | 12.505 | 1.050× | 1.400× |
| 320 | Skewed | 11.603 | 9.511 | 13.647 | 1.220× | 1.435× |
| 320 | Random | 9.587 | 9.215 | 12.433 | 1.040× | 1.349× |
| 384 | Balanced | 9.465 | 8.992 | 12.497 | 1.053× | 1.390× |
| 384 | Skewed | 12.012 | 9.401 | 13.873 | 1.278× | 1.476× |
| 384 | Random | 9.863 | 9.501 | 12.555 | 1.038× | 1.321× |
| 448 | Balanced | 9.566 | 9.118 | 12.545 | 1.049× | 1.376× |
| 448 | Skewed | 12.216 | 9.508 | 14.090 | 1.285× | 1.482× |
| 448 | Random | 10.455 | 9.781 | 12.590 | 1.069× | 1.287× |
| 512 | Balanced | 9.688 | 9.207 | 12.559 | 1.052× | 1.364× |
| 512 | Skewed | 13.191 | 9.671 | 14.302 | 1.364× | 1.479× |
| 512 | Random | 11.150 | 10.367 | 12.633 | 1.076× | 1.219× |

All 30 cases passed on each run. Tile dispatch won 630/630 against 07 and 630/630 against Triton. In the [confirmation with another order seed](results/graphs-confirm.json) it won 630/630 against 07 and 630/630 against Triton. The [FlyDSL 0.5.5 check](results/graphs-flydsl055.json) recorded 629/630 against 07 and 630/630 against Triton. Across these runs the largest absolute error against the independent BF16-aware Torch reference was 0.0078125.

The [second routing seed](results/random-101.json) also switched to the modular `TritonExperts.apply` entry point. We changed the random top-8 scores at all ten lengths. Tile dispatch won 210/210 against 07 and 210/210 against Triton. The maximum absolute error was 0.01171875 and passed the same combined absolute and relative tolerance.

The best path depends on the routing distribution. In the separate `mixes` screen, the regular grouped kernel (`sorted4`) ran at 10.056 ms for 512 random tokens versus 10.395 ms for the mixed kernel (`mxc16s1`). With 512 skewed tokens those times were 10.841 and 9.692 ms. Choosing a graph after inspecting its IDs on the host would change the comparison.

## What the counters show

In the second of three [instrumented calls](results/counters.csv), 512 skewed tokens required 2,936,105 KiB of fetches with ownership 07 and 1,743,354 KiB with tile dispatch. The fused grid accounted for 1,591,617 KiB. With balanced routing the corresponding grouped projections fetched only 5.6 and 5.6 KiB, consistent with every tile taking the fused path. The [worker report](results/counters.json) records the two-wave grid size, grouped tile and Torch errors.

At 512 tokens the total wave count went from 12,288 to 245,648, including workgroups that checked their assignment and skipped arithmetic. The fused projection used 248 VGPRs per lane. The two grouped projections used 224 and 128. Wave cycles include concurrent work and do not measure end-to-end latency. Only the uninstrumented graph replay determines promotion.

## Reproduce

Use the [combined environment and input definitions](../../expert-ownership/results/README.md#reproduce). The first command compares route ranks, tile dispatch and Triton on all 30 cases. To reproduce the confirmation, set `--order-seed 123`. The 0.5.5 run used 117.

```bash
python tools/compare_expert_ownership.py --track medium --through 1 --vllm --rounds 21 > /tmp/medium.json
python tools/compare_expert_ownership.py --track medium --through 1 --triton-experts --rounds 21 \
  --routing-seed 101 --order-seed 218 --cases q129r q160r q192r q224r q256r q257r q320r q384r q448r q512r \
  > /tmp/medium-random.json
rocprofv3 --selected-regions -d /tmp/medium-prof -o profile --output-format csv \
  --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum SQ_WAVE_CYCLES_sum SQ_INSTS_ALL_sum -- \
  python tools/compare_expert_ownership.py --track medium --through 1 --vllm --profile 3 \
  --cases q129 q129s q129r q256 q256s q256r q257 q320s q384 q384s q384r q448r q512 q512s q512r > /tmp/medium-worker.json
python tools/summarize_expert_profile.py /tmp/medium-worker.json \
  /tmp/medium-prof/profile_counter_collection.csv > /tmp/medium-counters.csv
```

[Short prompts](../../expert-ownership/README.md) · [Grouped prefill](../README.md) · [All sizes against vLLM](../../expert-ownership/results/README.md) · [Integrated dispatch](../../07-integrated-dispatch/README.md)
