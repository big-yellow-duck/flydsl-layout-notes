# Fused NVFP4 lessons on gfx1151

On the Radeon 8060S, checkpoint-native lesson 05 gave the lowest held-out forward latency on eight of the 13 tested projection and batch-size pairs. Repacked lesson 06 led on the other five, including M=32 and M=64 on both projections. At M=128, using checkpoint weights saved about 20% against the fused lesson 04 baseline on each projection. At M=64, reusing prepared weights saved 17.8% on down and 18.9% on gate against that baseline.

This is the original fixed-geometry comparison. Lesson 05 now ships a separately tuned tile and B layout for each bucket. [Current lesson 05 results against fused lesson 04](lesson05-retune.md)

## Full GPU graph latency

All times are milliseconds on a third activation seed, with the defaults at the time of this comparison and preallocated output. Columns 04 and 05 start from the original checkpoint weights. Column 06 measures the inference call with prepared weights. The last column includes a fresh repack of the original checkpoint on every graph replay. The checkpoint FP32 divisor is read during every fused call. Down uses N=5120 and K=17408. Gate uses N=17408 and K=5120.

| Projection | M | 05 B mode | 06 B mode | 04 fused | 05 fused | 06 prepared | Repack + 06 |
|---|---:|---|---|---:|---:|---:|---:|
| down | 1 | padding | baseline | 0.473 | 0.447 | 0.611 | 6.420 |
| down | 16 | padding | padding_swizzle | 0.491 | 0.463 | 0.623 | 6.445 |
| down | 32 | padding | baseline | 0.735 | 0.722 | 0.683 | 6.712 |
| down | 64 | baseline | baseline | 0.835 | 0.802 | 0.687 | 6.610 |
| down | 128 | padding_swizzle | padding_swizzle | 1.002 | 0.799 | 1.328 | 7.303 |
| down | 256 | padding_swizzle | padding | 1.885 | 1.415 | 1.531 | 7.366 |
| down | 512 | padding | baseline | 3.427 | 3.221 | 3.733 | 9.498 |
| gate | 1 | padding | padding | 0.525 | 0.437 | 0.624 | 7.894 |
| gate | 16 | padding_swizzle | padding | 0.525 | 0.434 | 0.603 | 7.947 |
| gate | 32 | baseline | padding | 0.728 | 0.737 | 0.694 | 8.176 |
| gate | 64 | padding | padding | 0.843 | 0.826 | 0.684 | 8.439 |
| gate | 128 | padding_swizzle | padding_swizzle | 1.010 | 0.814 | 1.228 | 8.756 |
| gate | 256 | padding | baseline | 1.955 | 1.810 | 1.716 | 9.258 |

**Preparation and reuse.** One repack took 5.96 ms for down and 7.56 ms for gate. At M=64 that cost is recovered after about 52 down forwards or 54 gate forwards against using the tuned checkpoint-native lesson 05, assuming repeated calls at that shape. At M=128 lesson 05 already leads on forward time. The compact weights plus block scales occupy 47.8125 MiB per Qwen projection in either layout. A workload retaining both layouts pays for both copies.

**LDS counters.** For down M=64, lesson 05 reported 72.2% indexed LDS conflict cycles with baseline and 16.7% with either padded mode. All three prepared modes reported zero there. For down M=128, lesson 05 reported 55.6%, 0%, and 7.7% for baseline, padding, and padded swizzle respectively. The tuned mode was chosen by forward latency. All 26 shape-and-lesson settings in this comparison reported zero scratch bytes per thread. Some rejected lesson 06 settings at M=128 reported 436 scratch bytes per thread despite zero indexed conflicts. [Raw counters and dispatch resources](lesson-counters.csv)

## Measurement and reproduction

The test uses the full layer 0 Unsloth Qwen checkpoint, two tuning seeds and a held-out seed. It fixes lesson 04's tile geometry, wave counts, split-K, and unroll, and measures all three B modes independently in each new lesson. Each recorded mode minimizes the geometric mean of its two timing medians. Small differences between modes can change with the run. The table covers the buckets where lesson 04 dispatches to fused matmul. At intermediate M, the lessons use the next measured bucket within the projection's range. [Checkpoint](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615/model.safetensors) · [First sweep](lesson-mode-sweep.json) · [Repeat](lesson-mode-repeat.json) · [Held-out samples](lesson-confirm.json)

Each median uses seven shuffled batches of three graph replays with GPU events inside the graph. The harness checks the entire BF16 output against a GEMM on independently decoded weights and verifies a graph replay with flipped weight signs, restored inputs, and an output guard. Load-time repack uses the median of nine warmed eager GPU event timings. Counter captures are separate, with three marked dispatches per setting. The conflict percentage is 100 times the conflict counter divided by indexed LDS cycles. FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385. [Benchmark](fused_lessons.py)

Run from the repository root with `safetensors` installed and `checkpoint` set to the file containing the layer 0 projection tensors.

```bash
exp=experiments/nvfp4-staging
pixi run --locked python "$exp/fused_lessons.py" "$checkpoint" --seed 715 --output /tmp/sweep.json
pixi run --locked python "$exp/fused_lessons.py" "$checkpoint" --seed 716 --output /tmp/repeat.json
python -c 'import gzip,json,sys; print(json.dumps(json.load(gzip.open(sys.argv[1]))["previous"]))' \
  "$exp/lesson05-retune.json.gz" > /tmp/previous-lesson05.json
pixi run --locked python "$exp/fused_lessons.py" "$checkpoint" --confirm --seed 717 \
  --lesson05-table /tmp/previous-lesson05.json --output /tmp/confirm.json
pixi run --locked rocprofv3 --selected-regions --kernel-rename --marker-trace \
  --output-format csv --output-directory /tmp/nvfp4-lesson-counters --output-file modes \
  --pmc 'SQC_LDS_BANK_CONFLICT_sum SQC_LDS_IDX_ACTIVE_sum SQ_INSTS_LDS_sum' \
  -- python "$exp/fused_lessons.py" "$checkpoint" --profile
```
