# Continue the RDNA 4 BF16 projection sweep

[The active selector](selector.py) still uses the 951 validated WMMA routes. [The new selector](variant_selector.py) has a separate table. Its candidates include wave dot, local split-K and prefetch alongside the original WMMA kernel. [The design notes](KERNELS.md) describe the kernels and profiling evidence.

## Results at the handoff

[Lesson 17](../../lessons/01-gpu-programming/13-matmul/17-native-transposed-b/README.md) won all ten declared head projections. [Lesson 18](../../lessons/01-gpu-programming/13-matmul/18-wave-dot/README.md) won all seven declared single-row projections. Each beat the prior lesson and vLLM in 40 of 40 rounds per card, on both R9700s, both after eviction and with repeated weights. These are repeated-weight times in microseconds, averaged across the two card medians.

| Case | M | vLLM | Previous lesson | New lesson | Saved vs vLLM |
|---|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B head | 32 | 1,052.32 | 1,109.50 | 993.08 | 5.6% |
| First TP2 shard | 5 | 547.09 | 509.83 | 493.09 | 9.9% |
| Synthetic N=28,672, K=8,192 | 1 | 750.54 | 764.29 | 741.30 | 1.2% |

[Full lesson results](course_measurements.csv) include losing cases. The [prefill screen](prefill_screen.csv) found a candidate over 1% faster than both vLLM and the previous WMMA setting in **427 of 545** cases at M=512 through 8192. Each case ran on one GPU during screening. These results select candidates for validation.

| M | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ahead of both, out of 109 | 32 | 50 | 87 | 86 | 88 | 82 | 84 |
| Median saving vs vLLM across 109 shapes | 5.2% | 3.3% | 14.8% | 5.0% | 5.5% | 4.9% | 5.1% |

## Resume validation

[The frozen plan](plan.json) contains candidates for all 1,853 cases. GPU 1 has [521 completed cases](validation-1.jsonl.gz) with 24 interleaved rounds per cache condition. GPU 0 starts from zero. An earlier overlapping GPU 0 run was excluded, including the affected extra screening data for shape 30. There are no two-card dispatch decisions yet.

Use the [benchmark environment](README.md#reproduce) with the same vLLM checkout, checkpoint and two R9700 cards. Run from this directory. The first command restores the saved samples once. Omit it and use a fresh tag on both GPUs to start over on other machines. Keep one benchmark process per GPU.

```bash
set -e
test -e final-1.jsonl || gzip -dc validation-1.jsonl.gz > final-1.jsonl
ROCR_VISIBLE_DEVICES=0 python benchmark_variants.py --plan plan.json --tag final &
first=$!
ROCR_VISIBLE_DEVICES=1 python benchmark_variants.py --plan plan.json --tag final
wait "$first"
python publish_variants.py --tag final
python check_variants.py --table-only
ROCR_VISIBLE_DEVICES=0 python check_variants.py
python overview.py
python dashboard.py
```

[The benchmark](benchmark_variants.py) skips completed cases for the same tag. Use a new tag if the code, plan, seed or environment changes. Each replay checks the BF16 output against vLLM in chunks and compares 64 columns against FP32. [Publication](publish_variants.py) requires both cards, matching candidate lists, at least 1% improvement by both median measures and at least 18 of 24 wins against vLLM. New candidates must also beat the WMMA reference by both measures and win a majority of rounds.

Inspect `dispatch_summary.csv`, `measurements.csv`, `dispatch.svg` and `benchmark.html` before promoting `routes.csv` and `presets.json`. The default must win after touching a 256 MiB eviction buffer and with repeated weights. Use `reuse_weights=True` only for back-to-back reads of the same weight. A cache-resident win can disappear when serving across layers.

The two standalone solutions, starters and completed practice copies were checked in isolation. Nineteen projection edge cases passed on each card. The full course GPU checks remain pending. Run `pixi run --locked gpu-check` and `pixi run --locked python tools/check_lesson_style.py --gpu --practices --output /tmp/lesson-style-check` from the repository root separately from timing runs.
