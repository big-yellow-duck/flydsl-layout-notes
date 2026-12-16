# R9700 · One WMMA row tile for medium batches

[Measurements](medium-tables.md) · [All 842 sizes per compiler](gfx1201-vllm-medium.csv) · [Graph samples and assembly metadata](gfx1201-vllm-medium.json.gz) · [Candidate sweeps](order-trials.md) · [Previous selector](hints.md)

At **65–96 tokens**, complete BF16 layer time fell **16.75% on FlyDSL 0.4.1** and **17.09% on 0.5.5** across 17 projections. Each compiler improved all 544 projection and batch combinations, all 32 additional SmolLM2 down sizes and all 160 changed boundary cases. The 106 unchanged controls averaged +0.03% and +0.09% respectively.

| Case | FlyDSL 0.4.1 | FlyDSL 0.5.5 |
| --- | ---: | ---: |
| Median fused roofline, M=65–96 | 56.8% → 68.2% | 57.9% → 69.4% |
| SmolLM2 down at M=96 | 44.47 → 33.06 µs | 42.85 → 32.70 µs |
| SmolLM2 down at M=128 | 45.35 → 42.69 µs | 44.36 → 40.55 µs |
| SmolLM2 down at M=128, fused roofline | 66.0% → 70.0% | 67.5% → 73.9% |

The [original catalog](medium-catalog.md) jumps from M=64 to M=128. Only SmolLM2 down at M=128 changes among those 399 entries. It remains below 85%, so the estimated count reaching 85% of the measured fused roofline stays at **296/399** on each compiler. The new tests expose a larger gap at intermediate sizes. Of the 544 added model cases, just 23 and 31 respectively reach 85% after tuning.

## Why the row count matters

At M=96 a 128-row tile computes 32 rows that the layer discards. Two 64-row tiles also cover 128 rows and both workgroups must decode the same weight panel. A 96 × 64 tile uses two waves along each axis. Each wave produces 48 × 32 outputs, or three 16-row WMMA fragments per output fragment along N. This avoids a second decode pass on narrow grids and shortens the accumulator on wider projections.

The selector applies the new 96-row policy at M=65–96 for the aligned BF16 conversion path with N above 1024 and divisible by 64. The separate unmerged gate path keeps its existing schedule. K partitions restore parallelism where one row tile leaves few output workgroups.

| N | K | Global partitions | K per stage |
| --- | --- | ---: | --- |
| 1088–2048 | All | 4 | 128 for K ≥ 7168 divisible by 512, otherwise 64 |
| 2112–4096 | All | 2 | 64 |
| 4160–5120 | All | 2 | 64 through K=3072, then 128 |
| 5184–8128 | K ≥ 5120 | 2 | 128 |
| 8192 | K ≥ 5120 | 2 | 64 |
| Remaining aligned widths | Remaining depths | 1 | 128 |

The existing paired load reads two adjacent K16 groups per weight vector. The new 96 × 64 K128 tile qualifies when it uses one LDS buffer, one loop iteration per unrolled step and four waves in a 2 × 2 grid. With two global splits and narrow activation reads, K128 produced register spills on some FlyDSL 0.5.5 builds. K64 avoided that issue. The same selector runs on both compilers.

At M=97–128, N=1088–2048 in steps of 64 and K ≥ 5120, one 128-row tile replaces two 64-row tiles. Two global splits preserve the number of workgroups. No new selector parameters or changes to weight packing are needed.

## Timing and validation

Each compiler ran every M from 65 through 96 on the 17 wide catalog projections. The SmolLM2 down projection covers all M from 64 through 129. The other 16 projections include controls at 64, 97 and 128. Sixty extra N/K pairs exercise the selector boundaries. The two R9700s divide the cases, with both cards testing SmolLM2 down and the 17 model sizes at M=65, 80 and 96 twice with opposite graph capture orders.

Each trial alternates two BF16 inputs and rotates at least 128 MiB of distinct packed weights and scales. We discard three warmup rounds and time 13 randomized pairs of three HIP graph replays. Timings include input quantization, counter initialization, the projection with split-K finalization where applicable and BF16 output. The tables aggregate paired ratios separately from the microsecond columns. See the [roofline definitions](README.md#roofline-definitions) for ideal and measured fused limits.

For each trial we compare the complete last output with the previous selector. Matching global split counts require exact equality. A different split count can change FP32 reduction order. In that case the relative L2 difference must be below 0.005. Both paths must also meet the same bound against an independent FP32 calculation on 32 columns across all rows. The audit compiles each distinct changed WMMA schedule per projection and checks the final assembly for register spills, private memory and scratch operations.

Each compiler produced 89 changed WMMA builds without spills or scratch access. Full outputs matched exactly in 789 of 1,184 trials per compiler. All differences came from changing the global split count. The largest relative L2 difference was 0.000066, and the largest relative L2 error against the sampled FP32 reference was 0.001766. The 111 selected vLLM tests passed. A separate full-graph test matched exact BF16 expectations on 792 calls. The Qwen3-4B smoke test reproduced the previous FlyDSL negative log-likelihood of 1.577625 over 16 sequences of 256 tokens. Those sequences exercise an unchanged schedule.

## Reproduce

Run `python order_search.py` and `python medium.py` here to regenerate the search and confirmation reports from the archives. For a live run, follow the [checkpoint setup](README.md#reproduce). Set `weights` to the checkpoint directory, `vllm` to the tuned worktree and `run` to a fresh absolute path for each FlyDSL environment. The [control patch](medium-control.patch) restores the prior selector in a separate copy.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{activation,config,wmma,__init__}.py "$run/previous/"
control="$PWD/medium-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --medium
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_medium.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After comparing both compilers, run `python medium.py --data "$run041" "$run055" --backend "$backend"` to archive the new data and rebuild the report.
