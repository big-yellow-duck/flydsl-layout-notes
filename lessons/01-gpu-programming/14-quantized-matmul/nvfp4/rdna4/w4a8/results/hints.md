# R9700 · Weight and scale reads for split-K WMMA

To reproduce this version from the [next selector](medium.md), apply [medium-control.patch](medium-control.patch) in a copy of the `rdna4` directory.

[Measurements](hints-tables.md) · [198 shapes per compiler](gfx1201-vllm-hints.csv) · [Graph samples and ISA metadata](gfx1201-vllm-hints.json.gz) · [Candidate sweeps](handoff-trials.md) · [Prior selector](reuse.md)

## Selector change

For 33–64 tokens, the BF16 conversion path already selects two global K partitions when N is 4096–5120 in steps of 64 and K is 13312–17408 in steps of 1024. In this region the selector now passes `right_cache_modifier=4` instead of 6. That changes the cache hint for both packed weight and group scale reads. The 48-row tile serves M=33–48 and the 64-row tile serves M=49–64. Both retain their activation reads, WMMA instructions, shared memory layout, reduction and launch count. There is no new tuning parameter.

The generated ISA uses `th:TH_LOAD_NT_RT` on the new reads. The old hint was `th:TH_LOAD_NT_HT`. We measured graph latency and inspected assembly. We did not measure cache hit rates. Smaller N and the neighboring K ranges showed weaker or less consistent gains in the [boundary sweep](handoff-trials.md). The fallback conversion path keeps its previous policy.

## Measurements

Across the 164 changed shapes, full-layer graph latency fell **1.05% on FlyDSL 0.4.1** and **1.00% on 0.5.5**. All 96 comparisons on the three catalog projections improved on both compilers. The one slower median among the additional shapes was M=33, N=5120, K=13312 on 0.4.1, up 0.009%. The unchanged controls averaged +0.04% and +0.03%. All 1,584 final outputs matched the prior selector bit for bit. The 340 WMMA builds had zero spills and zero scratch operations.

| M=64 down projection | N × K | Graph time change, 0.4.1 | Graph time change, 0.5.5 | Fused roofline, 0.4.1 / 0.5.5 |
| --- | --- | ---: | ---: | ---: |
| Llama 3.1 8B | 4096 × 14336 | −1.51% | −1.47% | 80.5% / 80.8% |
| Mistral NeMo | 5120 × 14336 | −1.75% | −1.51% | 81.4% / 81.1% |
| Qwen3.8-27B | 5120 × 17408 | −0.34% | −0.28% | 81.1% / 80.8% |

At M=64 these projections still need 3.42–5.09 µs less per layer to reach 85% of the measured fused roofline. Estimated coverage remains **296/399** at or above 85% fused on each compiler. Against hardware peak, the counts remain 178/399 and 180/399 respectively.

Only M=64 falls inside the new range in the 21-token-count catalog. The estimate for all 399 shapes combines these three new timings with the previous measurements for the other 396. The [roofline definitions](README.md#roofline-definitions) use logical BF16 input and output, packed weights, group scales and the tensor scale. Ideal uses hardware peak bandwidth and FP8 compute. Fused uses each GPU’s measured bandwidth and mixed decode/WMMA throughput.

The confirmation covers every M from 32 through 65 on all three projections, plus 24 other N/K pairs at M=33, 48, 49 and 64. This gives 164 changed shapes and 34 controls. Each GPU measures each shape twice with different inputs and opposite graph capture order. For each trial we discard three warmups and time 13 shuffled pairs of three HIP graph replays each. Each graph alternates two BF16 inputs across a rotation of at least 128 MiB of packed weights and scales. Timings include conversion, row scales, the split-K projection and BF16 output.

For each trial we take the median of the 13 paired latency ratios. Each shape gets the median over its four trials. We report geometric means across shapes. Displayed microseconds use the median of separate timing distributions, so their ratio can differ slightly from the paired change. Each trial checks the entire final output for bitwise equality against the prior selector and compares 32 sampled columns across all rows against an independent FP32 calculation with a relative L2 limit of 0.005. The ISA check covers every selected N/K pair for both row tiles.

The selected vLLM tests passed (107 cases). A separate full-graph compilation check matched exact BF16 expectations on 672 calls, including the row and column boundaries. The Qwen3-4B smoke test reproduced the previous FlyDSL negative log-likelihood of 1.577625 over 16 sequences of 256 tokens. Those sequences exercise an unchanged schedule. The direct comparisons above check the new path.

## Reproduce

Run `python handoff_search.py` and `python hints.py` here to regenerate the search and confirmation reports from the archives. For a live run, follow the [checkpoint setup](README.md#reproduce). Set `weights` to the checkpoint directory, `vllm` to the tuned worktree and `run` to a fresh absolute path for each FlyDSL environment. The [control patch](hints-control.patch) restores the prior selector in a separate copy.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{activation,config,wmma,__init__}.py "$run/previous/"
control="$PWD/hints-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --hints
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_hints.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After comparing both compilers, run `python hints.py --data "$run041" "$run055" --backend "$backend"` to archive the new data and rebuild the report.
