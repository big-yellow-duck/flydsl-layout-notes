# R9700 · Two and four rows in fused WMMA

[Layer timings](short-tables.md) · [All widths tested](gfx1201-vllm-short.csv) · [Updated catalog](gfx1201-vllm-short-catalog.csv) · [Raw graph samples and ISA](gfx1201-vllm-short.json.gz) · [Previous selector](medium.md)

At M=2–4, the new selector reduced complete BF16 layer time by **6.38–9.58% on DeepSeek-V3 KV-A** and **2.32–3.46% on SmolLM2 down**. Both R9700s and both graph capture orders showed a gain on all six catalog cases with both FlyDSL versions. KV-A now reaches 55.3–56.8% of the measured fused reference and SmolLM2 down reaches 81.6–82.4%. None crossed 85%, leaving the [catalog estimate](short-tables.md#catalog-coverage) at 296/399 for both compilers. It reuses the preceding measurements for 393 unchanged entries.

Across 117 changed shapes including additional widths, the geometric mean time fell 10.19% on FlyDSL 0.4.1 and 10.05% on 0.5.5. At K=7168, M=4 and N=1024 the change was below 0.01% on both compilers, effectively a tie. The largest gains came at K=8192, M=4 and N=720 or 752, where fusion replaced separate conversion and projection. At N=720, time fell from 25.39 to 8.36 µs on 0.4.1 and 25.09 to 8.35 µs on 0.5.5. The 35 unchanged controls averaged within 0.05% of the previous layer time.

The [next comparison](packed-max.md) uses a packed BF16 maximum for M=5–16. Apply [its control patch](packed-max-control.patch) to an isolated copy of the current backend to restore this version before running the earlier comparison.

## How the row tile works

The hardware still executes a 16 × 16 × 16 FP8 WMMA. The change is in how a wave prepares activations, accumulates group results and reduces partial sums. With eight input rows, four lanes work on each row. Four input rows give eight lanes per row and two input rows give sixteen. This distributes the K dimension across more lanes for each token.

For a tile of R rows, lanes separated by R positions read successive K16 groups within the same half-wave. The second half-wave supplies the other K8 half of each group. The wave first reduces the maximum magnitude across the 32/R lanes for each row. Then the workgroup combines the per-wave maxima to get a single FP8 scale per token. Each lane fetches the activation for K16 group j with XOR mask `(j % (16 // R)) * R`. Both halves use the same mask.

WMMA returns eight FP32 values per lane. For a two- or four-row tile only the first R slots need the group scale, accumulation and LDS store. The workgroup reduces just the active rows. The tile height is part of the compilation cache key because M=2 and M=5 can use the same K, N, per-lane width and column count while requiring different wave counts. No new runtime knob or weight repack is needed.

## Where the selector changes

The fused BF16 path applies the following rules when N is a multiple of 16. The 32-column rule takes priority over the other four-row rules.

| M | K | N | Rows × columns | BF16 values per lane | Waves |
| --- | --- | --- | --- | ---: | ---: |
| 2 | 7168 | 528–2048 | 2 × 16 | 56 | 8 |
| 2 | 8192 | 768–2048 | 4 × 16 | 128 | 8 |
| 3–4 | 7168 or 8192 | 544–704 in steps of 32 | 4 × 32 | K/128 | 16 |
| 3–4 | 7168 or 8192 | Remaining 384–2048 | 4 × 16 | K/64 | 8 |

At M=1 the gain was small and inconsistent. At N=256 there were too few workgroups to justify the WMMA tile. At N=2176 and K=8192 the four-row candidate also lost to the previous selector. The [candidate measurements](../../../../../../../experiments/nvfp4-rdna4/results/short_widths.csv) include these losses. The selector leaves single-token decode, Qwen BA, other K values and all larger batches unchanged.

## Measurements and checks

Each compiler ran 152 cases, including two catalog projections, on both R9700s. For each shape each GPU captured two pairs of HIP graphs with opposite capture order and different inputs. The graph alternates two BF16 inputs and rotates at least 128 MiB of distinct packed weights and scales. Timings include quantization, projection and BF16 output. We discard three warmups and measure 13 randomized pairs of three graph replays. The [roofline definitions](README.md#roofline-definitions) use the same logical bytes and work as the initial catalog.

For each graph we compare every row of the final output on 32 evenly spaced columns with an independent FP32 calculation. We also compare the full final outputs of both selectors. Changes to K reduction order can affect the last BF16 rounding, so the relative L2 limit for changed shapes is 0.005. Unchanged controls must match bit for bit.

On each compiler 576 of 608 trials matched bit for bit, including all controls. The largest relative L2 difference between full outputs was 0.000139 and the largest sampled error against FP32 was 0.002184. The assembly audit covered every eligible width in steps of 16. All 306 builds per compiler used 97–180 VGPRs per thread and had zero VGPR spills, SGPR spills, private bytes or scratch instructions. All 597 eligible M/N/K combinations per compiler also matched exact BF16 expectations using alternating signed weights and row-dependent activations.

The selected vLLM suite passed 112 tests. A separate dynamic full-graph check matched exact BF16 expectations on 873 calls, including transitions between two, four and eight rows. The Qwen3-4B smoke test on 16 sequences of 256 tokens reproduced the previous FlyDSL negative log-likelihood of 1.577625. That sequence length exercises an unchanged schedule.

## Reproduce

Run `python short.py` in this directory to check the archived trials and regenerate the tables. For fresh measurements use the [checkpoint preparation](README.md#reproduce) and set `weights` to its output directory. Set `vllm` to the tuned checkout and `run` to a fresh absolute directory for each FlyDSL environment. The [control patch](short-control.patch) restores the previous selector in an isolated copy.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{activation,config,wmma,__init__}.py "$run/previous/"
control="$PWD/short-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit_short.py "$run" 0 1
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_short.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

Run `python short.py --data "$run041" "$run055" --backend "$backend"` to archive both runs and regenerate the comparison.
