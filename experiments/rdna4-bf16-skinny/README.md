# BF16 skinny GEMM on RDNA 4

This experiment dispatches a BF16 projection `[M,K] @ [N,K].T` on gfx1201. It reads the contiguous checkpoint weight directly. The kernel masks partial output tiles and splits large tensors into launches that each address less than 2 GiB per buffer. Timing includes every launch needed to fill the BF16 result.

**[Continue the four-kernel experiment](HANDOFF.md)** · [Kernel designs and counters](KERNELS.md) · [Lesson timings](course_measurements.csv)

The table below describes the active WMMA selector. The new candidates are being validated separately.

| Cases | Count | Starting FlyDSL faster | Selected FlyDSL | vLLM fallback | Median savings on selected cases | Estimated grid savings |
|---|---:|---:|---:|---:|---:|---:|
| Vocabulary, powers of two | 322 | 210 | 188 | 134 | 6.0% | 4.5% |
| Dense, powers of two | 1204 | 548 | 444 | 760 | 5.9% | 4.4% |
| All powers of two | 1526 | 758 | 632 | 894 | 6.0% | 4.4% |
| M=5–7 | 327 | 327 | 319 | 8 | 26.4% | 31.1% |
| Entire sweep | 1853 | 1085 | 951 | 902 | 8.4% | 9.8% |

Starting FlyDSL faster counts any lower median on the first GPU. The selector uses a stricter test on two GPUs and can also choose an alternative tile.

## What the sweep covers

[The catalog](shapes.csv) contains 109 distinct weight shapes. The 86 dense projections include every TP1 and TP2 shape in the vLLM b263ff52 weight benchmark after deduplication, six Qwen3 projections and one small weight case. The 23 vocabulary shapes cover 11 full heads, their TP2 shards and one TP4 draft shard. Model labels identify dimensions. Only the Qwen3-30B-A3B full head and first TP2 shard use real checkpoint weights. Other weights and all hidden states use seeded BF16 random values.

Each weight runs at all 14 powers of two from M=1 through 8192, plus M=5, 6 and 7. TP labels describe local matrix dimensions. The measurements exclude communication, casting logits to FP32, sampling, compilation and Python overhead. Replaying a HIP graph with the same weight can particularly favor cache-resident dense projections. Each shape counts equally in the aggregate, so a serving workload can have a different outcome.

## Use the selector

Run from this directory with FlyDSL and ROCm PyTorch installed. The original vLLM linear method and its layer supply the fallback.

```python
from selector import linear, select_config

config = select_config(128, 151936, 2048)


def project(x, layer, method, bias=None):
    def original(a, weight, offset):
        return method.apply(layer, a, offset)

    return linear(x, layer.weight, original, bias)
```

[The selector](selector.py) reads [the winning configurations](winners.csv) once and shares identical configurations. It keys on the exact dimensions. Unmeasured sizes, losing cases, bias, unsupported layouts, other architectures, autocast and operations requiring gradients fall back to the original method. The first use of a kernel can incur JIT compilation. No model or vLLM source change is required for this experiment.

## How to read the results

* [baseline.csv](baseline.csv) gives the medians in microseconds for vLLM's default `UnquantizedLinearMethod` after weight processing and the starting FlyDSL settings. The starting settings extend the Qwen3 head tiles to other K dimensions, reducing the K tile when needed. The initial measurement is retained except where the larger output needed the revised row split. Those cases use the corrected run.
* [configs.py](configs.py) defines the initial configuration and one alternative. The sweep tried the alternative through M=512 and up to M=2048 for weights below 200 million elements. The screen also repeated the initial settings through M=128. Larger sizes use the initial setting alone. These are the best qualifying configurations from a limited search.
* The screen used 12 interleaved graph timing rounds on one R9700. Candidates needed at least 1% savings both by ratio of medians and by median paired savings, plus faster times in at least 75% of rounds. The other R9700 repeated the comparison over 24 rounds with a new input seed. Both runs had to pass. A passing original setting takes precedence unless the alternative improves its screening median by at least 1%. The alternative must also beat the original median and win a majority of paired rounds in validation.
* The route is `current` for the starting settings, `other` for the alternative and `vllm` for fallback. Validation columns report the accepted setting or the rejected finalist when neither passed. A blank validation column means no candidate passed screening. Each replay check overwrites the FlyDSL output with NaNs before recomputation. Relative L2 limits are 0.006 against vLLM across every 256-row chunk and 0.003 against FP32 on 64 distributed columns.
* [summary.csv](summary.csv) reports per-M results. Positive savings mean lower latency. The median of per-case savings can differ from the ratio of the two latency columns. The grid estimate uses the geometric mean of selected validation time divided by vLLM time, assigning 1 to fallbacks. The same validation results inform selection and this estimate.

## Reproduce

Use the vLLM b263ff52 environment with Torch 2.14.0+rocm10.1.0 and FlyDSL 0.5.5. Set `QWEN3_HEAD` to the local path of `model-00004-of-00004.safetensors` from nvidia/Qwen3-30B-A3B-NVFP4. Copy the Python files and shapes.csv to a fresh directory. The measurement scripts append JSONL and skip completed cases. To rebuild the catalog first, run `python catalog.py /path/to/vllm` against the same checkout.

```bash
set -e
for stage in bench screen verify
do
    ROCR_VISIBLE_DEVICES=0 python "$stage.py" &
    first=$!
    ROCR_VISIBLE_DEVICES=1 python "$stage.py"
    wait "$first"
done
python publish.py
python dashboard.py
ROCR_VISIBLE_DEVICES=0 python check.py
```

To inspect existing raw samples, run only the two report scripts beside the six JSONL files and open benchmark.html. Use `python check.py --table-only` to verify every lookup without launching kernels.
