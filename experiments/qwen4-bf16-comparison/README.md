# Qwen4-35B-A3B routed experts on gfx1151

[Workgroup scheduling](../bf16-expert-ownership/08-counted-decode/README.md) is the latest BF16 comparison. Download [the assignment explorer](counted-decode.html) and open it locally to inspect a layer, select an expert and see its recorded workgroup assignments. The [original dispatch dashboard](routed-experts.html) has the synthetic sweeps through ownership lesson 07 and the four-workgroup example.

## Where the routes came from

The [routing study](routing/README.md) observed 176 requests in a mixed vLLM queue and 56 in smaller batches. It used the original BF16 router and INT4 routed weights expanded to BF16. The [phase and workload analysis](routing/PATTERNS.md) compares coding, GSM8K and general instructions. Each layer chooses eight of its 256 routed experts per token.

The [numeric tables](routing/results/queue1/) retain per-step counts, expert activation rates and workload summaries. The [replay fixtures](routing/replays/) contain expert IDs and routing weights. The scripts and pinned dataset metadata are included. Raw prompts, vocabulary IDs, generated answers, checkpoints and compiled binaries stay out of Git.

To check the exported fixtures, regenerate a portable data archive or plot expert ranks, run these commands with Python 3.11+, NumPy and pandas. The chart uses a hosted plotting module. Open it in a browser with network access. See [reproduction instructions](routing/REPRODUCE.md) before collecting another trace.

```bash
cd experiments/qwen4-bf16-comparison/routing
python bundle.py
python render_curve.py --stats results/queue1 --observed-only
```

## Original comparison with lesson 04

The first comparison used synthetic routes, BF16 tensors and vLLM's `fused_experts` entry point. [The first run](direct-and-graph.json) measured direct calls and captured graphs. [The confirmation](graph.json) recorded 11 graph-only rounds on FlyDSL 0.5.5. The table shows microseconds per invocation. The later [modular comparison](../../lessons/01-gpu-programming/15-bf16-moe/expert-ownership/results/README.md) uses `TritonExperts.apply`.

| Tokens | Routing | Register gather | Triton |
| ---: | --- | ---: | ---: |
| 1 | Balanced | 1,357.427 | 855.676 |
| 16 | Balanced | 5,335.497 | 5,573.481 |
| 16 | Skewed | 2,052.841 | 1,541.761 |
| 64 | Balanced | 17,037.474 | 10,464.316 |

[Run the original comparisons](run.sh) with `bash experiments/qwen4-bf16-comparison/run.sh` from the repository root. Set `VLLM_TREE` to a checkout with the native vLLM and FlyDSL environment under `.venv`. The script writes separate files prefixed with `rerun-`.
