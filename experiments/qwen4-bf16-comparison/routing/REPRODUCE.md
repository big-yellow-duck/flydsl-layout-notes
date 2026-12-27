# Reproducing the Qwen4 routing study

[Findings](README.md) · [Measurement definitions](METHOD.md)

## Inspect the existing run

Use the `routing` directory containing this file. This checkout contains the numeric summaries and replay fixtures. Regenerating the summaries from scratch requires the original local traces or a new capture. The first example needs Python, NumPy and pandas. The second also needs PyTorch. Neither requires a GPU or model weights.

```bash
python - <<'PY'
import numpy as np
import pandas as pd
p = 'results/queue1/'
x = pd.read_csv(p + 'activation_counts.csv')
s = x[(x.domain=='coding') & (x.phase=='answer') & (x.layer==9)].iloc[0]
n = int(s.tokens)
counts = s.filter(regex='^E[0-9]').astype(int)
assert len(counts) == 256 and counts.sum() == 8*n
print("Coding answer input tokens", n)
print(pd.DataFrame({'activations': counts, 'token_fraction': counts/n}).nlargest(8, 'activations'))
with np.load(p + 'counts.npz') as obs:
    a = obs['full-queue-1'][0, 9].astype(int)
    print("First actual batch, layer 9", a.sum()//8, "tokens", np.count_nonzero(a), "active", a.max(), "peak")
PY
```

In `results/queue1/experts.csv.gz`, `assignments` counts hard selections and `weight_share` is the mean normalized gate weight including zeros. `token_rate` sums to eight across a layer. `route_share` and `weight_share` each sum to one. Use `results/queue1/calls.csv.gz` and `counts.npz` to answer questions about the number of live rows seen together. The 40 layers are zero indexed.

A route fixture contains only IDs and weights, with no vocabulary IDs. The fixture does not include hidden states or expert matrices. Its metadata points to an actual layer of an actual step.

```bash
python - <<'PY'
from pathlib import Path
from fixtures import load
import pandas as pd
root = Path('replays/queue1')
case = pd.read_csv(root / 'manifest.csv').iloc[0]
w, ids = load(root / (case['case']+'.npz'), device='cpu')
assert w.is_contiguous() and ids.is_contiguous() and w.shape==ids.shape==(case.m, 8)
print(case['case'], w.dtype, ids.dtype)
PY
```

## Regenerate CPU summaries

Run from this directory with the existing traces. The in-process model hooks are needed only for a new capture. The analysis scripts use Python, NumPy and pandas. The tests import PyTorch and the vLLM source checkout. `env.sh` selects this machine's adjacent checkout and its Python 3.14 virtual environment. Set `VLLM_TREE` first to change the checkout.

```bash
source ./env.sh
"$P" -m pytest -q test_routing.py
"$P" analyze.py
"$P" profiles.py
"$P" verify_runs.py
"$P" loads.py
"$P" sensitivity.py
"$P" fixtures.py
OPENBLAS_NUM_THREADS=2 "$P" assess.py small queue1
"$P" pattern_check.py
"$P" bundle.py
```

`assess.py queue1` restricts every output to the 176 requests in `full-queue-1`. `assess.py small` uses only the earlier 8, 16 and 32. Each run writes separate summary tables, checks the exact set of request IDs, independently reconstructs counts by layer and step, and verifies the saved replay fixtures. The main tables use `results/queue1`. `results/int4` is the earlier, short control and the long prefill tests.

With the two summaries and traces already in place, run just `"$P" pattern_check.py` after sourcing `env.sh` to regenerate the [workload checks](PATTERNS.md) in `results/patterns`. This reads the 176 queue requests and 56 earlier requests on CPU.

`route-data.zip` includes the summaries, per-step counts, route fixtures, their loader and a checksum manifest. Original prompts, generated text, raw vocabulary IDs, logs and model weights are excluded. Run the included scripts in a separate copy to avoid replacing the published data when collecting a new trace.

## Recreate the local runtime

This host uses the adjacent `vllm-rdna3-nvfp4` checkout at `591087e9addd6ab73c4d4f2caf384af4c21b3f33`. The build uses that tree's locked Pixi environment, the matching cached Triton kernels under `.deps/triton_kernels-src`, ROCm 10.1 and gfx1151. The installed extensions are local build products. The install step probes the staged binaries and backs up all five local copies before replacing them. Run this step only to rebuild the native objects. It changes the local vLLM environment.

```bash
here="$PWD"
tree="$(cd ../../../../vllm-rdna3-nvfp4 && pwd)"
(cd "$tree" && pixi run --locked bash "$here/build_native.sh")
bash install_native.sh
source ./env.sh
(cd "$VLLM_TREE" && "$P" -m pytest -q tests/kernels/quantization/test_rocm_skinny_gemms.py -k test_rocm_wvsplitk_kernel)
```

`probe_native.py` records checksums for the loaded dense and MoE objects. The capture checks both against `results/native.json`, checks the ROCm op namespace and requires the shape-aware skinny GEMM dispatcher. The model is loaded from the checkout with `PYTHONPATH`. The older standalone `_rocm_C` wheel is excluded.

## Recreate the input data

The pinned weights take about 140 GB on disk. The Hugging Face cache is shared and reused. Run downloads in a fresh shell before sourcing the offline environment. Preserve the dataset `inputs/*-meta.json` manifests to pin each source file and digest. The long code prompts use this Python installation's standard-library text. Regenerate the plans locally and compare their hashes with the recorded ones below.

```bash
mkdir -p inputs results logs
python_path="$(cd ../../../../vllm-rdna3-nvfp4 && pwd)/.venv/bin/python"
"$python_path" download.py
"$python_path" download_experts.py
"$python_path" datasets_fetch.py
source ./env.sh
"$P" verify_files.py
"$P" verify_checkpoints.py
"$P" prompts.py
"$P" full_prompts.py
sha256sum inputs/plan.json inputs/full-plan.json
```

| Input | SHA-256 |
| --- | --- |
| `plan.json` | `e73586082ca14b9005229d62f2d8adba4f25736dfc9d3f54492eae55909a23f6` |
| `full-plan.json` | `c865a25562745fc88cc7708550bc767fa01f379b65498e9d3fca8c1957b8bc9d` |

## New inference

Use one process at a time on the GPU. The primary run uses `max_tokens=65536` for each request. The short control contains the original capped experiment, long prefills and short reasoning checks. Both use the source model's tokenizer and explicit stop IDs. Completed submission manifests are reused. Keep `runs` and `results` from different experiments in separate working copies. At a fixed seed, changes to batching, hardware or numeric kernels can still change the generated histories.

```bash
source ./env.sh
"$P" -u full_run.py --tags full-08 full-16 full-32 full-queue-1 > logs/full.log 2>&1
"$P" -u run.py > logs/main.log 2>&1
```

The explicit tags stop at the assessment point. The full plan also defines `full-queue-2`, which was held. `run.py --pair` and `pairs.py` provide optional precision controls. They were not used for this assessment. Their full-plan mode expects both queues. This study used INT4 expert weights and has no paired BF16 routing result.

The trace files contain the actual input tokens. Keep them local if only route statistics or replay fixtures are needed. For kernel timings using these assignments, see [the scheduling experiment](../../bf16-expert-ownership/08-counted-decode/README.md).
