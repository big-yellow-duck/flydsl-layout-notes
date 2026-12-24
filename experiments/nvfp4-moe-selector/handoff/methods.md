## What the measurements include

All timings are per routed expert layer on one Radeon 8060S (gfx1151). HIP graphs start with resident BF16 hidden states, native packed NVFP4 checkpoints, expert IDs and coefficients. They cover the palette, any route worklists, gate/up, activation, down, weighting and reduction. They exclude router scoring, JIT compilation, allocations, and the rest of the model. All candidates for a case use identical inputs. Graph order alternates and an untimed replay precedes every HIP event pair. Small synthetic cases cycle through separate weight banks to touch at least 64 MiB per graph.

The primary grid repeats the [original 70 inputs](samples.jsonl). It compares both unforced selectors in the same process, sharing the output and scratch allocation. The [validation table](results/validation.csv) includes fresh uniform draws, expert-biased scores and recorded top-k replays with separately allocated scratch. Each biased draw adds a fixed vector of expert preferences to independent standard normal scores before top-k. These scores are synthetic. The Qwen4 traces come from the [INT4 routing study](../qwen4-bf16-comparison/routing/replays/). They exercise the same expert geometry. The Qwen3 traces use NVFP4 routing. Trace replay uses synthetic weights and activations. The [checkpoint run](results/checkpoints.csv) uses actual layer inputs and weights.

The synthetic Inkling sweep keeps both SiTU caps at 7 for comparability with the earlier sweep. The checkpoint run reads the caps supplied by the model. The Gemma4 measurements cover its routed experts with tanh GELU. The parallel dense path is outside the measurement.

Each graph is replayed with all routes invalid, one overloaded expert, a nearly full descriptor list, mixed invalid and repeated IDs, then the original IDs. Both scratch buffers and the output are filled with NaNs before each replay. The audit reconstructs route and tile counts from the histogram. The final unchanged-input replay is used for timing.

Latency saved is 100 × (1 − median after / median before). Positive values indicate faster execution. The CSV also gives the median of per-pair savings, an order-statistic interval for that median, and the number of pairs won. The interval describes run stability on one device. Successive observations may be correlated. The [roof model](README.md#reading-the-roof) recomputes the dot and WMMA portions for each configuration. A roof fraction is a model of useful work. The [hardware counters](results/tuned-counters.csv) are measured separately.

## Reproduction

Run the GPU commands from the sibling vLLM worktree in an active ROCm environment. The tuning run used CPython 3.14, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and FlyDSL 0.4.1. The [reference loader](reference.py) copies only the backend Python files to a temporary package, applies [the reverse diff](previous.patch) there, and verifies their SHA-256 digests against the baseline. The environment variable `NVFP4_BASE` can point directly to an original backend directory. The recorded suite expects the local Qwen3 captures under `../.tuning/nvfp4-moe`. Both checkpoint runs use the offline snapshots in `HF_HOME`. Set `PYTHONPATH` to include the worktree if using a separate environment.

```bash
export FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6 VLLM_TARGET_DEVICE=rocm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
p=../flydsl-layout-notes/experiments/nvfp4-moe-selector
out=$(mktemp -d)
python "$p/sweep.py" "$out/screen.jsonl"
python "$p/boundaries.py" "$out/edges.jsonl"
python "$p/verify.py" "$out/primary.jsonl" primary --stress --rounds 48
for suite in holdout biased; do
    python "$p/verify.py" "$out/$suite.jsonl" "$suite" --stress --independent
done
python "$p/verify.py" "$out/recorded.jsonl" recorded --stress --independent --changed-only
python "$p/checkpoint.py" Qwen3 "$out/Qwen3.jsonl" 128 192 256 384 512 768 1024 1536 --rounds 16 --check-token
python "$p/checkpoint.py" Inkling "$out/Inkling.jsonl" 1 2 4 8 16 32 54 64 128 192 512 768 1024 2048 --rounds 16 --check-token
python "$p/profile_grid.py" "$out/screen-counters.json.gz" --screen "$out/screen.jsonl"
python "$p/profile_grid.py" "$out/tuned-counters.json.gz"
```

To audit the saved measurements and regenerate the tables and chart on CPU, run `python "$p/outcomes.py"` and `python "$p/comparison.py"`. To use a fresh run, copy both counter archives into `"$p/results/"` and pass `--pack "$out"` to `outcomes.py`. The script checks each source fingerprint, both sets of route counts and calibration metadata. The compressed [validation data](results/validation.json.gz) preserves the timing pairs, route histograms, numerical checks and configurations.
