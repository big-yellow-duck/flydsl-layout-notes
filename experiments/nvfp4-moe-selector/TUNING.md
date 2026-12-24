# NVFP4 MoE selector tuning — handoff

Status: **WIP**, 2026-12-24. Work is split across the vLLM fork and this notes repository.

## Where the work lives

| Repo | Ref | What it contains |
| --- | --- | --- |
| `big-yellow-duck/vllm` | `rdna3-nvfp4-moe` at `d6a70f3a8` | Latest pushed production selector and kernels. Commit message: `[ROCm] Tune RDNA 3 NVFP4 MoE dispatch and prefill kernels`. |
| `big-yellow-duck/flydsl-layout-notes` | `main` at `61cf2a7` | Lesson 12 synced with the production selector, baseline data and tuning harness, and this handoff. |

The separate `rdna3-nvfp4-moe-upstream` worktree / PR #77101 is still at the older `dfc480683` state and does not include this work.

Environment used for the measurements: AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, CPython 3.14 for the tuning run (lesson scripts work in the notes Pixi Python 3.12 environment).

## Current production selector

`vllm/model_executor/layers/fused_moe/experts/rdna3_nvfp4/selector.py` uses a frozen `ShapeConfig` per `(H, I, E, top_k)` geometry on `gfx1151`; all other devices and unlisted shapes use `(3, 12, 128, 512, 1536)`.

- `limits` are inclusive token limits for `DIRECT`, `STRIPS`, `BATCHED`, `MIXED`, `MEDIUM`; later tokens use `LONG`.
- `mixed_rows=48` means MIXED gives busy experts (more than four routes) 48-row WMMA tiles and keeps ≤4-route experts on dot products.
- `wave_gate_limit` makes LONG use a 48-row wave gate before cooperative staging.
- `gate_steps`, `down_steps`, `batched_steps` choose the K16 groups per dot lane (`dot_layout` checks that `steps * 16` divides K).

| Shape | H | I | E | top-k | limits | LONG wave gate | coop rows | gate/down/batched steps |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Qwen4 | 2048 | 512 | 256 | 8 | `(3, 12, 128, 512, 639)` | 2048 | 128 | 4 / 4 / 4 |
| Qwen3 | 2048 | 768 | 128 | 8 | `(3, 12, 104, 256, 319)` | 1280 | 128 | 4 / 4 / 4 |
| Qwen3.8 | 2560 | 640 | 512 | 10 | `(3, 12, 63, 192, 1023)` | 2304 | 64 | 1 / 2 / 4 |
| Inkling 2 | 2304 | 1152 | 128 | 8 | `(2, 8, 20, 96, 448)` | 1280 | 64 | 1 / 2 / 1 |
| Gemma4 | 2816 | 704 | 128 | 8 | `(3, 12, 48, 96, 255)` | 1280 | 64 | 1 / 1 / 1 |

Other tuned entries in the file: `(2048,512,256,2)`, `(2048,512,256,16)`, `(2048,512,512,8)` keep their original limits and default settings.

`ShapeConfig.gate_rows`: `BATCHED`/`MIXED` use `DOT_ROWS=4`; other non-LONG schedules use 0. `LONG` uses 48 when `tokens <= wave_gate_limit`, otherwise `cooperative_rows` when `routes <= 128 * experts`, else 96.

## Measurement and reproduction

Read [methods.md](handoff/methods.md) and [decisions.md](handoff/decisions.md) for the measurement details and rejected experiments. The short version:

- Per routed expert layer on one Radeon 8060S; HIP graphs include palette, worklist, gate/up, activation, down, weighting and reduction; exclude router scoring, compilation and allocations.
- Paired comparisons alternate graph order and reuse inputs on both sides.
- The baseline is reconstructed by [reference.py](reference.py) from the current backend using reverse patch [previous.patch](previous.patch), checked against the digests in `samples.jsonl`.
- **Important:** `previous.patch` is a reverse patch from `d6a70f3a8` to the pre-tuning baseline. Applying a new candidate (such as `handoff/next.patch`) in the same checkout breaks `reference.baseline()`. Keep a clean `d6a70f3a8` worktree or save a baseline backend directory and pass it via `NVFP4_BASE`.

Baseline sweep commands are in [README.md](README.md). The full tuning suite from the thread:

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

## Current standing vs baseline

### Fresh full primary grid (`handoff/primary-current.jsonl` / `.csv`)

Production `d6a70f3a8` vs pre-tuning baseline, fresh 70-case paired run with 16 stressed rounds, all cases passed replay/numerical checks (max relative L2 ~7.2e-4):

- 42/70 cases changed dispatch or tile/dot layout; **39/42 faster**.
- Median saving among changed cases **+4.97%**; mean saving across all 70 **+3.48%**.
- Mean roof-model fraction **71.7% → 74.2%**.
- Regressions: **Qwen3.8 M=4096 -1.97%**, **Inkling M=1024 -4.46%**, **Inkling M=2048 -0.59%**.

| Model | Changed | Median saved (changed) | Best cases | Roof mean |
| --- | ---: | ---: | --- | ---: |
| Qwen4 | 4/14 | +5.20% | M=256 +7.74%, M=512 +7.05% | 71.1 → 71.9% |
| Qwen3 | 4/14 | +8.63% | M=512 +14.30%, M=256 +10.88% | 70.2 → 71.5% |
| Qwen3.8 | 11/14 | +2.76% | M=1 +6.62%, M=2048 +6.32% | 77.2 → 78.7% |
| Inkling 2 | 11/14 | +4.31% | M=1 +12.90%, M=2 +6.86% | 73.2 → 75.7% |
| Gemma4 | 12/14 | +10.34% | M=512 +23.87%, M=2 +15.66% | 66.7 → 73.1% |

### Real checkpoint layers (`handoff/compare_Qwen3.jsonl`, `handoff/compare_Inkling.jsonl`)

- Qwen3 (48 layers, 8 rounds): all 9 tested lengths faster, M=128 +19.8%, M=192 +10.3%, M=256 +11.7%, M=320 +11.6%, M=384 +14.7%, M=512 +18.4%, M=768 +2.7%, M=1024 +3.2%, M=1280 +3.6%; relative L2 <7.7e-4.
- Inkling 2 (44 layers, 8 rounds): M=16 +2.9%, 32 +6.4%, 40 +9.0%, 54 +4.6%, 64 +4.9%, 128 +7.1%, 192 +9.7%, 512 +1.0%, 768 +2.9%, 1024 +2.9%, 1280 +0.7%.
- Note the Inkling M=1024 discrepancy: the real checkpoint improved +2.9%, while the uniform synthetic primary grid regressed -4.46%. Routing/activation distribution matters; do not tune Inkling's LONG threshold using only one synthetic grid.

## In progress: `next.patch` candidate

`handoff/next.patch` is a clean patch against `d6a70f3a8` (five files: `selector.py`, `workspace.py`, `schedule.py`, `launch.py`, `cooperative.py`). Apply in a separate branch/worktree, not the baseline-reference checkout.

What it changes:

- Replaces `wave_gate_limit`/`cooperative_rows` with a `long_gate` tuple of `GateTile(through, rows, wave_tail=False)` entries.
- Adds `wave_tail`: for a LONG gate with a remainder ≤48 rows, `schedule.py` emits those rows into a separate `short_gate` descriptor list; `workspace.py` reserves an extra counter and `(E, 3)` descriptor buffer; `launch.py` runs a 48-row wave kernel for the tail after the cooperative gate.
- Qwen3.8 preset becomes `GateTile(2304, 48)`, `GateTile(3327, 64)`, `GateTile(8192, 96, wave_tail=True)`.
- Inkling becomes `GateTile(1280, 48)`, `GateTile(2048, 64)`.
- Gemma4 becomes `GateTile(1280, 48)`, `GateTile(2048, 64)`.
- Qwen3/Qwen4 presets are equivalent to the current production policy.
- `cooperative._row_waves` becomes `4 if height >= 128 else 2`.

Smoke test result (`handoff/tail_smoke.log`; **candidate vs pre-tuning baseline**, NOT vs current production; 6 rounds, stress + independent; identical outputs, all stress checks passed):

| Model | M | Baseline µs | Candidate µs | Saved |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 | 3328 | 15,796.7 | 14,399.2 | 8.85% |
| Qwen3.8 | 4096 | 18,105.3 | 16,958.6 | 6.33% |
| Qwen3.8 | 8192 | 31,720.8 | 29,964.0 | 5.54% |
| Qwen3.8 | 2305 | 12,183.5 | 11,967.2 | 1.78% |
| Qwen3 | 512 | 3,233.7 | 2,767.2 | 14.43% |
| Qwen4 | 256 | 2,117.5 | 2,025.3 | 4.36% |
| Inkling | 64 | 1,654.1 | 1,593.0 | 3.70% |
| Gemma4 | 2048 | 8,007.1 | 7,950.8 | 0.70% |

The candidate is **not committed to vLLM and not fully validated**. It targets the Qwen3.8 large-prefill regression, but `combo.jsonl` shows g96t48/tail variants can lose ~1–3% on some uniform Qwen3.8 5.1k–6.4k draws (while winning on biased draws and 3.3k–4.9k uniform); the threshold window needs a full validation pass before promotion.

## Pending tuning findings (raw data in `handoff/`)

- `combo.{jsonl,log,py}` — Qwen3.8 2304–8192, uniform + biased, variants of gate height 64/96/128 + 48-row tails and down 96-row tiles. 44 cases.
- `gates2.{jsonl,log,py}` — broad gate height/tail screen (768–8192, all five models). 114 cases.
- `wide.{jsonl,log,py}` — wider gate 192/256 and down 96/128 screen at larger batches. 106 cases.
- `middle.{jsonl,log,py}` — Gemma4/Inkling mid-size 640–3072 threshold and tail-hybrid screen. 74 cases.
- `panels.py` — last sweep failed before producing results: assertion `bm*steps % nt == bn*steps % nt == 0` in the panel edit builder for some `(proj, bn, bk)` combinations (`chain5.log`). Fix the valid-combination filter or drop unsupported panels before rerunning.
- Rejected/negative experiments are recorded in `decisions.md`: 32-row MEDIUM alternative, down K-window changes, separate short queue for both partial projections, and alternate reduction widths did not hold up.

## Still missing / next steps

1. Apply `handoff/next.patch` on a fresh `rdna3-nvfp4-moe` branch from `d6a70f3a8`; run the vLLM focused tests (`tests/kernels/quantization/test_nvfp4_emulation.py -k rdna_nvfp4_moe`, Inkling tests) and fix any failures.
2. Run the full `verify.py` suites (`primary`, `holdout`, `biased`, `recorded`, `edge_*`) plus checkpoint runs for the candidate. Our `primary-current.jsonl` is only the production baseline candidate; it is not the candidate result.
3. Resolve the Qwen3.8 5.1k–6.4k window and Inkling M=1024 synthetic-vs-checkpoint mismatch before changing production presets.
4. Fix and rerun `panels.py`; it has no measurements yet.
5. Generate the missing final artifacts that `outcomes.py`/`report.py` expect: `results/validation.json.gz` and `.csv`, `results/checkpoints.csv`, `results/validation.csv`, `results/stages.csv`, `results/tuned-counters.csv`, and the search archive (the archive builder/partial data lived in `/tmp/tmp.dVRtfc3TxR` and was not completed in this repo). `results/screen-counters.json.gz` exists.
6. After promoting any selector change: update `previous.patch` (it must continue to reverse the new production files to the pre-tuning baseline), sync lesson 12 `solution.py`/`practice.py` in this repo with the same `ShapeConfig` rules, and update `handoff/` status here.

## Handoff file map

- `handoff/next.patch` — pending candidate diff vs `d6a70f3a8`.
- `handoff/primary-current.{csv,jsonl}` — fresh 70-case production-vs-baseline results.
- `handoff/compare_{Qwen3,Inkling}.jsonl` — real checkpoint layer comparisons.
- `handoff/tail_smoke.log` — candidate smoke results.
- `handoff/decisions.md`, `handoff/methods.md` — detailed design/rejected trials and measurement/reproduction notes.
- `handoff/{gates2,wide,middle,combo}.{jsonl,log,py}` — pending large-prefill/mid-size screens.
- `handoff/{panels,build_tail,tail_smoke,helpers,warm,score,tail_reports}.py` — temporary experiment scripts for reference (they assume the original `/tmp/tmp.dVRtfc3TxR` layout with a `baseline/` package and `pre_tail/` snapshot).
- The original `/tmp/tmp.dVRtfc3TxR` workspace also had variant directories, logs and the experimental `next/` package; they are not portable and are not all copied. The raw JSONLs and `next.patch` / `build_tail.py` are sufficient to reconstruct the pending experiments on the next machine.
