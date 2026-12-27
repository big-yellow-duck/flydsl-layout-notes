# NVFP4 MoE selector tuning — handoff

Status: **WIP**, 2026-12-24. Work is split across the vLLM fork and this notes repository.

## Where the work lives

| Repo | Ref | What it contains |
| --- | --- | --- |
| `big-yellow-duck/vllm` | `rdna3-nvfp4-moe` at `052bfa2f7e` (local; pushed parent `d6a70f3a8`) | Latest production selector and kernels. `d6a70f3a8` is `[ROCm] Tune RDNA 3 NVFP4 MoE dispatch and prefill kernels`; `d2b8e09f98` adds the selector-only retune below; `052bfa2f7e` prunes the cooperative-row knob. |
| `big-yellow-duck/flydsl-layout-notes` | `main` at `61cf2a7` | Lesson 12 synced with the production selector, baseline data and tuning harness, and this handoff. |

The separate `rdna3-nvfp4-moe-upstream` worktree / PR #77101 is still at the older `dfc480683` state and does not include this work.

Environment used for the measurements: AMD Radeon 8060S (`gfx1151`), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, CPython 3.14 for the tuning run (lesson scripts work in the notes Pixi Python 3.12 environment).

## Current production selector

`vllm/model_executor/layers/fused_moe/experts/rdna3_nvfp4/selector.py` uses a frozen `ShapeConfig` per `(H, I, E, top_k)` geometry on `gfx1151`; all other devices and unlisted shapes use `(3, 12, 128, 512, 1536)`.

- `limits` are inclusive token limits for `DIRECT`, `STRIPS`, `BATCHED`, `MIXED`, `MEDIUM`; later tokens use `LONG`.
- `mixed_rows=48` means MIXED gives busy experts (more than four routes) 48-row WMMA tiles and keeps ≤4-route experts on dot products.
- `wave_gate_limit` makes LONG use a 48-row wave gate before cooperative staging.
- `cooperative_route_limit` overrides the route count that keeps the fixed 128-row cooperative gate (zero means `128 * experts`); above it LONG uses `large_rows` (default 96).
- `gate_steps`, `down_steps`, `batched_steps` choose the K16 groups per dot lane (`dot_layout` checks that `steps * 16` divides K).

| Shape | H | I | E | top-k | limits | LONG wave gate | large rows | route limit | gate/down/batched steps |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Qwen4 | 2048 | 512 | 256 | 8 | `(3, 12, 128, 512, 639)` | 2048 | 96 | 36608 | 4 / 4 / 4 |
| Qwen3 | 2048 | 768 | 128 | 8 | `(3, 12, 104, 256, 319)` | 1280 | 96 | 128 × E | 4 / 4 / 4 |
| Qwen3.8 | 2560 | 640 | 512 | 10 | `(3, 12, 63, 256, 1023)` | 2304 | 96 | 128 × E | 1 / 2 / 4 |
| Inkling 2 | 2304 | 1152 | 128 | 8 | `(2, 8, 20, 96, 448)` | 1280 | 128 | 128 × E | 1 / 2 / 1 |
| Gemma4 | 2816 | 704 | 128 | 8 | `(3, 12, 48, 96, 255)` | 1280 | 96 | 128 × E | 1 / 1 / 1 |

Other tuned entries in the file: `(2048,512,256,2)`, `(2048,512,256,16)`, `(2048,512,512,8)` keep their original limits and default settings.

`ShapeConfig.gate_rows`: `BATCHED`/`MIXED` use `DOT_ROWS=4`; other non-LONG schedules use 0. `LONG` uses 48 when `tokens <= wave_gate_limit`, otherwise the fixed 128-row cooperative gate when `routes <= cooperative_route_limit or 128 * experts`, else `large_rows`.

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

## Local selector-only retune (2026-12-24, current machine)

Continued the selector-only tuning on the same Radeon 8060S (`gfx1151`, FlyDSL
0.4.1, PyTorch 2.13.0+rocm10.1.0, CPython 3.14). No kernel files or new variants
were changed. The `torch.cuda.Event` timer returned zero/negative values in this
boot, so the measurements below used interleaved wall-clock timing of 40 ms
graph-replay batches, 24–32 paired rounds per case, with all replay/stress checks
passing. The selector changes are in `selector.py`, synced to lesson 12
`solution.py`/`practice.py`, and `previous.patch` was regenerated to reverse the
new production files to the original pre-tuning baseline.

Accepted changes (paired median saving, candidate vs preceding production):

| Shape | Change | Cases | Saving (uniform / biased) | Paired wins |
| --- | --- | --- | --- | --- |
| Qwen3.8 | MIXED upper limit 192 → 256; `cooperative_rows` 64 → 128 | M=256 | +2.51% / +2.73% | 22/24 / 24/24 |
| Qwen3.8 | `cooperative_rows` 64 → 128 | M=4096 | +5.66% / +4.87% | 24/24 / 24/24 |
| Inkling 2 | `cooperative_rows` 64 → 128 | M=2048 | +6.00% / +5.31% | 24/24 / 23/24 |
| Inkling 2 | also `large_rows=128` | M=4096 | +0.86% / +2.15% | 21/24 / 24/24 |
| Inkling 2 | `large_rows=128` | M=8192 | +1.01% / +0.80% | 16/24 / 16/24 |
| Qwen4 | `cooperative_route_limit=36608` (128-row gate through M=4576, then 96) | recorded M=4201–4552 | +1.56% to +2.38% | 23–24/24 |
| Qwen4 | same | synthetic M=4352 | +1.55% / +1.89% | 18/24 / 21/24 |

Profiler guidance (`rocprofv3 --selected-regions`, `FETCH_SIZE`,
`SQ_WAVES_sum`, `SQ_INSTS_ALL_sum`):

- Qwen3.8 M=4096, gate stage: `FETCH_SIZE` fell from ~7.8–8.5M KiB with coop64
  to ~1.5M KiB with coop128, and `SQ_INSTS_ALL_sum` from ~711–769M to ~414–417M
  (warmed reps), while down/tail counters stayed unchanged. This explains the
  ~5% latency gain.
- Inkling M=2048, gate stage: `FETCH_SIZE` fell from ~1.35–1.55M KiB to
  ~0.685–0.700M KiB and instructions from 357.6M to 288.1M. At M=4096 the 128-row
  gate trades ~20% more fetch requests for ~2.6% fewer instructions, matching the
  smaller latency gain there.
- Qwen4 M=4352, gate stage: `FETCH_SIZE` fell from ~0.69–0.92M KiB to ~0.59M
  KiB with slightly fewer instructions; the recorded benefit is concentrated in
  the 4.2–4.55k range, while M ≥ 5120 stayed neutral with the 96-row fallback.
- Rejected selector-only alternatives on this machine: 192-row cooperative gate
  without the kernel row-wave change (much slower), 32-row MIXED (`mixed_rows=32`
  lost ~17%), Qwen3.8 `batched_steps=1` (uniform wins up to 2.7%, biased losses
  up to 5.9%), and extending Qwen3/Qwen3.8/Gemma4 large-batch gate rows beyond 96.
- Verification: vLLM selector unit test (`rdna_nvfp4_moe_shape_selection`)
  passed, lesson 12 `solution.py` passed (`Exercise passed: expert 2 tail 17 ->
  16`), lesson style check passed, and stress/replay checks on all changed model
  grids passed with max relative L2 ≤ 3.8e-4.

### Full primary roof re-measurement against the 85–95% target

Re-ran all 70 primary cases comparing the original pre-tuning baseline with the
updated selector in the same process (`handoff/roof-retune.jsonl`, 16 paired
rounds per case, 30 ms wall-clock batches, output check on every case). To keep
the calibrated roof comparable to `baseline.csv`, timing ratios against the
baseline were applied to its recorded medians and recomputed with the same roof
model.

| Metric | Baseline | Updated selector | Target |
| --- | ---: | ---: | ---: |
| Mean roof reached, all 70 cases | 71.72% | **74.47%** | 85–95% |
| Median roof reached | 74.50% | 79.13% | 85–95% |
| Qwen4 mean | 71.13% | 71.73% | |
| Qwen3 mean | 70.26% | 72.47% | |
| Qwen3.8 mean | 77.07% | 78.66% | |
| Inkling 2 mean | 73.42% | 75.85% | |
| Gemma4 mean | 66.73% | 73.61% | |

The selector is already at the empirical ceiling of the six existing schedules:
optimistically recombining the fastest forced schedule per case from the 70-case
schedule screen raises the mean roof estimate only from 74.47% to **at most
~74.8%** (extra saving 0.21–0.95% mean per model; only 1–5 cases per model
differ by >1%; some of those alternatives are already captured by the updated
gate configs). Gate-height
variants for the affected shapes were also measured above: `cooperative_rows`
32/64/96/128/160/192/224/256 and MIXED rows 16/32/48/64, plus 1/2/4/8 K16 steps;
none closes the gap. Reaching 85–95% mean roof requires ~12–22% lower latency
across the mid/large batches, which is kernel-limited (weight-panel re-fetches,
MEDIUM/LONG row padding and fill), not selectable among the current variants.
Remaining apparent regressions are not selector-fixable without a trade-off:
Inkling M=1024 synthetic uniform prefers 128-row cooperative (+8.3%) but the real
checkpoint prefers the current 48-row wave gate (+2.9%), and Qwen3/Qwen4/Gemma4
large-batch deltas have identical layouts (kernel-version/timing noise).

### Selector pruning review (2026-12-25)

Pruned `ShapeConfig.cooperative_rows` from the selector: every tuned shape now
uses the fixed 128-row cooperative gate. The only non-default user was Gemma4
(`cooperative_rows=64`); robust 16-round checks from M=1296 through M=2048 show
the fixed 128-row gate is faster on both distributions (+4.68% uniform / +0.68%
biased at 1296; +2.77–3.71% uniform / +0.66–1.15% biased at 1344–1536; +1.17–
1.91% uniform / +0.20–0.85% biased at 1792–2048; 9–16/16 paired wins). Explicit
`cooperative_rows=128` lines on Inkling 2 and Qwen3.8 were redundant and removed
with the field. `ShapeConfig.gate_rows` now returns the literal 128.

Remaining pruning candidates and measured trade-offs:

| Item | Users | Cost to remove | Recommendation |
| --- | --- | --- | --- |
| `cooperative_rows` | eliminated | 0 (Gemma4 improves) | **Pruned** |
| `cooperative_route_limit` | Qwen4 only (`36608`) | loses +1.6–2.4% recorded M=4201–4552 and +1.6–1.9% M=4352 | Keep; one-shape knob, high value |
| `large_rows` | Inkling only (`128`) | loses +0.9–2.2% M=4096 and +0.8–1.0% M=8192 | Keep, or fold into `cooperative_route_limit` with an unbounded sentinel if minimizing fields |
| `mixed_rows` | 16 default vs 48 tuned | 48 is required for MIXED ranges (4–11% gains); 16 is asserted for fallback | Keep |
| `batched_steps` | differs from `gate_steps` only on Qwen3.8 | Qwen3.8 BATCHED gains up to +2.7% uniform but loses up to −5.9% biased | Keep |
| legacy limits-only entries | `(2048,512,256,2/16)`, `(2048,512,512,8)` | reverts their token cutoffs to default; documented in lesson 11, not covered by selector retune | Keep unless those shapes are dropped |
| six `Schedule` members | all used across token ranges | large regressions in their ranges | Keep |

### Per-variant config usage and merge review (2026-12-25)

`ShapeConfig` fields consumed by each of the six `Schedule` variants:

| Variant | ShapeConfig fields actually consumed | Extra fields ignored by this variant |
| --- | --- | --- |
| `DIRECT` | `limits`, `gate_steps`, `down_steps` | `mixed_rows`, `wave_gate_limit`, `cooperative_route_limit`, `large_rows`, `batched_steps` |
| `STRIPS` | same as `DIRECT` | same |
| `BATCHED` | `limits`, `batched_steps` | `mixed_rows`, `gate_steps`, `down_steps`, `wave_gate_limit`, `cooperative_route_limit`, `large_rows` |
| `MIXED` | `limits`, `mixed_rows`, `gate_steps` | `down_steps`, `batched_steps`, `wave_gate_limit`, `cooperative_route_limit`, `large_rows` |
| `MEDIUM` | `limits` only (fixed 48-row tiles, `gate_rows=0`) | all seven tuning fields |
| `LONG` | `limits`, `wave_gate_limit`, `cooperative_route_limit`, `large_rows` | `mixed_rows`, `gate_steps`, `down_steps`, `batched_steps` |

Every field is consumed by at least one variant, so none is globally dead.
Per-shape non-default values are all active: `mixed_rows=48` on all five tuned
shapes, `wave_gate_limit` on all five, `gate_steps` on Qwen3.8/Inkling/Gemma4,
`down_steps` on Qwen3.8/Inkling/Gemma4, `batched_steps` on Inkling/Gemma4,
`large_rows=128` only on Inkling, and `cooperative_route_limit=36608` only on
Qwen4. `WorkspacePlan` still computes `gate_dot`/`down_dot` for MEDIUM/LONG even
though those launches do not use them; that is unused plan metadata, not a
selector value.

Candidate schedule-variant merges were measured directly (paired 24-round wall
batches; positive/negative is the regression from replacing the named variant
with the other across its active range):

| Merge candidate | Worst regression | Result |
| --- | --- | --- |
| `DIRECT` → `STRIPS` | −1.85% (Qwen3.8 M=3), −1.73% Qwen3 M=3, −1.50% Qwen4 M=1 | Fails 1% bar (closest); reverse direction loses up to ~10% at M=8 |
| `MEDIUM` → `MIXED` | −1.94% Qwen3 M=288, −1.58% Qwen3.8 M=512, −1.31% Qwen4 M=600; Inkling M=128 −0.47%, M=256 −1.00%, Gemma4 M=128 −0.65% | Fails 1% bar; reverse (MIXED→MEDIUM) loses up to 7.2% |
| `BATCHED` → `MIXED` | −5.08% Qwen4 M=64, −4.9% Qwen3 M=64 | Fails 1% bar; reverse loses up to 63% |
| `MIXED` ↔ `LONG` | 15%+ | Fails |
| `MEDIUM` ↔ `LONG` | 8.2%+ | Fails |

No two schedule variants can be merged with a ≤1% worst-case regression on the
measured cases. If the tolerance were relaxed to 2%, `DIRECT` could fold into
`STRIPS` (worst −1.85%) and `MEDIUM` into `MIXED` (worst −1.94%); at the
requested 1% threshold all six variants stay.

### Can selector tuning recover the 2% merges?

**`DIRECT → STRIPS`:** no. Sweeping every `gate_steps`/`down_steps` combination
in {1,2,4,8} per shape over the direct token range (24-round paired checks;
earlier 4-round screen across all 16 combinations) showed the current steps are
already the best; the residual losses remain −1.4% to −1.77% on Qwen4/Qwen3/
Qwen3.8 M=1–3 (Inkling −0.86%, Gemma4 −0.87%). Nothing in the existing selector
config removes that gap.

**`MEDIUM → MIXED`:** changing existing knobs can remove the loss on one range
but breaks another because `gate_steps` is shared by `DIRECT`/`STRIPS`/`MIXED`:

| Shape | Merge attempt with tuned config | Result |
| --- | --- | --- |
| Qwen3.8 | `gate_steps=4` fixes merged MEDIUM range (M=512 −0.43%, M=640–1023 within ±0.5%) | regresses existing MIXED M=64/128 by −1.68%/−1.76%; `mixed_rows=16/32` fails old range and high tokens |
| Qwen3 | `gate_steps=16` fixes M=288 (−0.77%) | hurts existing MIXED/tiny (gate8 at M=128 −4.24%); alternative target LONG loses −2.8% on biased M=288 |
| Inkling 2 | default merged passes most points, but uniform M=160 is −1.58%; `gate_steps=2` fixes 160 (−0.50%) | hurts tiny/old MIXED M=1 −5.03%, M=8 −2.85%, M=32 −1.33% |
| Qwen4 | `gate_steps=8` fixes merged M=600 (−0.68%) | hurts existing MIXED M=256 by −4.65%; **alternative merge target LONG** passes M=513–639 uniform/biased and recorded M=632 (worst −0.98%, thin margin) |
| Gemma4 | default config | passes sampled M=97–255 uniform (±0.97%, worst −0.80%) and biased (+2.69% to −0.30%) |

With static per-shape configs, neither merge can be fixed globally under 1%.
Gemma4 can cleanly merge MEDIUM into MIXED; Qwen4 is borderline-viable by
routing MEDIUM into LONG; Qwen3, Qwen3.8 and Inkling still need MEDIUM. A true
global MEDIUM elimination would require a token-regime-dependent MIXED step
configuration (not present in the current one-config-per-shape selector).

### Kernel strategy review for better merge variants (2026-12-25)

**MIXED + MEDIUM.** Both already run the same `_wave_impl` kernel in
`grouped.py`; they differ only in plan/launch composition:

* `MEDIUM` builds one 48-row descriptor list, runs wave gate, then wave down
  with `JOIN=False`.
* `MIXED` splits experts with ≤4 routes (`_dot_rows` in `schedule.py`) into a
  second `light` list (`workspace.py:55`), launches `_launch_wave_impl` for busy
  gate tiles (`launch.py:207`), then a second `_launch_dot_gate_impl` for light
  gate tiles (`launch.py:230`), and runs down with `JOIN=True` (`grouped.py:228`)
  to branch over both lists.

The measured merge loss is dominated by the extra dot-gate grid, not the dot
math. `_launch_dot_gate_impl` launches
`CAPACITY * ceildiv(N, WAVE // SUB)` workgroups (`dot.py:292`), where
`CAPACITY = min(routes, experts)` from `workspace.py:55`. At Qwen3.8 M=512,
gate_steps=1 launches `512 * 640 = 327,680` workgroups while only ~15 light
experts exist (>97% empty workgroups). Increasing gate_steps to 4/16 shrinks
the grid and recovered most of the merge loss (Qwen3.8 −1.67% → −0.43% at
gate_steps=4; Qwen3 −1.60% → −0.77% at gate_steps=16; Qwen4 −1.66% → −0.68% at
gate_steps=8; Inkling M=160 −1.58% → −0.50% at gate_steps=2). Those same step
changes hurt the old MIXED/tiny ranges only because the step field is shared.

Kernel opportunities, highest leverage first:

1. **Persistent/capped dot-gate grid.** Let each workgroup loop over several
   `light` descriptors (`tile`, `tile + CAP`, ...) instead of launching
   `CAPACITY * columns` blocks. Keep a fixed grid cap chosen from CU count/token
   regime (e.g. 64–128 tile slots) and loop for worst-case light counts. This
   removes >90% of empty workgroups without changing gate math, and should let
   MIXED cover the old MEDIUM ranges inside 1%.
2. **Unified adaptive wave kernel.** Fold the ≤4-row gate path into
   `_wave_impl.project` (one descriptor list, no `light` list, no separate dot
   launch, no `JOIN`); use WMMA above 4 rows. This eliminates both the extra
   launch and `JOIN` branch and removes `Schedule.MEDIUM` cleanly. Main risk is
   VGPR pressure: MEDIUM gate already uses 248–256 VGPRs, so this needs a
   register/scratch check.
3. **Plan-level split flag (zero-loss fallback).** Since MIXED and MEDIUM share
   `_wave_impl`, one `Schedule.MIXED` can carry a `split_light` plan flag: split
   for low-token regimes and use MEDIUM's single-list/`JOIN=False` plan above a
   token cutoff. This removes the MEDIUM schedule/limit entry with no kernel
   latency change, though the two compiled strategy branches remain.
4. **4-row down path for light descriptors.** MIXED light experts still use
   `project(MMA=16, ...)` for down (`grouped.py:253`), wasting 75% of rows for
   ≤4-route experts. A scalar dot down path or lower-height WMMA specialization
   would speed the small-MIXED range and make the adaptive variant strictly
   better than both parents.

**DIRECT + STRIPS.** Both are the same `_dot_impl` kernel in `dot.py`; the only
difference is block-index mapping (`dot.py:107-117`): DIRECT is route-major,
STRIPS groups 64-column panels (`WIDTH=64`) and interleaves routes. All dot math
and loads are identical. The residual −1.4% to −1.8% loss is scheduling/cache
order, not arithmetic.

Opportunities:

1. **Adaptive block order inside one dot variant.** `R` is already a
   `Constexpr`; select route-major vs strip ordering from `R`/grid geometry at
   compile time, eliminating the separate `STRIPS` schedule/limit with zero
   latency change (needs a validated rule matching the current tiny-token
   cutoffs; current DIRECT ranges are T≤3 for top-8 except Inkling T≤2).
2. **Tune the strip geometry instead of a binary flag.** Replace fixed
   `WIDTH=64` with a geometry/CU-aware `SPAN` (`COLUMNS & -COLUMNS` already
   derives strip alignment); search widths/policies to find one block order
   within 1% of both DIRECT and STRIPS across all five shapes. Since the code
   paths differ by only four integer ops, this is low-risk to prototype.
3. **BATCHED shares the same grouped dot kernel.** The same capped-grid idea
   applies to `BATCHED`'s `gate_tiles` launch (`_launch_dot_gate_impl`), which
   also reserves worst-case descriptor capacity and launches mostly empty
   workgroups at low token counts.

Recommended order: prototype the capped dot-gate grid first (targets
MEDIUM→MIXED), then the adaptive DIRECT/STRIPS block order (simpler, zero-math
merge), and only then the fused adaptive wave kernel if the plans are unified.

### Progress review vs native vLLM baseline

A fresh live paired run of the synced lesson 12/production selector against
native vLLM baselines over all 125 recorded Qwen4 calls is recorded in
[vllm-baseline-review.md](handoff/vllm-baseline-review.md) (raw samples:
[vllm-baseline-review.json.gz](handoff/vllm-baseline-review.json.gz)). Against
vLLM Triton NVFP4 emulation the median speedup is **3.46×** (range 2.27–6.11×;
old lesson-11 replay table 3.32×); against vLLM BF16 Triton experts it is
**4.67×** (range 1.46–12.10×). All 125 entries won all 12 paired rounds on both
baselines. Prefill cases improved most through lesson 12 and the retuned LONG
gate/limit settings.

### Kernel strategy experiments (2026-12-25)

Full tables, strategy notes, and raw paired samples are in
[kernel-strategy-review.md](handoff/kernel-strategy-review.md) and
[handoff/kernel-strategy/](handoff/kernel-strategy/).

* **Merged MIXED/MEDIUM with persistent dot-gate grid:** `_launch_dot_gate_impl`
  now supports a constexpr `TILE_STRIDE`; when positive each workgroup loops
  over multiple light descriptors and launches only `TILE_STRIDE * columns`
  blocks. Routing the old MEDIUM ranges into MIXED with `TILE_STRIDE=16` when
  `routes > 5 * E` (original grid below the threshold) removes tuned-shape
  MEDIUM selection with no sampled regression >1%. Uniform worst was Gemma4
  M=160 at −0.89% (thin margin); other shapes stayed within −0.65%, while
  Qwen4 MIXED M=192–512 gained +0.80–1.59%, Qwen3 MIXED M=128/256 gained
  +1.19/+1.22%, and recorded Qwen4 M=632 gained +2.66/+3.75%. Biased and
  boundary cases passed, as did stress/replay checks against production on 17
  cases. The local improvement moves the estimated 70-case mean roof only
  ~+0.05 points; LONG remains the dominant roof gap.
* **Unified DIRECT/STRIPS adaptive block order:** no single strip width passes
  ≤1% on both direct and strip ranges (w64 direct worst −1.96%, w128 −1.32%,
  w256 strip worst −3.06%, w512 Qwen4 strip M=8 −1.51%). A compile-time
  direct-order cutoff inside the STRIPS dot launch, using the existing
  `limits[0]` boundary (2 for Inkling, 3 for other shapes), matched production
  within ±0.10% across all 29 tiny-token cases (16 rounds); global cutoffs 2/3
  fail (−1.99% Qwen3.8 M=3; −6.46% biased Inkling M=3).
* **Rejected:** applying the persistent dot-gate cap to BATCHED (stride 16 lost
  1.8–6.6%; stride 32 still lost −6.6%/−4.1% on Qwen4/Qwen3.8). Fixed stride 16
  below `5*E` routes/expert badly serializes low-token MIXED (−1.6% to −3.7%).
  Stride 8/16/32 spot checks were within noise; stride 16 kept. Experimental
  patches are prototypes (`handoff/kernel-strategy/*.patch`), not yet promoted
  to vLLM or synced into lesson 12.

## Handoff file map

- `handoff/next.patch` — pending candidate diff vs `d6a70f3a8`.
- `handoff/primary-current.{csv,jsonl}` — fresh 70-case production-vs-baseline results.
- `handoff/vllm-baseline-review.{md,json.gz}` — live 125-case review vs native vLLM Triton NVFP4 and BF16 baselines.
- `handoff/roof-retune.jsonl` — full 70-case updated selector roof measurement.
- `handoff/kernel-strategy-review.md` and `handoff/kernel-strategy/` — kernel-strategy merge experiments, prototypes, raw paired results, and rejection data.
- `handoff/compare_{Qwen3,Inkling}.jsonl` — real checkpoint layer comparisons.
- `handoff/tail_smoke.log` — candidate smoke results.
- `handoff/decisions.md`, `handoff/methods.md` — detailed design/rejected trials and measurement/reproduction notes.
- `handoff/{gates2,wide,middle,combo}.{jsonl,log,py}` — pending large-prefill/mid-size screens.
- `handoff/{panels,build_tail,tail_smoke,helpers,warm,score,tail_reports}.py` — temporary experiment scripts for reference (they assume the original `/tmp/tmp.dVRtfc3TxR` layout with a `baseline/` package and `pre_tail/` snapshot).
- The original `/tmp/tmp.dVRtfc3TxR` workspace also had variant directories, logs and the experimental `next/` package; they are not portable and are not all copied. The raw JSONLs and `next.patch` / `build_tail.py` are sufficient to reconstruct the pending experiments on the next machine.
