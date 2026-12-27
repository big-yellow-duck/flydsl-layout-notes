## Mapping the schedules to kernel settings

The selector uses static input geometry and the device architecture. It caches the tile sizes together with the scratch plan. A graph replay can change every expert ID. The histogram, row counts and short-expert decisions stay on the GPU.

* **DIRECT and STRIPS** issue dot products for both projections. The selector picks the number of K16 groups each lane loads. A shorter window allows more lanes to cooperate on a column when K has fewer factors of two. Moving from four groups to one on the 2816-wide Gemma4 gate increases the number of cooperating lanes from four to sixteen. The 2048-wide gates already use a full wave at four groups.
* **BATCHED** groups the gate/up dot products by expert and uses WMMA for down. At very small batches, a shorter K window can help. For some shapes the best grouped window differs from the best direct window.
* **MIXED** sends experts with up to four routes to the dot gate. Busier experts can use the same 48-row WMMA kernel as MEDIUM. Each wave runs only the necessary 16-row bands. Separate dot descriptors are now explicit in the scratch plan. Either a workgroup-local histogram or a global worklist can populate them.
* **MEDIUM** uses the same descriptors for both projections. It avoids the dot launch once enough experts are busy.
* **LONG** uses cooperative down tiles with a separate tail. The gate has its own descriptor height. This lets a 48-row wave gate feed cooperative down before cooperative staging pays off on both projections. The same height determines the allocated descriptor count, GPU indexing and gate launch.

### Search and controls

The [search archive](results/search.json.gz) contains raw measurements, trial recipes and per-file diffs for experimental variants. `runs.results` holds 340 complete schedule timings across the 70 grid points. The first screen considered all six schedules through M=128, BATCHED through 1024, MIXED through 4096, and MEDIUM and LONG throughout. `runs.edges` checks 196 fresh uniform, biased and recorded cases near the transitions. Subsequent experiments keep the same pair of projections, activation and reduction in the timer. The isolated `reduce1` screen measures only reduction.

Several changes stayed in experiments. The 32-row MEDIUM alternative lost 4.7% at the median of 15 cases. Changing the down K windows gave no consistent gain. Moving both partial projections onto a separate short queue lost 1.2–2.3% at the median against the faster of MEDIUM and LONG in the 39-case screen. Reduction widths from 64 to 1024 workers left the existing 768-worker H=2048, top-8 LONG reduction ahead at M=2048 and 8192.

The two rocprofv3 passes use `FETCH_SIZE`, `SQ_WAVES_sum` and `SQ_INSTS_ALL_sum` together, then `WRITE_SIZE` separately. Each pass covers three warmed invocations per configuration. Kernel names, launch geometry, register counts, LDS and scratch must match across passes. On this GPU the read metric derives from GL2 interface requests of 32, 64, 96 and 128 bytes. It includes repeated fetches and does not directly measure physical DRAM bandwidth. [Stage totals](results/stages.csv) sum the counter medians for all dispatches in each stage. The paired latency tables use unprofiled HIP event measurements.

### Local selector-only retune (2026-12-24)

Accepted only measurements that stayed positive across routing distributions and
checked them on the current machine. `torch.cuda.Event` timing returned zero or
negative values in this boot, so the paired results used 40 ms wall-clock graph
batches with interleaved order and 24–32 rounds; `rocprofv3` counters guided the
long-gate changes.

* Qwen3.8: MIXED cutoff 192 → 256 (+2.5%/+2.7% at M=256), cooperative gate
  64 → 128 (+5.7%/+4.9% at M=4096). Gate-stage fetch counters fell by roughly
  fivefold and instructions by ~45%.
* Inkling 2: cooperative gate 64 → 128 (+6.0%/+5.3% at M=2048) and
  `large_rows=128` above the cooperative route limit (+0.9–2.2% at M=4096,
  +0.8–1.0% at M=8192). The M=2048 gate fetch counter halved.
* Qwen4: `cooperative_route_limit=36608` extends the 128-row gate to the
  recorded 4.2–4.55k calls (+1.6–2.4%, 23–24/24 wins) and then returns to 96
  rows; larger batches stayed neutral.
* Rejected: 192-row cooperative gate without the row-wave kernel change,
  `mixed_rows=32`, Qwen3.8 `batched_steps=1`, and extending large-batch gate
  rows to 128 for the other shapes. Schedule-limit sweeps on the current machine
  did not justify changing unrelated boundaries.
* Full 70-case roof re-measurement: baseline mean 71.72% → updated **74.47%**
  (per model in `TUNING.md`, raw rows in `roof-retune.jsonl`). Optimistically
  recombining the fastest schedule per case only reaches ~74.8%, so the 85–95%
  mean-roof target is not reachable by selector-only tuning; it requires
  adding/changing kernel variants (excluded by the current constraint).

### Selector pruning (2026-12-25)

Removed `ShapeConfig.cooperative_rows`; the 128-row cooperative LONG gate is now
fixed. The only non-default preset was Gemma4 (`64`); paired 16-round checks at
M=1296, 1344, 1408, 1536, 1792 and 2048 favored the 128-row gate on both uniform
and biased routing (+0.20% to +4.68%, 9–16/16 wins per case). Redundant explicit
`cooperative_rows=128` assignments on Inkling 2 and Qwen3.8 were removed. The
remaining one-off knobs (`cooperative_route_limit` for Qwen4, `large_rows` for
Inkling) were retained with their measured pruning costs documented in
`TUNING.md`.

### Kernel strategy experiments (2026-12-25)

Prototyped two merge-oriented kernel strategies; details and raw data are in
`kernel-strategy-review.md` and `kernel-strategy/`.

* **Merged MIXED/MEDIUM:** added explicit `TILE_STRIDE` persistent loop to the
  dot gate and routed old MEDIUM ranges into MIXED with stride 16 only when
  `routes > 5 * E`. All sampled uniform cases stayed within 1% (worst Gemma4
  M=160 −0.89%, thin margin; other shapes ≤0.65%), biased and recorded cases
  improved (+0.18% to +3.75%), and 17 stress/replay cases matched production.
  Qwen4/Qwen3 MIXED gained +0.8–1.6%; estimated mean roof +~0.05 points only.
* **Adaptive DIRECT/STRIPS:** single strip width could not cover both ranges
  within1% (best width compromises still lose 1.3% direct or 3.1% strips). A
  compile-time direct-order cutoff inside the existing STRIPS dot kernel using
  the current `limits[0]` boundary matched production within ±0.10% over all 29
  tiny-token cases; a single global cutoff fails (−1.99% Qwen3.8 M=3, −6.46%
  biased Inkling M=3). This removes one selected schedule without a new knob.
* **Rejected:** persistent grid cap on BATCHED (1.8–13% losses), fixed stride
  16 below 5 routes/expert on MIXED (−1.6% to −3.7% low-token regressions), and
  stride tuning away from 16 (8/32 within noise).
* Experimental patches remain prototypes in `kernel-strategy/`; not promoted to
  vLLM or lesson 12 yet.
