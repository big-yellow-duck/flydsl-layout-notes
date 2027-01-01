# RDNA FlyDSL BF16 linear backend

Use [worker](worker/README.md) for inference. It contains the extracted,
verified worker for gfx1100, gfx1151 and gfx1201, including the Python
kernel sources, architecture-specific tables, notices and CPU tests.
The December control ZIP (before the integration below) has SHA-256
`234e1d2f183483de6b7b82ed989b774e6760e2159e906f242efd2582e5a265cb`.

From this directory in a compatible ROCm, PyTorch, FlyDSL and vLLM environment:

```bash
(cd worker && sha256sum -c SHA256SUMS && python -I -B verify_routes.py)
export PYTHONPATH="$PWD/worker${PYTHONPATH:+:$PYTHONPATH}"
python -m integration.backend gfx1151
vllm serve "$MODEL" --worker-extension-cls integration.RDNAWorker
```

The worker uses vLLM's ROCm unquantized GEMM registration. Unsupported
shapes use the original implementation. Additional model-specific operations
require the [documented call sites](worker/integration/README.md). See
[source notices](worker/NOTICE.md). The fork snapshot is based on vLLM
`a9c3784937` in `big-yellow-duck/vllm`, branch `rocm-rdna-flydsl-bf16-linear`.

## gfx1151 worker · 1 January 2027

The opt-in throughput worker contains **3,364 graph and 1,698 eager keys**.
Keys distinguish caller, mode, dimensions and physical pitch. The graph tables
include 2,805 vLLM, 308 functional and 46 direct matrix multiplies, 25 GDN
and 21 QSA pairs, 17 HC mixes, 67 shared experts, 55 FP32 and 20 capped heads.
Eager has 1,477 vLLM, 120 functional, two direct, 23 HC, 56 FP32 and 20 capped
keys. Gate4 and ordered shared routes require padded weights. The cyclic HC
and withheld M512 FP32 graph experiments are excluded.

Run `python -B study/check_gfx1151.py` to compare the worker with the
[physical ledger](study/lab1151/runs/dec31/parity/physical_keys.csv).
The worker includes 4,266 of 4,267 registered wins in the 8,736-key reference
union. The compact TP2 M6 GDN pair lost to the new independent projections
by [0.74%](study/lab1151/runs/jan01/compact/stack.csv) and
[1.28%](study/lab1151/runs/jan01/compact/confirm.csv), so it is excluded.
The other 796 packaged keys are outside that union. Seventeen former reference
keys fell back to stock. These are lookup counts, not speedups. The worker
can change BF16 results and token choices; stock-exact results from smaller
filtered workers do not transfer to this package.

On the Radeon 8060S, [Qwen4 FULL decode](study/lab1151/runs/jan01/full.csv)
with BF16 attention and KV saved 4.84%, 2.90% and 6.86% over stock at
batches 2, 4 and 8 across both capture orders. Only batch 2 cleared the
incremental timing gate over the December selector (1.06%). The separate
[fixed-history test](study/lab1151/runs/jan01/text-summary.csv) changed
19/465 greedy choices versus stock. These are graph replay measurements
using the model overlay, not end-to-end serving measurements. These runs
preceded the M6 exclusion and captured no pairs.

## Historical development snapshot, 31 December 2026

[study](study/) contains the earlier runtime sources, the gfx1151 tuning
harness, shared kernel studies and selected evidence. Only put one of
`worker` or `study` on the Python path. Build and CPU-check a development
bundle separately with `python study/bundle.py -o candidate.zip`.
The GPU runners assume the original workspace layout and require external
checkpoints, recorded activations, vLLM and the experiment-specific model
overlays. Raw runs, third-party checkouts and weights are not included.

* [Paired projections](study/lab1151/runs/dec31_pairs/release1/decisions.csv):
  40 of 72 keys retained; 18 matched stock bits. [GDN M256 TP1](study/lab1151/runs/dec31_pairs/release1/rotation_roof.csv)
  reached 32.977 TFLOP/s against a 33.079 TFLOP/s square BF16 reference.
* [HC-down M256](study/lab1151/runs/dec31/down/phase_hold_results.csv):
  77.36 µs versus 88.72 µs previous and 148.94 µs stock. Some BF16 bits changed.
* [Seven exact kernel updates](study/lab1151/runs/dec31/exact7/routes.json),
  [twelve mixed updates](study/lab1151/runs/dec31/phase12/routes.json) and
  [XLane](study/lab1151/runs/dec31/dense/pipeline/xlane_preflight/) are
  isolated candidates. The first seven-update FULL decode comparison at
  batches 2, 4 and 8 saved 0.32%, −0.06% and 1.26% against the previous
  worker. No batch met the acceptance gate. Kernel timing alone does not
  establish a serving improvement or stock-equivalent model outputs.
