# RDNA FlyDSL BF16 linear backend

Use [worker](worker/README.md) for inference. It contains the extracted,
verified worker for gfx1100, gfx1151 and gfx1201, including the Python
kernel sources, architecture-specific tables, notices and CPU tests.
The original `rdna-bf16.zip` SHA-256 is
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

## Development snapshot, 31 December 2026

[study](study/) contains the newer runtime sources, the gfx1151 tuning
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
