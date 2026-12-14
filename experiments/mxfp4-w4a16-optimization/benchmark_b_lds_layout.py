"""Compare row-major and K16-major B LDS at the same repacked GEMM schedules."""

import argparse
import hashlib
import json
import runpy
import statistics
import sys
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_lds_buffers import (
    LESSONS,
    RESULTS,
    forward_route,
    measure,
    paired_ratios,
)
from benchmark_qwen38_vllm import (
    PROJECTIONS,
    QUANTIZED,
    activation,
    inputs,
    reference_for,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", type=int, help="Run only these M values")
    parser.add_argument("--seeds", nargs="+", type=int, default=(8201, 8202, 8203))
    args = parser.parse_args()
    torch.set_num_threads(8)

    baseline_path = LESSONS / "07-double-buffered-lds/solution.py"
    baseline = runpy.run_path(str(baseline_path))
    candidate = runpy.run_path(str(args.candidate))
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    prior = json.loads(
        (RESULTS / "lesson05-vs-aiter-full-graph-gfx1151.json").read_text()
    )
    gpu = torch.cuda.get_device_properties(0)
    report = {
        "device": gpu.name,
        "arch": gpu.gcnArchName,
        "multiprocessors": gpu.multi_processor_count,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "checkpoint_revision": prior["revision"],
        "weight_sha256": prior["weight_sha256"],
        "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        "cases": [],
    }
    for projection in ("mlp_down", "mlp_gate_up"):
        n, k = PROJECTIONS[projection]
        for kind, digest in prior["weight_sha256"][projection].items():
            path = args.weights / f"{projection}.{kind}.u8"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        packed, scales, dense = inputs(args.weights, projection, n, k)
        assert scales.max().item() < 254
        reference = reference_for(dense.float())
        del dense
        prepared = baseline["repack_mxfp4_weights"](packed, scales)
        candidate_prepared = candidate["RepackedWeights"](
            prepared.words, prepared.scales
        )
        for shape, cfg in baseline["_TUNED_CONFIGS"].items():
            if shape[1:] != (n, k):
                continue
            m = shape[0]
            if args.rows and m not in args.rows:
                continue
            cfg = replace(cfg, lds_buffers=1)
            candidate_cfg = candidate["Config"](**asdict(cfg))
            assert cfg.lds_bytes == candidate_cfg.lds_bytes
            rounds = []
            for seed in args.seeds:
                a = activation(m, k, seed).cuda()
                routes = {
                    "row": forward_route(baseline, a, prepared, cfg),
                    "k16": forward_route(
                        candidate, a, candidate_prepared, candidate_cfg
                    ),
                }
                torch.testing.assert_close(
                    routes["row"][0](), routes["k16"][0](), rtol=0, atol=0
                )
                rounds.append(
                    measure(bench, routes, reference(a), seed, batches=9, replays=3)
                )
            medians = {
                name: statistics.median(row["median_ms"][name] for row in rounds)
                for name in routes
            }
            ratios = paired_ratios(rounds, "k16", "row")
            report["cases"].append(
                {
                    "projection": projection,
                    "shape": shape,
                    "config": asdict(cfg),
                    "lds_bytes": cfg.lds_bytes,
                    "median_ms": medians,
                    "paired_ratios": ratios,
                    "rounds": rounds,
                }
            )
            print(projection, m, medians, ratios, file=sys.stderr, flush=True)
            baseline["_workspace_for"].cache_clear()
            candidate["_workspace_for"].cache_clear()
    if not report["cases"]:
        parser.error("--rows did not match any tuned shapes")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
