"""Compare the two fused MXFP4 lessons using the PR's exact gfx1151 schedules."""

import argparse
import json
import runpy
import statistics
import sys
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_qwen38_vllm import (
    PROJECTIONS,
    QUANTIZED,
    SEEDS,
    activation,
    inputs,
    reference_for,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument(
        "--aiter", required=True, type=Path, help="AITER PR 8835 checkout"
    )
    parser.add_argument(
        "--compare-b-routes",
        action="store_true",
        help="Compare channel-packed B through LDS and directly through registers",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    parent = QUANTIZED / "mxfp4/rdna3/w4a16"
    baseline = runpy.run_path(str(parent / "03-fused-dequant-matmul/solution.py"))
    lesson = runpy.run_path(str(Path(__file__).with_name("channel_packed_baseline.py")))
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    cfg_dir = args.aiter / "aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16"
    report = {
        "gpu": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "units": "microseconds per GEMM, preparation measured separately in milliseconds",
        "gemms_per_graph": 4,
        "replays_per_batch": 6,
        "batches": 7,
        "comparison": "channel-packed B staging routes"
        if args.compare_b_routes
        else "checkpoint and channel-packed",
        "projections": {},
    }
    for projection, rows in (
        ("mlp_down", (1, 8, 32, 128, 512)),
        ("mlp_gate_up", (16,)),
    ):
        n, k = PROJECTIONS[projection]
        packed, scales, dense = inputs(args.weights, projection, n, k)
        ref = reference_for(dense.float())
        configs = json.loads(
            (cfg_dir / f"GEMM-MXFP4-W4A16-N={n}-K={k}.json").read_text()
        )
        prepare = lesson["prepare_channel_packed_weights"]
        weights = prepare(packed, scales)
        prep_ms = []
        for _ in range(5):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            weights = prepare(packed, scales)
            end.record()
            end.synchronize()
            prep_ms.append(start.elapsed_time(end))
        data = {"n": n, "k": k, "prepare_ms": prep_ms, "rows": []}
        report["projections"][projection] = data
        for m in rows:
            cfg = configs[f"M_EQ_{m}"]
            assert cfg["right_in_registers"] is False
            old_cfg = baseline["Config"](**cfg)
            new_cfg = lesson["Config"](**cfg)
            if args.compare_b_routes:
                control, candidate = "lds", "registers"
            else:
                control, candidate = "checkpoint", "channel_packed"
            measurements = []
            for seed in SEEDS:
                a = activation(m, k, seed).cuda()
                expected = ref(a)
                store = torch.full((m * n + 16,), -99, dtype=a.dtype, device=a.device)
                out = store[:-16].view(m, n)
                channel_launch = partial(
                    lesson["matmul_mxfp4_channel_packed"], a, weights, out=out
                )
                lds_path = (partial(channel_launch, config=new_cfg), weights.packed)
                if args.compare_b_routes:
                    direct_path = (
                        partial(
                            channel_launch,
                            config=replace(new_cfg, right_in_registers=True),
                        ),
                        weights.packed,
                    )
                    paths = {control: lds_path, candidate: direct_path}
                else:
                    checkpoint_path = (
                        partial(
                            baseline["matmul_mxfp4_w4a16"],
                            a,
                            packed,
                            scales,
                            out=out,
                            config=old_cfg,
                        ),
                        packed,
                    )
                    paths = {control: checkpoint_path, candidate: lds_path}
                graphs = {}
                for name, (launch, weight) in paths.items():
                    graphs[name] = bench["capture"](
                        launch,
                        partial(weight.bitwise_xor_, 0x88),
                        out,
                        store[-16:],
                        expected,
                        4,
                    )
                for _ in range(3):
                    for graph in graphs.values():
                        graph.replay()
                torch.cuda.synchronize()
                _, ms, orders = bench["measure"](graphs, 4, 7, 6, seed)
                measurements.append(
                    {
                        "seed": seed,
                        "us": {
                            key: [t * 1000 for t in times] for key, times in ms.items()
                        },
                        "orders": orders,
                    }
                )
                del graphs, graph
            median = statistics.median
            latency = {
                name: median(median(r["us"][name]) for r in measurements)
                for name in paths
            }
            row = {
                "m": m,
                "config": cfg,
                "median_us": latency,
                "speedup": latency[control] / latency[candidate],
                "samples": measurements,
            }
            data["rows"].append(row)
            print(projection, m, latency, file=sys.stderr, flush=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
