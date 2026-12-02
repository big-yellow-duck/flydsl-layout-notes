"""Time lessons 04 and 05 on Quark's layer-zero down projection."""

import argparse
import hashlib
import json
import random
import runpy
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from benchmark_qwen38_vllm import (
    PROJECTIONS,
    QUANTIZED,
    activation,
    inputs,
    reference_for,
)


def measure_seed(bench, variants, expected_for, m, n, k, seed):
    a = activation(m, k, seed).cuda()
    expected = expected_for(a)
    storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
    out = storage[:-16].view_as(expected)
    names = list(variants)
    random.Random(seed).shuffle(names)
    graphs = {}
    for name in names:
        launch, weights, config = variants[name]
        graphs[name] = bench["capture"](
            partial(launch, a, weights, out=out, config=config),
            partial(weights.packed.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            4,
        )
    for _ in range(4):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    _, ms, orders = bench["measure"](graphs, 4, 7, 6, seed)
    return {
        "seed": seed,
        "us": {name: [1000 * t for t in times] for name, times in ms.items()},
        "orders": orders,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, required=True, help="Quark byte dump directory"
    )
    parser.add_argument(
        "--aiter", type=Path, required=True, help="AITER PR 8835 checkout"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    files = [
        Path(__file__).with_name("channel_packed_baseline.py"),
        QUANTIZED / "01-mxfp4-w4a16/05-paired-k-b-staging/solution.py",
    ]
    baseline, paired = (runpy.run_path(str(path)) for path in files)
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    n, k = PROJECTIONS["mlp_down"]
    config_dir = args.aiter / "aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16"
    configs = json.loads(
        (config_dir / f"GEMM-MXFP4-W4A16-N={n}-K={k}.json").read_text()
    )
    packed, scales, dense = inputs(args.weights, "mlp_down", n, k)
    expected_for = reference_for(dense.float())
    baseline_weights = baseline["prepare_channel_packed_weights"](packed, scales)
    weights = {
        w: paired["prepare_paired_k_weights"](packed, scales, pack_channels=w)
        for w in (64, 128)
    }
    report = {
        "gpu": torch.cuda.get_device_name(),
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "projection": "layer-zero Quark mlp_down",
        "N": n,
        "K": k,
        "sha256": {
            f"{p.name}:{p.parent.name}": hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        "method": "Four GEMMs per graph, seven shuffled batches of six replays per seed. "
        "CPU-decoded independent FP32 reference rounded to BF16, sign-flip replay "
        "and trailing sentinel. Preparation excluded. Positive paired percentage is slower.",
        "rows": [],
    }
    for m in (32, 128, 512, 1, 8):
        variants = {
            "lesson04": (
                baseline["matmul_mxfp4_channel_packed"],
                baseline_weights,
                baseline["Config"](**configs[f"M_EQ_{m}"]),
            )
        }
        for width in (64, 128) if m >= 128 else (64,):
            variants[str(width)] = (
                paired["matmul_mxfp4_paired_k"],
                weights[width],
                paired["default_config"]((m, n, k), width),
            )
        samples = [
            measure_seed(bench, variants, expected_for, m, n, k, seed)
            for seed in (1021, 1022, 1023)
        ]
        latency = {
            name: median(median(s["us"][name]) for s in samples) for name in variants
        }
        changes = {
            name: median(
                median(
                    100 * (x / y - 1)
                    for x, y in zip(s["us"][name], s["us"]["lesson04"], strict=True)
                )
                for s in samples
            )
            for name in variants
        }
        report["rows"].append(
            {
                "M": m,
                "configs": {
                    name: asdict(cfg) for name, (_, _, cfg) in variants.items()
                },
                "median_us": latency,
                "paired_percent": changes,
                "samples": samples,
            }
        )
        print(m, latency, changes, flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
