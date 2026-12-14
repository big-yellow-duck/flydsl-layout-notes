"""Compare the fixed-scale NVFP4 decode with a split-nibble repack."""

import argparse
import hashlib
import json
import runpy
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark import NV, ROOT, fmt, graph, prep_time

BASELINE = "6d299203575648cf12879c39314da5265bf93738"
SOURCE = (NV / "06-repacked-weights/solution.py").relative_to(ROOT)
PATCH = Path(__file__).with_name("split-nibble-bf16.patch")
PROJECTIONS = ("down", "gate")


def sources(directory):
    source = subprocess.check_output(["git", "show", f"{BASELINE}:{SOURCE}"], cwd=ROOT)
    paths = {}
    for name in ("baseline", "candidate"):
        path = directory / name / "solution.py"
        path.parent.mkdir()
        path.write_bytes(source)
        paths[name] = path
    subprocess.run(
        ["git", "apply", "--no-index", str(PATCH.resolve())],
        cwd=paths["candidate"].parent,
        check=True,
    )
    return paths


def reference_weights(module, packed, scales, divisor, k):
    packed, scales, multiplier = packed.cpu(), scales.cpu(), divisor.cpu().reciprocal()
    weights = torch.empty((packed.shape[0], k), device="cuda", dtype=torch.bfloat16)
    for start in range(0, packed.shape[0], 256):
        rows = slice(start, start + 256)
        weights[rows].copy_(
            module["_reference_b"](packed[rows], scales[rows], multiplier, k).T
        )
    return weights


def compare(versions, projection, shape, prepared, expected_weights, seed):
    m, n, k = shape
    torch.manual_seed(seed + m)
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    expected = a @ expected_weights.T
    events, graphs, outputs = {}, {}, {}
    for name, module in versions.items():
        config = module["default_config"](shape, fixed_scale=True)
        storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
        out, guard = storage[:-16].view(m, n), storage[-16:]
        outputs[name] = out
        launch = partial(
            module["matmul_nvfp4_repacked"], a, prepared[name], out=out, config=config
        )
        flip = partial(prepared[name].packed.bitwise_xor_, 0x88)
        events[name] = graph["graph_timing_events"]()
        graphs[name] = graph["capture"](
            launch, flip, out, guard, expected, 1, events=events[name]
        )
    torch.testing.assert_close(
        outputs["baseline"].view(torch.int16),
        outputs["candidate"].view(torch.int16),
        rtol=0,
        atol=0,
        msg=f"{projection} {shape}, seed {seed}: output bits differ",
    )
    medians, samples, orders = graph["measure"](
        graphs, 1, 11, 5, seed + m, events=events
    )
    ratio = statistics.median(
        candidate / baseline
        for candidate, baseline in zip(
            samples["candidate"], samples["baseline"], strict=True
        )
    )
    return {
        "seed": seed,
        "medians": medians,
        "samples": samples,
        "orders": orders,
        "ratio": ratio,
    }


def run(args, paths):
    versions = {name: runpy.run_path(str(path)) for name, path in paths.items()}
    gpu = torch.cuda.get_device_properties(0)
    report = {
        "baseline_commit": BASELINE,
        "gpu": gpu.name,
        "arch": gpu.gcnArchName,
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "tensors_sha256": {},
        "prep_ms": {},
        "rows": [],
    }
    for projection in args.projections:
        prefix = f"model.language_model.layers.0.mlp.{projection}_proj"
        packed, scales, divisor = fmt["checkpoint_inputs"](args.checkpoint, prefix)
        report["tensors_sha256"][projection] = {
            label: hashlib.sha256(tensor.cpu().contiguous().numpy()).hexdigest()
            for label, tensor in (
                ("packed", packed),
                ("scales", scales),
                ("divisor", divisor),
            )
        }
        n, half_k = packed.shape
        k = 2 * half_k
        prepared, prep = {}, {}
        for name, module in versions.items():
            prepare = partial(
                module["repack_nvfp4_weights"],
                packed,
                scales,
                divisor,
                scale_is_divisor=True,
            )
            prepared[name] = prepare()
            prep[name] = prep_time(prepare)
        report["prep_ms"][projection] = prep
        print(projection, "prep ms", prep, flush=True)

        expected_weights = reference_weights(
            versions["baseline"], packed, scales, divisor, k
        )
        for m in args.rows:
            shape = (m, n, k)
            times = [
                compare(versions, projection, shape, prepared, expected_weights, seed)
                for seed in args.seeds
            ]
            ratios = [time["ratio"] for time in times]
            row = {
                "projection": projection,
                "shape": shape,
                "config": asdict(
                    versions["baseline"]["default_config"](shape, fixed_scale=True)
                ),
                "median_ms": {
                    name: statistics.median(time["medians"][name] for time in times)
                    for name in versions
                },
                "delta_pct": 100 * (statistics.median(ratios) - 1),
                "seed_delta_pct": [100 * (ratio - 1) for ratio in ratios],
                "samples": times,
            }
            report["rows"].append(row)
            print(projection, m, row["median_ms"], row["seed_delta_pct"], flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--rows", type=int, nargs="+", default=(1, 16, 32, 64, 128, 256, 512)
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=(2013, 2017, 2027))
    parser.add_argument(
        "--projections", nargs="+", choices=PROJECTIONS, default=PROJECTIONS
    )
    args = parser.parse_args()
    if not args.check_only and (args.checkpoint is None or args.output is None):
        parser.error("timing requires a checkpoint and --output")
    with tempfile.TemporaryDirectory(prefix="nvfp4-split-") as directory:
        paths = sources(Path(directory))
        if args.check_only:
            for name, path in paths.items():
                print(name, flush=True)
                subprocess.run([sys.executable, path], cwd=path.parent, check=True)
        else:
            with torch.inference_mode():
                run(args, paths)


if __name__ == "__main__":
    main()
