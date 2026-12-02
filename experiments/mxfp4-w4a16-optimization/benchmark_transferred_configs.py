"""Remeasure both tuned kernels and lesson 05 using lesson 04's winning schedule."""

import argparse
import hashlib
import json
import runpy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from benchmark_paired_k_lesson import measure_seed
from benchmark_qwen38_vllm import QUANTIZED, inputs, reference_for
from pruned_paired_build import load_lesson


def paired_changes(samples, variant, baseline):
    return [
        median(
            100 * (x / y - 1)
            for x, y in zip(sample["us"][variant], sample["us"][baseline], strict=True)
        )
        for sample in samples
    ]


def compare(row, packed, scales, expected_for, bench, baseline, paired):
    m, n, k = row["shape"]
    routes = row["routes"]
    route = min(
        (r for r in routes if r.startswith("05p")),
        key=lambda r: routes[r]["best_known"]["us"],
    )
    width = int(route.removeprefix("05p"))
    original = routes["04"]["best_known"]["config"]
    tuned = routes[route]["best_known"]["config"]
    assert not original["right_in_registers"]
    copied = tuned | {name: value for name, value in original.items() if name in tuned}
    copied["stage_k"] = 32
    copied["group_tile_n"] = max(width, original["group_tile_n"])

    weights04 = baseline["prepare_channel_packed_weights"](packed, scales)
    weights05 = paired["prepare_paired_k_weights"](packed, scales, pack_channels=width)
    variants = {
        "04_tuned": (
            baseline["matmul_mxfp4_channel_packed"],
            weights04,
            baseline["Config"](**original),
        ),
        "05_tuned": (
            paired["matmul_mxfp4_paired_k"],
            weights05,
            paired["Config"](**tuned),
        ),
        "05_transfer": (
            paired["matmul_mxfp4_paired_k"],
            weights05,
            paired["Config"](**copied),
        ),
    }
    for name in ("05_tuned", "05_transfer"):
        paired["validate_config"](variants[name][2], (m, n, k), width)
    samples = []
    for seed in range(3401, 3408):
        samples.append(measure_seed(bench, variants, expected_for, m, n, k, seed))
        for module in (baseline, paired):
            module["_workspace_for"].cache_clear()
    return {
        "projection": row["projection"],
        "shape": row["shape"],
        "pack_channels_05": width,
        "configs": {name: asdict(value[2]) for name, value in variants.items()},
        "adaptations": {
            key: [original[key], copied[key]]
            for key in original.keys() & copied.keys()
            if copied[key] != original[key]
        },
        "median_us": {
            name: median(median(s["us"][name]) for s in samples) for name in variants
        },
        "transfer_vs_tuned05_pct": paired_changes(samples, "05_transfer", "05_tuned"),
        "transfer_vs_tuned04_pct": paired_changes(samples, "05_transfer", "04_tuned"),
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--winners", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    winners = json.loads(args.winners.read_bytes())
    checkpoint = json.loads((args.weights / "manifest.json").read_bytes())["revision"]
    arch = torch.cuda.get_device_properties(0).gcnArchName
    assert checkpoint == winners["checkpoint"] and arch == winners["arch"]
    baseline, paired = load_lesson(4), load_lesson(5)
    for i, mod in ((4, baseline), (5, paired)):
        assert (
            hashlib.sha256(Path(mod["__file__"]).read_bytes()).hexdigest()
            == winners["source_sha256"][str(i)]
        )
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    report = {
        "winners": args.winners.name,
        "winners_sha256": hashlib.sha256(args.winners.read_bytes()).hexdigest(),
        "source_sha256": winners["source_sha256"],
        "checkpoint": checkpoint,
        "arch": arch,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "flydsl": version("flydsl"),
        "method": "Seven fresh seeds, seven shuffled batches per seed, six graph replays per batch, four GEMMs per replay. Median of seed medians in microseconds. Offline preparation and compilation excluded.",
        "rows": [],
    }
    for projection in dict.fromkeys(row["projection"] for row in winners["shapes"]):
        rows = [row for row in winners["shapes"] if row["projection"] == projection]
        _, n, k = rows[0]["shape"]
        packed, scales, dense = inputs(args.weights, projection, n, k)
        expected_for = reference_for(dense.float())
        for row in rows:
            result = compare(row, packed, scales, expected_for, bench, baseline, paired)
            report["rows"].append(result)
            print(
                projection,
                row["shape"][0],
                result["adaptations"],
                result["median_us"],
                flush=True,
            )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
