"""Compare whole captured expert graphs for three workgroup assignments."""

import argparse
import contextlib
import dataclasses
import hashlib
import importlib.metadata
import json
import runpy
import sys
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
import compare_expert_ownership as bench

BASELINE = "03-reuse-rows"
CONTROL = "one-block-per-expert"


def configure(module, config, **kwargs):
    return {
        "_workspace_spec": partial(module["_workspace_spec"], block_m=config.block_m),
        "moe_bf16": partial(module["moe_bf16"], config=config, **kwargs),
    }


def run(args):
    paths = [bench.PREFILL / BASELINE / "solution.py", HERE / "solution.py"]
    default, scheduler = [runpy.run_path(str(p)) for p in paths]
    torch.set_num_threads(4)
    device = torch.cuda.get_device_properties(0)
    result = {
        "arch": device.gcnArchName,
        "device": device.name,
        "reported_processors": device.multi_processor_count,
        "flydsl": importlib.metadata.version("flydsl"),
        "hip": torch.version.hip,
        "torch": torch.__version__,
        "source_sha256": {
            p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        "options": vars(args),
        "cases": {},
    }
    if args.vllm:
        from vllm.model_executor.layers.fused_moe import fused_moe

        result["vllm"] = importlib.metadata.version("vllm")
        result["triton"] = importlib.metadata.version("triton")
    settings = argparse.Namespace(
        track="sweep", profile=0, rounds=args.rounds, order_seed=args.order_seed
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for label in args.cases:
            example = label == "example"
            if example:
                shape = (512, 32, 4, 32, 1)
                inputs = scheduler["imbalance_example"]()
                config = scheduler["Config"](32, 32, 32, row_waves=2, group_m=1)
                workers = [4]
            else:
                shape, inputs = bench.inputs(label)
                config = scheduler["_default_config"](shape)
                workers = args.workers
            original = default["Config"](**dataclasses.asdict(config))
            variants = {
                BASELINE: configure(default, original),
                CONTROL: configure(scheduler, config, workers=0),
            }
            for count in workers:
                variants[f"stride-{count}"] = configure(
                    scheduler, config, workers=count
                )
            if args.vllm and not example:
                variants[bench.VLLM] = fused_moe
            row = bench.run_case(
                label,
                variants,
                settings,
                fixture=(shape, inputs),
                repeats=80 if example else None,
            )
            counts = torch.bincount(inputs[-1].flatten().long(), minlength=shape[2])
            row_tiles = (counts + config.block_m - 1) // config.block_m
            row["tile"] = dataclasses.asdict(config)
            row["row_tiles"] = int(row_tiles.sum())
            row["max_tiles_per_expert"] = int(row_tiles.max())
            if example:
                row["tiles_by_expert"] = row_tiles.tolist()
                row["experts_per_worker"] = scheduler["schedule_check"]()
            else:
                row["projection_tasks"] = [
                    row["row_tiles"] * ((n + config.block_n - 1) // config.block_n)
                    for n in (shape[3], shape[1])
                ]
            graph = row["graph"]
            graph["comparisons"] = [
                bench.compare(graph, reference, f"stride-{count}")
                for count in workers
                for reference in (BASELINE, CONTROL, bench.VLLM)
                if reference in variants
            ]
            result["cases"][label] = row
            del inputs
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["example", *bench.PREFILL_CASES])
    parser.add_argument("--workers", nargs="+", type=int, default=[40, 160, 256])
    parser.add_argument("--vllm", action="store_true")
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--order-seed", type=int, default=47)
    args = parser.parse_args()
    if args.rounds < 9 or min(args.workers) < 1:
        parser.error("Use at least nine rounds and positive worker counts")
    if len(set(args.cases)) != len(args.cases) or len(set(args.workers)) != len(
        args.workers
    ):
        parser.error("Case names and worker counts must be unique")
    with contextlib.redirect_stdout(sys.stderr):
        result = run(args)
    print(json.dumps(result, indent=2, allow_nan=False))
