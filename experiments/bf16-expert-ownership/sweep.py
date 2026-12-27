"""Screen public BF16 MoE schedules against the default on captured graphs.

Use the repository root. For example:
  pixi run python experiments/bf16-expert-ownership/sweep.py ownership \
      --cases q16 q16s --variant 2,4 --variant 4,8
  pixi run python experiments/bf16-expert-ownership/sweep.py prefil \
      --cases q4096 q4096s --variant 128,32,64,4,4/128,64,64,4,4
  pixi run python experiments/bf16-expert-ownership/sweep.py medium \
      --cases q512 q512s q512r --variant 3072 --variant 4096
"""

import argparse
import contextlib
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import runpy
import sys
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compare_expert_ownership as bench

TARGETS = {
    "ownership": bench.OWNERSHIP / "07-route-ranks" / "solution.py",
    "medium": bench.MEDIUM / "01-tile-dispatch" / "solution.py",
    "prefil": bench.PREFILL / "05-valid-routes" / "solution.py",
    "prefil-04": bench.PREFILL / "04-sorted-weights" / "solution.py",
    "prefil-03": bench.PREFILL / "03-reuse-rows" / "solution.py",
}


def tile(module, label):
    m, n, k, row_waves, group_m = map(int, label.split(","))
    return module["Config"](m, n, k, group_m=group_m, row_waves=row_waves)


def configure(module, target, label):
    spec = module["_workspace_spec"]
    if target == "ownership":
        waves, stripes = map(int, label.split(","))
        options = {"waves": waves, "stripes": stripes}
    elif target == "medium":
        options = {"workers": int(label)}
    else:
        first, _, second = label.partition("/")
        gate = tile(module, first)
        down = tile(module, second) if second else gate
        if down.block_m != gate.block_m:
            raise ValueError("Gate/up and down must use the same M")
        module["_validate_config"](gate, pair=True)
        module["_validate_config"](down, pair=False)
        options = {"config": gate, "down_config": down}
        spec = partial(spec, block_m=gate.block_m)
    return {
        "moe_bf16": partial(module["moe_bf16"], **options),
        "_workspace_spec": spec,
    }


def run(args):
    source = TARGETS[args.target]
    module = runpy.run_path(str(source))
    variants = {"default": module}
    variants.update(
        (label, configure(module, args.target, label)) for label in args.variant
    )
    settings = argparse.Namespace(
        track="sweep", profile=0, rounds=args.rounds, order_seed=args.order_seed
    )
    report = {
        "source": str(source.relative_to(bench.ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(0),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "hsa_override": os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": importlib.metadata.version("flydsl"),
        "options": vars(args),
        "cases": {},
    }
    passed = dict.fromkeys(args.variant, True)
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        for case in args.cases:
            row = bench.run_case(case, variants, settings)
            if args.target == "ownership":
                waves, window, stripes = module["_schedule"](row["shape"], None, None)
                row["default"] = {"waves": waves, "window": window, "stripes": stripes}
            elif args.target == "medium":
                row["default"] = row["schedules"]["default"]
            else:
                row["default"] = dataclasses.asdict(
                    module["_default_config"](row["shape"])
                )
            graph = row["graph"]
            # Every alternative competes against the same default, independently.
            graph["comparisons"] = [
                bench.compare(graph, "default", label) for label in args.variant
            ]
            for result in graph["comparisons"]:
                passed[result["candidate"]] &= result["passed"]
            report["cases"][case] = row
    report["beats_default_on_all_cases"] = [k for k, v in passed.items() if v]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        help="waves,stripes for ownership, workers for medium or M,N,K,row_waves,group_m[/down_tile] for prefil",
    )
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--order-seed", type=int, default=23)
    args = parser.parse_args()
    if args.rounds < 9:
        parser.error("Use at least nine interleaved rounds")
    if len(set(args.variant)) != len(args.variant) or len(set(args.cases)) != len(
        args.cases
    ):
        parser.error("Give unique variant names and unique case names")
    with contextlib.redirect_stdout(sys.stderr):
        results = run(args)
    print(json.dumps(results, indent=2, allow_nan=False))
