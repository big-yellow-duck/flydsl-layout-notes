"""Compare a fixed grouped schedule with the retained dispatch and vLLM.

This experiment never selects a kernel from the benchmark label or a GPU
routing value. Use the same captured graph for any routing at a given shape.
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

HOT = (8, 16, 32, 64, 128, 129, 256, 512, 513, 1023, 1024, 2048, 2049, 4096, 6144, 8192)
CASES = (*bench.DISPATCH_CASES, *(f"q{n}h" for n in HOT))
NAME = "grouped-only"


def configure(module, shape, args):
    if shape[0] <= args.crossover:
        gate = down = module["Config"](64, 32, 128, row_waves=4)
    else:
        gate = module["Config"](128, 64, 64, row_waves=4, group_m=args.gate_group)
        down = dataclasses.replace(gate, group_m=args.down_group)
    return {
        "_default_config": lambda _: gate,
        "_workspace_spec": partial(module["_workspace_spec"], block_m=gate.block_m),
        "moe_bf16": partial(module["moe_bf16"], config=gate, down_config=down),
    }, dataclasses.asdict(down)


def run(args):
    from vllm.model_executor.layers.fused_moe import fused_moe

    torch.set_num_threads(4)
    paths = bench.lesson_paths(argparse.Namespace(candidate=None, track="dispatch"))
    modules = {path.parent.name: runpy.run_path(str(path)) for path in paths}
    grouped = modules["05-valid-routes"]
    report = {
        "device": torch.cuda.get_device_name(0),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "hsa_override": os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        **{p: importlib.metadata.version(p) for p in ("flydsl", "vllm", "triton")},
        "source_sha256": {
            p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        "order": [*modules, NAME, bench.VLLM],
        "options": vars(args),
        "cases": {},
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for label in args.cases:
            fixture = bench.inputs(label, routing_seed=args.routing_seed)
            shape = fixture[0]
            retained = bench.select(modules, shape, "dispatch")
            candidate, down = configure(grouped, shape, args)
            variants = {**retained, NAME: candidate, bench.VLLM: fused_moe}
            case = bench.run_case(label, variants, args, fixture=fixture)
            case["schedules"][NAME]["down"] = down
            report["cases"][label] = case
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--routing-seed", type=int, default=29)
    parser.add_argument("--order-seed", type=int, default=313)
    parser.add_argument("--crossover", type=int, default=512)
    parser.add_argument("--gate-group", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--down-group", type=int, default=2, choices=(1, 2, 4))
    parser.set_defaults(track="grouped-only", triton_experts=True, profile=0)
    args = parser.parse_args()
    if args.rounds < 1 or any(not s.startswith("q") for s in args.cases):
        parser.error("Use positive rounds and Qwen4 case labels.")
    if len(args.cases) != len(set(args.cases)):
        parser.error("Duplicate cases would overwrite timing data.")
    with contextlib.redirect_stdout(sys.stderr):
        results = run(args)
    print(json.dumps(results, indent=2))
