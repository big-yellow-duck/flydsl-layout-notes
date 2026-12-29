"""Trace one warmed call for each side outside the graph timing experiment."""

import argparse
import csv
import sys
from pathlib import Path

import integration as env
import torch
from counters import launches
from integration import compare

CASES = (
    "d1",
    "d4",
    "d64",
    "m316",
    "m632",
    "m1224",
    "../int4/gsm8k-long-3000-p50",
    "p8k",
)
INDEX = ("clear", "count", "index", "scatter")
PROJECTIONS = ("gate_up", "down", "reduce")
STAGES = {
    "bf16": {
        "COUNTED": ("schedule", "fused", "reduce"),
        "MIXED": (*INDEX, "fused", *PROJECTIONS),
        "SORTED": (*INDEX, *PROJECTIONS),
        "VALID": (*INDEX, *PROJECTIONS),
    },
    "nvfp4": {
        "DIRECT": ("palette", *PROJECTIONS),
        "STRIPS": ("palette", *PROJECTIONS),
        "BATCHED": ("schedule", "palette", *PROJECTIONS),
        "MIXED": (*INDEX, "palette", "gate_up", "light_gate_up", "down", "reduce"),
        "MEDIUM": (*INDEX, "palette", *PROJECTIONS),
        "LONG": (*INDEX, "palette", "gate_up", "down", "short_down", "reduce"),
    },
}


def profile():
    data = env.report(__file__)
    checkpoint = compare.tensors()
    dense = compare.expand(checkpoint)
    stream = torch.cuda.current_stream()
    data["calls"] = []
    for case in CASES:
        gpu = compare.inputs(case, checkpoint)
        shape = (len(gpu[0]), *env.QWEN)
        for kind in env.KINDS:
            preset, pair = env.pair(kind, shape)
            tensors = gpu if kind == "nvfp4" else (gpu[0], *dense, *gpu[-2:])
            out = torch.empty_like(gpu[0])
            _, kwargs = env.shared_workspace(pair, shape)
            for label, module in pair.items():
                launch = getattr(module, "moe_" + kind)
                inputs = compare.prepare_inputs(module, tensors)
                for _ in range(2):
                    launch(*inputs, out=out, **kwargs[label])
                stream.synchronize()
                compare.control(True)
                try:
                    launch(*inputs, out=out, **kwargs[label])
                    stream.synchronize()
                finally:
                    compare.control(False)
                data["calls"].append([case, shape[0], kind, preset.name, label])
    return data


def rows(calls, path):
    dispatches = launches(path)
    for case, tokens, kind, preset, label in calls:
        for stage in STAGES[kind][preset]:
            packet = next(dispatches)
            if stage == "reduce":
                assert packet["kernel"].startswith(
                    ("_moe_", "_direct_reduce_", "_combine_", "_reduce_")
                )
            yield {
                "case": case,
                "tokens": tokens,
                "kind": kind,
                "preset": preset,
                "variant": label,
                "stage": stage,
                **packet,
            }
    assert next(dispatches, None) is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--counters", type=Path)
    args = parser.parse_args()
    if args.counters:
        import json

        data = json.loads(args.report.read_text())
        records = list(rows(data["calls"], args.counters))
        writer = csv.DictWriter(
            sys.stdout, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    else:
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            env.save(args.report, profile())


if __name__ == "__main__":
    main()
