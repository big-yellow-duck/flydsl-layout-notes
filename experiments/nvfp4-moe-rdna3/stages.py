"""Localize work with isolated graphs. Only compare.py measures full latency."""

import argparse
import json
import math
from collections import defaultdict
from functools import partial

import compare
import torch


def launches(module, gpu):
    """Save bridge calls with their original arguments, stream and scratch."""
    functions = {k: v for k, v in vars(module).items() if k.startswith("_launch_")}
    calls = []

    def save(name, *args, **kwargs):
        calls.append((name, partial(functions[name], *args, **kwargs)))
        return functions[name](*args, **kwargs)

    try:
        for name in functions:
            setattr(module, name, partial(save, name))
        launch, _ = compare.fly(module, gpu)
        launch()
    finally:
        for name, f in functions.items():
            setattr(module, name, f)
    labeled = {}
    regular = light = 0
    for name, call in calls:
        if "worklist" in name or "schedule" in name:
            stage = "schedule"
        elif "palette" in name:
            stage = "palette"
        elif "tail" in name:
            stage = "tail_down"
        elif "light" in name:
            stage = ("light_gate_up", "light_down")[light]
            light += 1
        elif any(key in name for key in ("project", "gate", "down")):
            stage = ("gate_up", "down", "tail_down")[regular]
            regular += 1
        elif name == "_launch_moe_nvfp4":
            stage = "reduce"
        else:
            raise ValueError(f"Unrecognized launch {name}")
        if stage in labeled:
            raise ValueError(f"Repeated stage {stage}")
        labeled[stage] = call
    assert regular in (2, 3) and "reduce" in labeled
    return labeled


def profile(modules, label, checkpoint, args):
    x, *_, weights, ids = compare.inputs(label, checkpoint)
    active = int((ids.flatten().bincount() > 0).sum())
    copies = math.ceil(64 * 2**20 / (active * compare.H * compare.I * 3 * 9 // 16))
    tensors = [checkpoint] + [
        tuple(t.clone() for t in checkpoint) for _ in range(copies - 1)
    ]
    stream = torch.cuda.current_stream()
    grouped = defaultdict(list)
    for name, module in modules.items():
        for storage in tensors:
            calls = launches(module, (x, *storage, weights, ids))
            for stage, call in calls.items():
                grouped[f"{name}/{stage}"].append(call)
    stream.synchronize()
    graphs = {}
    for key, group in grouped.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for call in group:
                call()
        for _ in range(3):
            graph.replay()
        graphs[key] = graph
    result = compare.measure(
        {k: g.replay for k, g in graphs.items()},
        stream,
        args.rounds,
        args.repeats,
        args.seed,
        copies,
    )
    result["copies"] = copies
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variants", nargs="+")
    p.add_argument("--cases", nargs="+", default=["d1", "d64", "m1224", "p8k"])
    p.add_argument("--source-dir")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=531)
    args = p.parse_args()
    modules = {n: compare.load(n, args.source_dir) for n in args.variants}
    data = {"cases": {}, "software": compare.metadata(args)}
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        checkpoint = compare.tensors()
        for label in args.cases:
            data["cases"][label] = profile(modules, label, checkpoint, args)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
