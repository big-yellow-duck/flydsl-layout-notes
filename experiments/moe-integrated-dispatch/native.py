"""Exercise the integrated launchers against the existing native ROCm Triton controls."""

import argparse
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import integration as env
import torch
from integration import compare
from profile_dispatch import CASES
from replay_dispatch import copies_for


def pair(kind, gpu, dense, token_count, active, expected, changed, seed):
    x, *packed, weights, ids = gpu
    shape = (token_count, *env.QWEN)
    preset, modules = env.pair(kind, shape)
    module = modules["integrated"]
    api = getattr(module, "moe_" + kind)
    params = dense if kind == "bf16" else packed
    copies = copies_for(kind, active)
    functions = {"triton": [], "integrated": []}
    options = {}
    for index in range(copies):
        p = tuple(w.clone() for w in params) if index else params
        inputs = (x, *p, weights, ids)
        if kind == "bf16":
            baseline = env.ownership.triton_experts_call(shape, inputs)
        else:
            baseline, options = compare.triton(inputs)
        functions["triton"].append(baseline)
        functions["integrated"].append(
            partial(
                api,
                *inputs,
                out=torch.empty_like(x),
                workspace=env.allocate(module, shape),
            )
        )
    stream = torch.cuda.current_stream()
    original = ids.clone(), weights.clone()
    errors, graphs, outputs = {}, {}, {}
    for name, calls in functions.items():
        for _ in range(2):
            for call in calls:
                compare.check(call(), expected)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs[name] = [call() for call in calls]
        graphs[name] = graph
        errors[name] = []
        for new_ids, new_weights, oracle in (
            ((ids + 1) % compare.E, weights.flip(1), changed),
            (*original, expected),
        ):
            ids.copy_(new_ids)
            weights.copy_(new_weights)
            for out in outputs[name]:
                out.fill_(float("nan"))
            graph.replay()
            errors[name].append(
                max(compare.check(out, oracle) for out in outputs[name])
            )
    for _ in range(4):
        for graph in graphs.values():
            graph.replay()
    repeats = (
        12
        if token_count <= 4
        else 4
        if token_count <= 128
        else 2
        if token_count <= 1000
        else 1
    )
    record = compare.measure(
        {k: g.replay for k, g in graphs.items()}, stream, 12, repeats, seed, copies
    )
    record["comparison"] = compare.compare(record, "triton", "integrated")
    record.update(preset=preset.name, copies=copies, max_abs_error=errors)
    if options:
        record["triton_tiles"] = options
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = env.report(__file__)
    data.update(
        software=compare.metadata(SimpleNamespace(variants=["bf16", "triton"])),
        cases={},
        seed=5021,
        rounds=12,
    )
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        checkpoint = compare.tensors()
        dense = compare.expand(checkpoint)
        for i, name in enumerate(CASES):
            gpu = compare.inputs(name, checkpoint)
            ids = gpu[-1]
            active = int((ids.flatten().bincount(minlength=compare.E) > 0).sum())
            expected = compare.reference(gpu, dense)
            changed = compare.reference(
                (*gpu[:-2], gpu[-2].flip(1), (ids + 1) % compare.E), dense
            )
            record = {
                "tokens": len(ids),
                "active": active,
                "sha256": compare.digest(
                    compare.REPLAYS / (compare.CASES.get(name, name) + ".npz")
                ),
            }
            for kind in env.KINDS:
                record[kind] = pair(
                    kind,
                    gpu,
                    dense,
                    len(ids),
                    active,
                    expected,
                    changed,
                    data["seed"] + i,
                )
                print(name, kind, record[kind]["median_us"], flush=True)
            data["cases"][name] = record
            if args.output:
                env.save(args.output, data)
    if not args.output:
        env.save(None, data)


if __name__ == "__main__":
    main()
