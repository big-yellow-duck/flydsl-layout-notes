"""Compare captured routed-expert calls against each original standalone preset."""

import argparse
import math
import random
from pathlib import Path

import integration as env
import torch
from integration import changing, compare, replay

SUITES = ("queue1", "small", "int4")


def fixtures():
    for suite in SUITES:
        for name, row in replay.suite(suite):
            yield f"{suite}/{row['case']}", name, int(row["m"])


def copies_for(kind, active):
    # Rotate identical checkpoints through at least 64 MiB of active weights.
    elements = 3 * compare.H * compare.I * active
    size = 2 * elements if kind == "bf16" else 9 * elements // 16
    return math.ceil(64 * 2**20 / size)


class GraphPair:
    """Serial replays share input addresses and scratch, with distinct outputs."""

    def __init__(self, kind, gpu, dense, copies):
        x, *packed, weights, ids = gpu
        shape = (len(x), *env.QWEN)
        self.preset, modules = env.pair(kind, shape)
        params = dense if kind == "bf16" else packed
        self.buffers = [params] + [
            tuple(w.clone() for w in params) for _ in range(copies - 1)
        ]
        self.workspace, kwargs = env.shared_workspace(modules, shape)
        self.inputs = {}
        self.outputs = {}
        self.graphs = {}
        stream = torch.cuda.current_stream()
        for label, module in modules.items():
            launch = getattr(module, "moe_" + kind)
            outputs = [torch.empty_like(x) for _ in self.buffers]
            self.outputs[label] = outputs

            # Hold references to prepared palettes for the lifetime of each graph.
            self.inputs[label] = [
                compare.prepare_inputs(module, (x, *params, weights, ids))
                for params in self.buffers
            ]

            def run(
                launch=launch,
                outputs=outputs,
                scratch=kwargs[label],
                inputs=self.inputs[label],
            ):
                for args, out in zip(inputs, outputs, strict=True):
                    value = launch(*args, out=out, **scratch)
                    assert value is out

            for _ in range(2):
                run()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run()
            self.graphs[label] = graph

    def verify(self, expected):
        for label, graph in self.graphs.items():
            for value in self.workspace.values():
                value.fill_(float("nan") if value.is_floating_point() else -1)
            for out in self.outputs[label]:
                out.fill_(float("nan"))
            graph.replay()
        control = self.outputs["original"][0]
        for outputs in self.outputs.values():
            for out in outputs:
                assert torch.equal(out, control), self.preset
        return compare.check(control, expected)

    def timing(self, rounds, repeats, seed):
        stream = torch.cuda.current_stream()
        for _ in range(4):
            for graph in self.graphs.values():
                graph.replay()
        measurements = compare.measure(
            {label: g.replay for label, g in self.graphs.items()},
            stream,
            rounds,
            repeats,
            seed,
            len(self.buffers),
        )
        return {
            "preset": self.preset.name,
            "copies": len(self.buffers),
            "workspace_bytes": sum(
                v.numel() * v.element_size() for v in self.workspace.values()
            ),
            **measurements,
        }


def fixed_case(name, tokens, checkpoint, dense, rounds, seed):
    gpu = compare.inputs(name, checkpoint)
    weights, ids = gpu[-2:]
    assert len(ids) == tokens
    counts = ids.flatten().bincount(minlength=compare.E)
    active = int((counts > 0).sum())
    result = {
        "tokens": tokens,
        "active": active,
        "peak": int(counts.max()),
        "sha256": compare.digest(compare.REPLAYS / (name + ".npz")),
    }
    orig_ids, orig_weights = ids.clone(), weights.clone()
    shifted, flipped = (ids + 1) % compare.E, weights.flip(1)
    expected = compare.reference(gpu, dense)
    changed = compare.reference((*gpu[:-2], flipped, shifted), dense)
    repeats = 12 if tokens <= 4 else 4 if tokens <= 128 else 2 if tokens <= 1000 else 1
    for kind in env.KINDS:
        graphs = GraphPair(kind, gpu, dense, copies_for(kind, active))
        ids.copy_(shifted)
        weights.copy_(flipped)
        changed_error = graphs.verify(changed)
        ids.copy_(orig_ids)
        weights.copy_(orig_weights)
        error = graphs.verify(expected)
        data = graphs.timing(rounds, repeats, seed)
        data["max_abs_error"] = [error, changed_error]
        result[kind] = data
        del graphs
    return result


def rotating(checkpoint, dense, seed):
    # One graph per implementation throughout all 372 changes of hidden
    # states, top-k IDs and coefficients. Only verification is done here.
    batches = list(changing.inputs())
    random.Random(seed).shuffle(batches)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = torch.empty((64, compare.H), dtype=torch.bfloat16, device="cuda")
    ids, weights = (torch.empty_like(t) for t in batches[0][1:])
    gpu = (x, *checkpoint, weights, ids)
    pairs, errors = {}, {}
    for i, (label, new_ids, new_weights) in enumerate(batches):
        x.normal_(generator=gen)
        ids.copy_(new_ids)
        weights.copy_(new_weights)
        if i == 0:
            pairs = {k: GraphPair(k, gpu, dense, 1) for k in env.KINDS}
        expected = compare.reference(gpu, dense)
        errors[label] = {kind: pair.verify(expected) for kind, pair in pairs.items()}
        if (i + 1) % 64 == 0:
            print("Changed", i + 1, flush=True)
    assert len(errors) == len(batches) == 372
    return {"archive": compare.digest(changing.ARCHIVE), "max_abs_error": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=6017)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("Use a positive even number of rounds for both replay orders")
    data = {
        **env.report(__file__),
        "seed": args.seed,
        "rounds": args.rounds,
        "cases": {},
    }
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        checkpoint = compare.tensors()
        dense = compare.expand(checkpoint)
        for i, (key, name, tokens) in enumerate(fixtures()):
            print(i + 1, key, tokens, flush=True)
            data["cases"][key] = fixed_case(
                name, tokens, checkpoint, dense, args.rounds, args.seed + i
            )
            if args.output:
                env.save(args.output, data)
        data["changing"] = rotating(checkpoint, dense, args.seed)
    env.save(args.output, data)


if __name__ == "__main__":
    main()
