"""Check the BF16 MoE lesson progression with interleaved complete graph replays."""

import csv
import runpy
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1] / "lessons/01-gpu-programming/15-bf16-moe"
SHAPES = ((16, 2048, 256, 512, 8), (337, 128, 16, 64, 4))
ROUNDS = 9


def capture(lesson, shape, inputs, stream):
    out = torch.empty_like(inputs[0])
    workspace = {
        key: torch.empty(dims, device=out.device, dtype=dtype)
        for key, dims, dtype in lesson["_workspace_spec"](shape)
    }
    launch = lesson["moe_bf16"]
    launch(*inputs, out=out, workspace=workspace)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch(*inputs, out=out, workspace=workspace)
    # Keep the original graph pointers alive while changing the routing in place.
    return graph, out, workspace


def measure(graphs, stream, repeats):
    samples = {name: [] for name in graphs}
    names = list(graphs)
    for index in range(ROUNDS):
        order = names[index % len(names) :] + names[: index % len(names)]
        if index % 2:
            order.reverse()
        for name in order:
            graph = graphs[name][0]
            stream.synchronize()
            start = time.perf_counter_ns()
            for _ in range(repeats):
                graph.replay()
            stream.synchronize()
            samples[name].append(
                round((time.perf_counter_ns() - start) / (1000 * repeats), 3)
            )
    return samples


def faster(current, previous):
    wins = sum(c < p for c, p in zip(current, previous, strict=True))
    return statistics.median(current) < statistics.median(previous) and 2 * wins > len(
        current
    )


def main():
    paths = [
        ROOT / "00-naive/solution.py",
        *sorted((ROOT / "expert-ownership").glob("*/solution.py")),
    ]
    variants = {p.parent.name: runpy.run_path(str(p)) for p in paths}
    torch.set_num_threads(4)
    device = torch.cuda.get_device_properties(0)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "arch",
            "tokens",
            "hidden",
            "experts",
            "intermediate",
            "top_k",
            "routing",
            "lesson",
            "median_us",
            "max_abs_error",
            "replays",
            *[f"us_{i + 1}" for i in range(ROUNDS)],
        ]
    )
    stream = torch.cuda.Stream()
    failures = []
    with torch.cuda.stream(stream):
        for shape in SHAPES:
            tokens, _, experts, _, top_k = shape
            inputs = variants["00-naive"]["make_inputs"](*shape)
            gpu = tuple(t.cuda() for t in inputs)
            graphs = {
                name: capture(lesson, shape, gpu, stream)
                for name, lesson in variants.items()
            }
            for routing in ("balanced", "skewed"):
                ids = torch.arange(tokens * top_k).reshape(tokens, top_k) % experts
                if routing == "skewed":
                    ids[: 4 * tokens // 5] = torch.arange(top_k)
                gpu[-1].copy_(ids)
                expected = variants["00-naive"]["reference"](*gpu)
                errors = {}
                for name, (graph, out, workspace) in graphs.items():
                    out.fill_(float("nan"))
                    for tensor in workspace.values():
                        if tensor.is_floating_point():
                            tensor.fill_(float("nan"))
                    graph.replay()
                    torch.testing.assert_close(out, expected, atol=0.008, rtol=0.018)
                    errors[name] = (out - expected).abs().max().item()
                repeats = 1 if tokens == 16 else 20
                samples = measure(graphs, stream, repeats)
                previous = None
                for name, times in samples.items():
                    if previous and not faster(times, samples[previous]):
                        failures.append(
                            f"{shape} {routing}: {name} failed to beat {previous}"
                        )
                    previous = name
                    writer.writerow(
                        [
                            device.gcnArchName.split(":")[0],
                            *shape,
                            routing,
                            name,
                            statistics.median(times),
                            errors[name],
                            repeats,
                            *times,
                        ]
                    )
                    sys.stdout.flush()
            graphs.clear()
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
