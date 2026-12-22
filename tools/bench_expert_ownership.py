"""Measure complete BF16 MoE graph replays with identical preselected routes."""

import csv
import runpy
import statistics
import sys
import time
from pathlib import Path

import torch


def main():
    root = (
        Path(__file__).resolve().parents[1] / "lessons/01-gpu-programming/15-bf16-moe"
    )
    paths = [
        root / "00-naive/solution.py",
        *sorted((root / "expert-ownership").glob("*/solution.py")),
    ]
    variants = {p.parent.name: runpy.run_path(str(p)) for p in paths}
    baseline = variants["00-naive"]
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
        ]
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for shape in [(16, 2048, 256, 512, 8), (337, 128, 16, 64, 4)]:
            tokens, _, experts, _, top_k = shape
            inputs = baseline["make_inputs"](*shape)
            for routing in ("balanced", "skewed"):
                ids = torch.arange(tokens * top_k).reshape(tokens, top_k) % experts
                if routing == "skewed":
                    ids[: 4 * tokens // 5] = torch.arange(top_k)
                inputs[-1].copy_(ids)
                gpu = tuple(t.cuda() for t in inputs)
                expected = baseline["reference"](*gpu)
                for name, lesson in variants.items():
                    out = torch.empty_like(gpu[0])
                    workspace = {
                        key: torch.empty(dims, device="cuda", dtype=dtype)
                        for key, dims, dtype in lesson["_workspace_spec"](shape)
                    }
                    launch = lesson["moe_bf16"]
                    launch(*gpu, out=out, workspace=workspace)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        launch(*gpu, out=out, workspace=workspace)
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.testing.assert_close(out, expected, atol=0.008, rtol=0.018)
                    error = (out - expected).abs().max().item()
                    times = []
                    for _ in range(5):
                        stream.synchronize()
                        start = time.perf_counter_ns()
                        graph.replay()
                        stream.synchronize()
                        times.append((time.perf_counter_ns() - start) / 1000)
                    writer.writerow(
                        [
                            device.gcnArchName.split(":")[0],
                            *shape,
                            routing,
                            name,
                            round(statistics.median(times), 2),
                            error,
                        ]
                    )
                    sys.stdout.flush()
                    del graph


if __name__ == "__main__":
    main()
