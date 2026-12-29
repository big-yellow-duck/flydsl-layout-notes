"""Interleaved graph replays of column strips with runtime and persistent palettes."""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import baseline
import persistent
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import compare

CASES = (
    "d1",
    "decode-m2-p50",
    "decode-m2-p95",
    "answer-majority-2-8-p95",
    "decode-m4-p50",
    "d4",
    "reasoning-majority-2-8-p50",
    "decode-m8-p50",
    "decode-m8-p95",
    "reasoning-majority-2-8-p95",
)
ROUNDS = 60
SEED = 421


def capture(module, gpu, params, stream, shared):
    x, *_, weights, ids = gpu
    shape = module.LayerShape(len(x), compare.H, compare.E, compare.I, compare.TOP)
    sizes = module.workspace_shapes(shape)
    if shared:
        scratch = tuple(x.new_empty(size) for size in sizes[:2])
        buffers = [(*scratch, x.new_empty(sizes[2])) for _ in params]
    else:
        buffers = [tuple(x.new_empty(size) for size in sizes) for _ in params]

    def run():
        for checkpoint, (ws13, ws2, out) in zip(params, buffers, strict=True):
            module.moe_nvfp4(
                x, *checkpoint, weights, ids, out=out, workspace13=ws13, workspace2=ws2
            )

    for _ in range(3):
        run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    return graph, buffers


def case(name, checkpoint, dense, stream, shared):
    gpu = compare.inputs(name, checkpoint)
    ids, weights = gpu[-1], gpu[-2]
    active = ids.unique().numel()
    copies = (
        16
        if shared
        else math.ceil(64 * 2**20 / (active * compare.H * compare.I * 3 // 16 * 9))
    )
    params = [checkpoint] + [
        tuple(t.clone() for t in checkpoint) for _ in range(copies - 1)
    ]
    static = [(*p[:4], persistent.prepare_palette(*p[4:])) for p in params]
    graphs = {
        "baseline": capture(baseline, gpu, params, stream, shared),
        "persistent": capture(persistent, gpu, static, stream, shared),
    }
    original = ids.clone(), weights.clone()
    errors = {}
    for state in ("changed", "original"):
        ids.copy_((original[0] + 1) % compare.E if state == "changed" else original[0])
        weights.copy_(original[1].flip(1) if state == "changed" else original[1])
        expected = compare.reference(gpu, dense)
        outputs = []
        for graph, buffers in graphs.values():
            for _, _, out in buffers:
                out.fill_(float("nan"))
                outputs.append(out)
            graph.replay()
        errors[state] = max(compare.check(out, expected) for out in outputs)
        assert all(torch.equal(out, outputs[0]) for out in outputs)
    launches = {k: g.replay for k, (g, _) in graphs.items()}
    for _ in range(20):
        for replay in launches.values():
            replay()
    report = compare.measure(
        launches, stream, ROUNDS, 3 if shared else 12, SEED + len(ids), copies
    )
    result = compare.compare(report, "baseline", "persistent")
    fixture = compare.REPLAYS / (compare.CASES.get(name, name) + ".npz")
    report.update(
        tokens=len(ids),
        active=active,
        copies=copies,
        trace=fixture.stem,
        sha256=compare.digest(fixture),
        comparison=result,
        max_error=errors,
        baseline_palette_bytes=min(ids.numel(), compare.E) * 8192,
        persistent_bytes=static[0][-1].nbytes,
    )
    print(name, report["median_us"], result, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Rotate 16 layer copies and reuse scratch across them",
    )
    args = parser.parse_args()
    report = {
        "software": compare.metadata(SimpleNamespace(variants=[])),
        "sources": {p.name: compare.digest(p) for p in HERE.glob("*.py")},
        "seed": SEED,
        "shared": args.shared,
        "rounds": ROUNDS,
        "cases": {},
    }
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        stream = torch.cuda.current_stream()
        checkpoint = compare.tensors()
        dense = compare.expand(checkpoint)
        for _ in range(5):
            persistent.prepare_palette(*checkpoint[4:])
        stream.synchronize()
        samples = []
        for _ in range(50):
            start = time.perf_counter_ns()
            table = persistent.prepare_palette(*checkpoint[4:])
            stream.synchronize()
            samples.append((time.perf_counter_ns() - start) / 1000)
            del table
        report.update(setup_us=samples, setup_median_us=statistics.median(samples))
        for name in CASES:
            report["cases"][name] = case(name, checkpoint, dense, stream, args.shared)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
