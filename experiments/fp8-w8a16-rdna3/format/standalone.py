"""Compare unscaled decoders on the same rotating checkpoint tensors."""

import json
import random
import runpy
import sys
from functools import partial
from pathlib import Path
from statistics import median

import flydsl
import torch

ROOT = Path(__file__).resolve().parent
LESSONS = ROOT.parents[2] / "lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3"
sys.path.insert(0, str(LESSONS / "w8a16"))
from benchmark import (
    PROTOCOL_M,
    PROTOCOL_WEIGHTS,
    ROTATION,
    SEEDS,
    capture,
    elapsed,
    paired_test,
)
from fixtures import REVISION, SNAPSHOT, activations, projection

__all__ = ["PROTOCOL_M", "PROTOCOL_WEIGHTS", "activations", "compare", "measure"]


def measure(graphs, replays=4, seeds=SEEDS):
    samples = []
    for seed in seeds:
        rng = random.Random(seed)
        times = {name: [] for name in graphs}
        order = list(graphs)
        for i in range(11):
            if i % 2 == 0:
                rng.shuffle(order)
            else:
                order.reverse()
            for name in order:
                times[name].append(elapsed(graphs[name], replays))
        samples.append(times)
    return samples


def compare(samples, a, b, tests):
    return paired_test(
        [[x / y for x, y in zip(s[a], s[b], strict=True)] for s in samples], tests
    )


def case(name):
    weights = [projection(name, SNAPSHOT, i)[0] for i in range(ROTATION)]
    n, k = weights[0].shape
    storage = [
        torch.full((n + 2, k), -99, dtype=torch.bfloat16, device="cuda")
        for _ in weights
    ]
    outputs = [s[1:-1] for s in storage]
    graphs = {}
    for label in ("01-half-bridge", "02-byte-lookup"):
        expand = runpy.run_path(
            str(
                LESSONS / "format" / label / "solution.py"
                if label.startswith("01")
                else ROOT / "lookup.py"
            )
        )["expand_fp8"]
        graphs[label] = capture(
            [
                partial(expand, b, out=out)
                for b, out in zip(weights, outputs, strict=True)
            ]
        )
        for b, out, s in zip(weights, outputs, storage, strict=True):
            assert torch.equal(
                out.view(torch.int16), b.float().bfloat16().view(torch.int16)
            )
            assert (s[[0, -1]] == -99).all().item()
            out.fill_(float("nan"))
    samples = measure(graphs)
    return {
        "shape": [n, k],
        "us": {key: median(v for s in samples for v in s[key]) for key in graphs},
        "comparison": compare(samples, *graphs, 3),
        "samples_us": samples,
    }


def main():
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    results = {
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "revision": REVISION,
        "seeds": SEEDS,
        "rounds": 11,
        "replays": 4,
        "rotation": ROTATION,
        "cases": {},
    }
    for name in ["out", "qkv", "qkvz"]:
        row = case(name)
        results["cases"][name] = row
        print(name, row["us"], row["comparison"], flush=True)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
