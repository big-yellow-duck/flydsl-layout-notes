"""Measure fused forwards from persistent PyTorch-prepared weights on gfx11."""

import argparse
import json
import tempfile
from functools import partial
from pathlib import Path
from statistics import median

import flydsl
import torch
from recode import build, prepare
from standalone import (
    PROTOCOL_M,
    PROTOCOL_WEIGHTS,
    REVISION,
    ROTATION,
    SEEDS,
    SNAPSHOT,
    activations,
    capture,
    compare,
    measure,
    projection,
)

NAMES = ("raw", "finite", "bridge", "rotated", "exact", "raw_128_64", "exact_128_64")
PAIRS = [("raw", v) for v in NAMES[1:]] + [
    ("bridge", "exact"),
    ("raw_128_64", "exact_128_64"),
    ("exact", "exact_128_64"),
]
REPLAYS = 2


def case(name, fns, sizes, seeds, replays, pairs):
    weights = [projection(name, SNAPSHOT, i) for i in range(ROTATION)]
    n, k = weights[0][0].shape
    inputs = {v: [prepare(v, b, s) for b, s in weights] for v in fns}
    result = {"shape": [n, k], "cases": {}}
    for m in sizes:
        xs = [activations(m, k, SEEDS[0] + j) for j in range(ROTATION)]
        storage = [
            torch.full((m + 2, n), -99, dtype=torch.bfloat16, device="cuda") for x in xs
        ]
        outs = [t[1:-1] for t in storage]
        graphs = {
            v: capture(
                [
                    partial(fn, x, b, s, out=y)
                    for x, (b, s), y in zip(xs, inputs[v], outs, strict=True)
                ]
            )
            for v, fn in fns.items()
        }
        for seed in seeds:
            for j, x in enumerate(xs):
                x.copy_(activations(m, k, seed + j))
            graphs["raw"].replay()
            refs = [y.clone() for y in outs]
            for v, graph in graphs.items():
                for y in outs:
                    y.fill_(float("nan"))
                graph.replay()
                for y, r, buf in zip(outs, refs, storage, strict=True):
                    assert torch.equal(y, r), (name, m, v, seed)
                    assert (buf[[0, -1]] == -99).all().item()
        times = measure(graphs, replays=replays, seeds=seeds)
        us = {v: median(x for seed in times for x in seed[v]) for v in fns}
        comparisons = {
            f"{a}/{b}": compare(
                times, a, b, len(sizes) * len(PROTOCOL_WEIGHTS) * len(pairs)
            )
            for a, b in pairs
        }
        result["cases"][m] = {"us": us, "comparisons": comparisons, "samples_us": times}
        print(
            name,
            m,
            {v: round(x, 1) for v, x in us.items()},
            [p for p, r in comparisons.items() if r["win"]],
            flush=True,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument(
        "--bridge",
        action="store_true",
        help="Check ordinary FP8 panels with the FP16 bridge across every M.",
    )
    runs.add_argument(
        "--repeat-medium",
        action="store_true",
        help="Use fresh seeds, four replays and an additional decoder control.",
    )
    args = parser.parse_args()
    if args.bridge:
        names = ("raw", "bridge_128_64")
        sizes, seeds, replays = PROTOCOL_M, (8209, 9281, 13649), 2
        pairs = [names]
        output = Path(__file__).with_name("bridge.json")
    elif args.repeat_medium:
        names = ("raw", "raw_128_64", "bridge_128_64", "exact_128_64")
        sizes, seeds, replays = (32, 64), (1427, 3967, 8597), 4
        pairs = [(v, "exact_128_64") for v in names[:-1]]
        pairs.extend((v, "bridge_128_64") for v in names[:2])
        output = Path(__file__).with_name("medium.json")
    else:
        names, sizes, seeds, replays, pairs = NAMES, PROTOCOL_M, SEEDS, REPLAYS, PAIRS
        output = Path(__file__).with_suffix(".json")
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    data = {
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "flydsl": flydsl.__version__,
        "hip": torch.version.hip,
        "revision": REVISION,
        "rotation": ROTATION,
        "rounds": 11,
        "seeds": seeds,
        "replays": replays,
        "weights": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        fns = {v: build(v, tmp) for v in names}
        for name in PROTOCOL_WEIGHTS:
            data["weights"][name] = case(name, fns, sizes, seeds, replays, pairs)
            output.write_text(json.dumps(data, indent=2) + "\n")
