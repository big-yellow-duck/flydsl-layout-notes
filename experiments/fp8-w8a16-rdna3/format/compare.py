"""Time the full graph from original inputs, preparation alone and reuse alone."""

import json
import runpy
from functools import partial
from statistics import median

import torch
from fused import matmul_fp8
from prepare import repack
from standalone import (
    LESSONS,
    PROTOCOL_M,
    PROTOCOL_WEIGHTS,
    REVISION,
    ROOT,
    ROTATION,
    SEEDS,
    SNAPSHOT,
    activations,
    capture,
    compare,
    measure,
    projection,
)


def forward(x, b, s, kind, packed, out):
    repack(b, kind, out=packed)
    matmul_fp8(x, packed, s, out=out)


def summary(graphs):
    samples = measure(graphs)
    us = {key: median(v for s in samples for v in s[key]) for key in graphs}
    return {"us": us, "samples_us": samples}


def case(name, raw):
    weights = [projection(name, SNAPSHOT, i) for i in range(ROTATION)]
    n, k = weights[0][0].shape
    packed = {
        kind: [repack(b, kind) for b, _ in weights] for kind in ("panels", "planes")
    }
    setup = {
        kind: capture(
            [
                partial(repack, b, kind, out=p)
                for (b, _), p in zip(weights, packs, strict=True)
            ]
        )
        for kind, packs in packed.items()
    }
    result = {"prep": summary(setup), "shape": [n, k], "cases": {}}
    print(name, result["prep"]["us"], flush=True)
    for m in PROTOCOL_M:
        a = [activations(m, k, SEEDS[0] + i) for i in range(ROTATION)]
        storage = [
            torch.full((m + 2, n), -99, dtype=torch.bfloat16, device="cuda")
            for _ in weights
        ]
        outs = [s[1:-1] for s in storage]
        graphs = {
            "raw": capture(
                [
                    partial(raw, x, b, s, out=c)
                    for x, (b, s), c in zip(a, weights, outs, strict=True)
                ]
            )
        }
        for kind, packs in packed.items():
            graphs[kind] = capture(
                [
                    partial(matmul_fp8, x, p, s, out=c)
                    for x, p, (_, s), c in zip(a, packs, weights, outs, strict=True)
                ]
            )
            graphs[kind + "_full"] = capture(
                [
                    partial(forward, x, b, s, kind, p, c)
                    for x, (b, s), p, c in zip(a, weights, packs, outs, strict=True)
                ]
            )
        for seed in SEEDS:
            for i, x in enumerate(a):
                x.copy_(activations(m, k, seed + i))
            graphs["raw"].replay()
            refs = [c.clone() for c in outs]
            for key, graph in graphs.items():
                if key.endswith("_full"):
                    for hi, lo in packed[key.removesuffix("_full")]:
                        hi.zero_()
                        lo.zero_()
                for c in outs:
                    c.fill_(float("nan"))
                graph.replay()
                for c, r, buf in zip(outs, refs, storage, strict=True):
                    assert torch.equal(c, r), (name, m, key)
                    assert (buf[[0, -1]] == -99).all().item()
        row = summary(graphs)
        row["vs_raw"] = {
            key: compare(
                row["samples_us"],
                "raw",
                key,
                len(PROTOCOL_M) * len(PROTOCOL_WEIGHTS) * 4,
            )
            for key in graphs
            if key != "raw"
        }
        result["cases"][m] = row
        print(name, m, {key: round(x, 2) for key, x in row["us"].items()}, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    raw = runpy.run_path(str(LESSONS / "w8a16/03-dispatch/solution.py"))["matmul_fp8"]
    data = {
        "revision": REVISION,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "seeds": SEEDS,
        "rounds": 11,
        "replays": 4,
        "rotation": ROTATION,
        "weights": {},
    }
    for name in PROTOCOL_WEIGHTS:
        data["weights"][name] = case(name, raw)
        (ROOT / "fused.json").write_text(json.dumps(data, indent=2) + "\n")
