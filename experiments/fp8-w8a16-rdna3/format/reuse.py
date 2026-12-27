"""Measure the panel producer and a 64-call decode sequence including its preparation."""

import json
import runpy
from functools import partial
from statistics import median

import torch
from fused import matmul_fp8
from standalone import (
    LESSONS,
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

pack = runpy.run_path(str(LESSONS / "format/02-repack-panels/solution.py"))[
    "repack_fp8"
]
raw = runpy.run_path(str(LESSONS / "w8a16/03-dispatch/solution.py"))["matmul_fp8"]
USES = 64


def torch_pack(b, p):
    n, k = b.shape
    p.copy_(b.view(torch.uint8).view(n // 4, 4, k // 64, 64).transpose(1, 2))


def run(name):
    weights = [projection(name, SNAPSHOT, i) for i in range(ROTATION)]
    n, k = weights[0][0].shape
    panels = [pack(b) for b, _ in weights]
    pairs = list(zip(weights, panels, strict=True))
    for (b, _), p in pairs:
        assert torch.equal(p.transpose(1, 2).reshape(n, k), b.view(torch.uint8))
    prep = {
        "torch": capture([partial(torch_pack, b, p) for (b, _), p in pairs]),
        "flydsl": capture([partial(pack, b, out=p) for (b, _), p in pairs]),
    }
    samples = measure(prep)
    result = {
        "setup": {
            "samples_us": samples,
            "comparison": compare(samples, "torch", "flydsl", 3),
            "us": {key: median(v for s in samples for v in s[key]) for key in prep},
        }
    }
    print(name, result["setup"]["us"], result["setup"]["comparison"], flush=True)
    # Give each call distinct activation and output storage. Visit the layers in turn.
    for m in (1, 8):
        xs = activations(USES * ROTATION * m, k, SEEDS[0]).view(USES, ROTATION, m, k)
        y = torch.empty((USES, ROTATION, m, n), device="cuda", dtype=torch.bfloat16)
        inputs = [(p.view(n, k), p.view(-1)[:1]) for p in panels]

        def sequence(prepared, xs=xs, inputs=inputs, y=y):
            if prepared:
                for (b, _), p in pairs:
                    pack(b, out=p)
            for i in range(USES):
                for j, (b, s) in enumerate(weights):
                    if prepared:
                        matmul_fp8(xs[i, j], inputs[j], s, out=y[i, j])
                    else:
                        raw(xs[i, j], b, s, out=y[i, j])

        # capture() visits each supplied callable once. Each sequence already rotates three layers.
        graphs = {
            key: capture([partial(sequence, key == "panels")])
            for key in ("raw", "panels")
        }
        graphs["raw"].replay()
        expected = y.clone()
        y.fill_(float("nan"))
        for p in panels:
            p.zero_()
        graphs["panels"].replay()
        assert torch.equal(y, expected)
        samples = measure(graphs, replays=1)
        result[m] = {
            "samples_us_per_layer_sequence": samples,
            "comparison": compare(samples, "raw", "panels", 6),
            "us_per_call": {
                key: median(v for s in samples for v in s[key]) / USES for key in graphs
            },
        }
        print(name, m, result[m]["us_per_call"], result[m]["comparison"], flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    data = {
        "device": torch.cuda.get_device_name(),
        "revision": REVISION,
        "uses": USES,
        "rotation": ROTATION,
        "seeds": SEEDS,
        "cases": {},
    }
    for name in ("out", "qkv", "qkvz"):
        data["cases"][name] = run(name)
        (ROOT / "reuse.json").write_text(json.dumps(data, indent=2) + "\n")
