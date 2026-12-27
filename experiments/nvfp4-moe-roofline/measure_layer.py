"""Measure the unmodified NVFP4 dispatch in a graph or a separate counter pass."""

import argparse
import ctypes
import json
import math
import runpy
import sys
from pathlib import Path
from statistics import median

import torch

HERE = Path(__file__).resolve().parent
PREPARED = HERE.parent / "nvfp4-moe-prepared"
sys.path.insert(0, str(PREPARED))

from common import MOE, SHAPES, capture, digest, measure, metadata
from layer import ACT, CASES, TRACES, fixture

TRACES.update({16: "decode-m16-p50", 1224: "mixed-1024-2048-p50"})
GRID = {**CASES, "Qwen4": sorted(TRACES)}


def control(active):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    toggle = lib.roctxProfilerResume if active else lib.roctxProfilerPause
    assert toggle(ctypes.c_uint64(0)) == 0


def bench(m, model, t, profile):
    data, seed, trace = fixture(model, t)
    x, *weights, wt, ids = data
    h, i, e, s = SHAPES[model]
    shape = (t, h, e, i, s)
    schedule = m["select_schedule"](*shape).name
    activation = ACT.get(model, "silu")
    counts = torch.bincount(ids.flatten().long(), minlength=e).tolist()
    assert len(counts) == e and sum(counts) == s * t
    used = e - counts.count(0)
    copies = math.ceil((64 * 2**20) / (used * 3 * h * i * 9 // 16))
    banks = [weights] + [[u.clone() for u in weights] for _ in range(copies - 1)]
    outs = [torch.empty_like(x) for _ in banks]
    work = {
        name: torch.empty(size, dtype=dtype, device=x.device)
        for name, size, dtype in m["_workspace_spec"](shape)
    }

    def layer(idx):
        m["moe_nvfp4"](
            x,
            *banks[idx],
            wt,
            ids,
            activation=activation,
            out=outs[idx],
            workspace=work,
        )

    def replay():
        for idx in range(copies):
            layer(idx)

    ref = m["moe_nvfp4"](*data, activation=activation)
    assert torch.isfinite(ref).all()
    result = {
        "model": model,
        "shape": shape,
        "schedule": schedule,
        "seed": seed,
        "trace": trace,
        "activation": activation,
        "counts": counts,
        "copies": copies,
    }
    if profile:
        for _ in range(3):
            replay()
            torch.cuda.synchronize()
            control(True)
            try:
                layer(0)
                torch.cuda.synchronize()
            finally:
                control(False)
    else:
        graph = capture(replay)
        for out in outs:
            out.fill_(float("nan"))
        graph.replay()
        for out in outs:
            assert torch.equal(out, ref)
        result["us"] = [
            v / copies for v in measure({"layer": (graph,)}, 21, warm=True)["layer"]
        ]
    assert torch.equal(outs[0], ref)
    if "total" in work:
        result["total"] = work["total"].tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    m = runpy.run_path(str(MOE))
    files = (MOE, Path(__file__), PREPARED / "common.py", PREPARED / "layer.py")
    doc = {
        "device": metadata(),
        "sources": {p.name: digest(p) for p in files},
        "cases": [],
    }
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for model, ts in GRID.items():
            for t in ts:
                case = bench(m, model, t, args.profile)
                print(
                    model, t, case["schedule"], median(case.get("us", [0])), flush=True
                )
                doc["cases"].append(case)
                args.output.write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
