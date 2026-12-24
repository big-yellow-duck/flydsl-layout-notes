"""Sanity-check the Qwen4 schedule transitions on identical recorded routes."""

import argparse
import json
import runpy
from pathlib import Path

import torch
from measure_layer import MOE, SHAPES, capture, digest, fixture, measure, metadata

COMPARE = {
    16: ["STRIPS", "MIXED"],
    64: ["MIXED"],
    316: ["BATCHED", "MEDIUM"],
    632: ["MIXED", "LONG"],
    1224: ["LONG"],
    8027: ["MEDIUM"],
}


def case(m, t, other):
    data, seed, trace = fixture("Qwen4", t)
    h, i, e, s = SHAPES["Qwen4"]
    shape = (t, h, e, i, s)
    chosen = m["select_schedule"](*shape).name
    ref = m["moe_nvfp4"](*data)
    out = torch.empty_like(ref)
    graphs = {}
    errors = {}
    keep = []
    for name in [chosen, *other]:
        cfg = None if name == chosen else m["Schedule"][name]
        work = {
            key: torch.empty(size, dtype=dtype, device=out.device)
            for key, size, dtype in m["_workspace_spec"](shape, cfg)
        }
        keep.append(work)
        g = capture(
            lambda cfg=cfg, work=work: m["moe_nvfp4"](
                *data, out=out, workspace=work, config=cfg
            )
        )
        out.fill_(float("nan"))
        g.replay()
        torch.testing.assert_close(out, ref, rtol=0.018, atol=0.008)
        errors[name] = float((out.float() - ref.float()).abs().max())
        graphs[name] = (g,)
    us = measure(graphs, 24, warm=True)
    return {
        "t": t,
        "seed": seed,
        "trace": trace,
        "selected": chosen,
        "max_error": errors,
        "us": us,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    m = runpy.run_path(str(MOE))
    doc = {
        "source": digest(Path(__file__)),
        "lesson": digest(MOE),
        "device": metadata(),
        "cases": [],
    }
    for t, other in COMPARE.items():
        doc["cases"].append(case(m, t, other))
        print(t, flush=True)
        args.output.write_text(json.dumps(doc, indent=1) + "\n")
