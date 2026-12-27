"""Bracket eager calls for rocprofv3. Only run.py measures graph latency."""

import argparse
import ctypes
import json
import tempfile
from pathlib import Path

import torch
from run import ACT, SHAPES, data_for, metadata, module, resolve, sha, source, workspace


def control(active):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    toggle = lib.roctxProfilerResume if active else lib.roctxProfilerPause
    assert toggle(ctypes.c_uint64(0)) == 0


def collect(mods, label, model, t):
    data, seed, trace = data_for(label, model, t)
    h, i, e, s = SHAPES[model]
    shape = t, h, e, i, s
    activation = ACT.get(model, "silu")
    out = torch.empty_like(data[0])
    oracle = mods["11"]["moe_nvfp4"](*data, activation=activation)
    pool = {}
    records = []
    for name, m in mods.items():
        work = workspace(m, shape, pool)
        for _ in range(3):
            m["moe_nvfp4"](*data, out=out, workspace=work, activation=activation)
            torch.cuda.synchronize()
            control(True)
            try:
                m["moe_nvfp4"](*data, out=out, workspace=work, activation=activation)
                torch.cuda.synchronize()
            finally:
                control(False)
            assert torch.equal(out, oracle)
        records.append(
            {
                "variant": name,
                "case": label,
                "seed": seed,
                "trace": trace,
                "shape": shape,
                "schedule": m["select_schedule"](*shape).name,
                "totals": work["total"].tolist(),
            }
        )
        print(label, name, records[-1]["totals"], flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        codes = {n: source(n) for n in ("11", "12")}
        mods = {
            n: module(Path(tmp) / ("lesson" + n + ".py"), code)
            for n, code in codes.items()
        }
        records = []
        for label, (model, t) in resolve(args.cases).items():
            records.extend(collect(mods, label, model, t))
        args.output.write_text(
            json.dumps(
                {
                    "environment": metadata(),
                    "sources": {k: sha(v.encode()) for k, v in codes.items()},
                    "records": records,
                },
                indent=1,
            )
            + "\n"
        )
