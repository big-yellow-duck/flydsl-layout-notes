"""Precompile shape specializations with every route masked. No timings."""

import argparse
import tempfile
from pathlib import Path

import torch
from run import ACT, SHAPES, module, resolve, sha, source, workspace


def warm(m, model, t):
    h, i, e, s = SHAPES[model]
    shape = (t, h, e, i, s)
    data = []
    for n, k in ((2 * i, h), (h, i)):
        data.append(
            (
                torch.empty((e, n, k // 2), dtype=torch.uint8, device="cuda"),
                torch.empty((e, n, k // 16), dtype=torch.uint8, device="cuda"),
                torch.ones(e, device="cuda"),
            )
        )
    ids = torch.full((t, s), -1, dtype=torch.int32, device="cuda")
    x = torch.empty((t, h), dtype=torch.bfloat16, device="cuda")
    args = [u for pair in zip(*data, strict=True) for u in pair]
    m["moe_nvfp4"](
        x,
        *args,
        ids.float(),
        ids,
        activation=ACT.get(model, "silu"),
        out=torch.empty_like(x),
        workspace=workspace(m, shape),
    )
    torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    parser.add_argument("workers", type=int)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cache = {}
        jobs = [
            (v, *case)
            for v in args.variants
            for case in dict.fromkeys(resolve(args.cases).values())
        ]
        for name, model, t in jobs[args.index :: args.workers]:
            if name not in cache:
                code = source(name)
                cache[name] = module(
                    Path(tmp) / ("trial_" + sha(code.encode())[:16] + ".py"), code
                )
            warm(cache[name], model, t)
            print(name, model, t, flush=True)
