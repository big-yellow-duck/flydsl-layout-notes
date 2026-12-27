"""Interleave decoder or complete projection graph replays on five expert shapes."""

import argparse
import itertools
import json
import runpy
import statistics
import sys
from pathlib import Path

import candidates as c
import flydsl
import torch

ROOT = Path(__file__).resolve().parent
SHAPES = [
    ("Qwen4", 2048, 512, 256, 8),
    ("Qwen3", 2048, 768, 128, 8),
    ("Qwen3.8", 2560, 640, 512, 10),
    ("Inkling", 2304, 1152, 128, 8),
    ("Gemma4", 2816, 704, 128, 8),
]
TRACK = ROOT.parents[1] / "lessons/01-gpu-programming/17-quantized-moe/nvfp4/format"
LESSONS = {
    "one": "01-expert-weights",
    "two": "02-nibble-pairs",
    "four": "03-wide-loads",
}
PROJECTIONS = {
    "arith16": "04-inline-dot",
    "reg16": "05-register-lookup",
    "palette16": "06-route-palettes",
}
VARIANTS = {
    "arith16": c.ARITH,
    "reg16": c.REGISTER,
    "palette16": c.PALETTE,
    "split": c.SPLIT,
    "weights": c.WEIGHTS,
    "scales": c.SCALES,
    "panels": c.BOTH,
}


def orders(count):
    # Rotate the order, then repeat in reverse for odd candidate counts.
    base = [0] + [
        i // 2 + 1 if i % 2 == 0 else count - 1 - i // 2 for i in range(count - 1)
    ]
    for cycle in range(2 if count % 2 else 1):
        for j in range(count):
            yield [(i + j) % count for i in (base if not cycle else base[::-1])]


def time_case(methods, ref, warm=False):
    out = torch.empty_like(ref)
    graphs = {}
    for name, fn in methods.items():
        out.fill_(float("nan"))
        fn(out)
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), (
            name,
            "eager",
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn(out)
        out.fill_(float("nan"))
        g.replay()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), (
            name,
            "graph",
        )
        graphs[name] = g
    names = list(graphs)
    times = {key: [] for key in graphs}
    for _ in range(3):
        for g in graphs.values():
            g.replay()
    torch.cuda.synchronize()
    schedule = list(orders(len(names)))
    for order in schedule * max(1, (20 + len(schedule) - 1) // len(schedule)):
        for i in order:
            name = names[i]
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            if warm:
                graphs[name].replay()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 1000)
    return times


def compare(modules, projections, inputs, x, confirm):
    # The materialized graph ends at BF16. The projection graph ends at a
    # complete FP32 dot per route and output channel, including wave reduction.
    dense = modules["one"]["_reference"](*inputs)
    assert torch.isfinite(dense).all()
    reference = torch.empty(dense.shape[:2], device=x.device, dtype=torch.float32)
    c.candidate(inputs, x, dense, reference, 16, c.DENSE, True)
    terms = x[:, None, :].float() * dense.float()
    bound = terms.abs().sum(-1) * 2e-6
    assert ((terms.sum(-1) - reference).abs() <= bound).all()
    del terms
    tmp = torch.empty_like(dense)

    def materialize(out):
        modules["four"]["decode_experts"](*inputs, out=tmp)
        c.candidate(inputs, x, tmp, out, 16, c.DENSE, True)

    expand = {
        name: lambda out, fn=m["decode_experts"]: fn(*inputs, out=out)
        for name, m in modules.items()
    }
    dots = {"materialize": materialize}
    for name, method in VARIANTS.items():
        expand[name] = lambda out, m=method: c.candidate(
            inputs, x, tmp, out, 16, m, False
        )
        if name in projections:
            dots[name] = lambda out, fn=projections[name]: fn(*inputs, x, out=out)
        else:
            dots[name] = lambda out, m=method: c.candidate(
                inputs, x, tmp, out, 16, m, True
            )
    for name, method in [("reg8", c.REGISTER), ("palette8", c.PALETTE)]:
        expand[name] = lambda out, m=method: c.candidate(
            inputs, x, tmp, out, 8, m, False
        )
    if confirm:
        result = {}
        for label, methods, ref, chain in [
            ("bf16", expand, dense, ["one", "two", "four"]),
            ("dot", dots, reference, ["materialize", "arith16", "reg16", "palette16"]),
        ]:
            for a, b in itertools.pairwise(chain):
                result[label + "_" + b] = time_case(
                    {a: methods[a], b: methods[b]}, ref, warm=True
                )
        return result
    return {"bf16": time_case(expand, dense), "dot": time_case(dots, reference)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Time adjacent pairs with a warm replay before each sample",
    )
    args = parser.parse_args()
    modules = {
        name: runpy.run_path(str(TRACK / path / "solution.py"))
        for name, path in LESSONS.items()
    }
    projections = {
        name: runpy.run_path(str(TRACK.parent / "rdna3/format" / path / "solution.py"))[
            "project_experts"
        ]
        for name, path in PROJECTIONS.items()
    }
    props = torch.cuda.get_device_properties(0)
    info = {
        "gpu": props.name,
        "arch": props.gcnArchName,
        "flydsl": flydsl.__version__,
        "torch": torch.__version__,
        "hip": torch.version.hip,
    }
    cases = []
    for idx, (model, h, i, e, top) in enumerate(SHAPES):
        for proj, n, k in [("gate_up", 2 * i, h), ("down", h, i)]:
            seed = 1770 + 2 * idx + int(proj == "down")
            rng = torch.Generator(device="cuda").manual_seed(seed)
            w = torch.randint(
                256, (e, n, k // 2), device="cuda", dtype=torch.uint8, generator=rng
            )
            s = torch.randint(
                1, 127, (e, n, k // 16), device="cuda", dtype=torch.uint8, generator=rng
            )
            factors = (0.25 + torch.rand(e, device="cuda", generator=rng)) / k**0.5
            perm = torch.randperm(e, generator=rng, device="cuda", dtype=torch.int32)
            for pattern, ids in [
                ("distinct", perm[:top]),
                ("repeated", perm[:top].repeat(2)),
            ]:
                x = torch.randn(
                    (len(ids), k), device="cuda", dtype=torch.bfloat16, generator=rng
                )
                for task, us in compare(
                    modules, projections, (w, s, factors, ids), x, args.confirm
                ).items():
                    med = {key: round(statistics.median(t), 3) for key, t in us.items()}
                    print(model, proj, pattern, task, med, file=sys.stderr, flush=True)
                    cases.append(
                        {
                            "task": task,
                            "model": model,
                            "projection": proj,
                            "n": n,
                            "k": k,
                            "experts": e,
                            "seed": seed,
                            "pattern": pattern,
                            "ids": ids.tolist(),
                            "median_us": med,
                            "us": us,
                        }
                    )
            del w, s, factors
    print(json.dumps({"environment": info, "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
