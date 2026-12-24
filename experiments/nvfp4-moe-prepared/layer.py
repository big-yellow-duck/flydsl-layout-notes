"""Measure prepared weights through the complete integrated W4A16 graph."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from common import (
    HERE,
    MOE,
    SHAPES,
    capture,
    digest,
    interleave,
    measure,
    metadata,
    module,
    panel,
    show,
    write,
)
from readers import VARIANTS, generate, pitch

TRACES = {
    1: "decode-m1-p50",
    8: "decode-m8-p50",
    64: "decode-m64-p50",
    316: "mixed-129-512-p50",
    632: "mixed-513-1023-p95",
    8027: "prefill-4097-8192-p50",
}
CASES = {
    "Qwen4": list(TRACES),
    "Inkling": [1, 16, 256, 1024],
    "Gemma4": [1, 632],
    "Qwen3": [1, 632],
    "Qwen3.8": [1, 632],
}
ACT = {"Inkling": ("situ", 7.0, 7.0), "Gemma4": "gelu_tanh"}


def fixture(model, t):
    h, i, e, top = SHAPES[model]
    seed = 3682 + list(SHAPES).index(model) * 10000 + t
    rng = torch.Generator(device="cuda").manual_seed(seed)
    kw = {"generator": rng, "device": "cuda"}

    def bank(n, k):
        return (
            torch.randint(256, (e, n, k // 2), dtype=torch.uint8, **kw),
            torch.randint(32, 57, (e, n, k // 16), dtype=torch.uint8, **kw),
            (0.27 + 0.17 * torch.rand(e, **kw)) / k**0.5,
        )

    w1, s1, g1 = bank(2 * i, h)
    w2, s2, g2 = bank(h, i)
    x = torch.randn(t, h, dtype=torch.bfloat16, **kw)
    trace = None
    if model == "Qwen4":
        path = (
            HERE.parent
            / "qwen4-bf16-comparison/routing/replays/queue1"
            / (TRACES[t] + ".npz")
        )
        trace = digest(path)
        with np.load(path) as f:
            ids = torch.from_numpy(f["topk_ids"]).cuda().contiguous()
            wt = torch.from_numpy(f["topk_weights"]).cuda().contiguous()
    else:
        wt, ids = torch.rand(t, e, **kw).topk(top)
        wt, ids = wt.softmax(1), ids.int()
    assert ids.shape == (t, top)
    return (x, w1, w2, s1, s2, g1, g2, wt, ids), seed, trace


def run(mods, model, t):
    tensors, seed, trace = fixture(model, t)
    x, w1, w2, s1, s2, g1, g2, wt, ids = tensors
    h, i, e, top = SHAPES[model]
    shape = (t, h, e, i, top)
    stock = mods["11"]
    schedule = stock["select_schedule"](*shape).name
    activation = ACT.get(model, "silu")
    workspace = {
        key: torch.empty(size, dtype=dtype, device="cuda")
        for key, size, dtype in stock["_workspace_spec"](shape)
    }
    table = ids.new_empty(2 * e, 256, 4)

    def build():
        stock["_launch_palette_impl"](
            g1,
            g2,
            table,
            ids.view(-1),
            e,
            e,
            False,
            stock["fx"].Stream(torch.cuda.current_stream()),
        )

    original = ids.clone()
    changed = ids.roll(2, 1)
    changed[:, 0] = -1
    changed[:, 1] = e
    changed[:, 2] = changed[:, 3]
    changed[:, 4] = (changed[:, 4] + 1) % e
    references = [
        stock["moe_nvfp4"](*tensors[:-1], r, activation=activation)
        for r in [original, changed]
    ]
    out = torch.empty_like(x)
    data = {}
    forward = {}
    setup = {}
    errors = {}
    for name, mod in mods.items():
        if name.startswith("four") and (
            schedule not in ("DIRECT", "STRIPS", "MIXED", "BATCHED")
            or stock["dot_layout"](h, True)[1] <= 4
            and (
                schedule not in ("DIRECT", "STRIPS")
                or stock["dot_layout"](i, False)[1] <= 4
            )
        ):
            continue
        if name == "wide" and h % 256 and i % 256:
            continue
        args = {}
        ops = []
        matrices = []
        gate, down, _ = VARIANTS.get(name, ("", "", 32))
        for tensor, mode, k, label, unit in [
            (w1, gate, h, "w", 2),
            (w2, down, i, "w", 2),
            (s1, gate, h, "s", 16),
            (s2, down, i, "s", 16),
        ]:
            if mode == "pair" or label in mode:
                width = pitch(mode, k) // unit
                key = (tensor.data_ptr(), width, mode == "pair")
                if key not in data:
                    data[key] = (
                        interleave(tensor)
                        if mode == "pair"
                        else panel(tensor, 16, width)
                    )
                converted, copy, pad = data[key]
                assert pad == 0
                ops.append(copy)
                tensor = converted.view_as(tensor)
            matrices.append(tensor)

        def convert(ops=ops):
            for copy in ops:
                copy()
            build()

        if name != "11":
            args["prepared"] = table
            setup[name] = (capture(convert),)

        def call(mod=mod, args=args, matrices=matrices):
            mod["moe_nvfp4"](
                x,
                *matrices,
                g1,
                g2,
                wt,
                ids,
                out=out,
                workspace=workspace,
                activation=activation,
                **args,
            )

        forward[name] = (capture(call),)
        errors[name] = []
        if name != "11":
            table.zero_()
            setup[name][0].replay()
        for routes, ref in zip((original, changed), references, strict=True):
            ids.copy_(routes)
            out.fill_(float("nan"))
            forward[name][0].replay()
            diff = (out.float() - ref.float()).abs().max().item()
            errors[name].append(diff)
            if name.startswith("four"):
                torch.testing.assert_close(out, ref, atol=0.008, rtol=0.018)
            else:
                assert torch.equal(out, ref), (model, t, name, diff)
        ids.copy_(original)
        print(model, t, name, errors[name], flush=True)
    steady = measure(forward, 2 * len(forward), repeats=8 if t <= 8 else 1, warm=True)
    setup_us = measure(setup, 5)
    single = measure(
        {n: setup.get(n, ()) + g for n, g in forward.items()}, 6, warm=True
    )
    print(model, t, schedule, show(steady), flush=True)
    return {
        "case": f"{model}/{t}",
        "seed": seed,
        "trace": trace,
        "schedule": schedule,
        "errors": errors,
        "steady": steady,
        "setup": setup_us,
        "single": single,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--models", nargs="+", default=list(CASES))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    sources = [MOE, Path(__file__), HERE / "common.py", HERE / "readers.py"]
    report = {
        "device": metadata(),
        "sources": {p.name: digest(p) for p in sources},
        "cases": [],
    }
    if args.resume:
        import json

        prior = json.loads(args.output.read_bytes())
        assert report == {**prior, "cases": []}
        report = prior
    with tempfile.TemporaryDirectory() as tmp:
        for model in args.models:
            h, i, _, _ = SHAPES[model]
            mods = {
                n: module(Path(tmp) / f"{model}_{n}.py", generate(n, h, i))
                for n in ["11", *VARIANTS]
            }
            for t in CASES[model]:
                if any(r["case"] == f"{model}/{t}" for r in report["cases"]):
                    continue
                report["cases"].append(run(mods, model, t))
                write(args.output, report)


if __name__ == "__main__":
    main()
