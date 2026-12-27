"""Time integrated projection stages on a controlled shape grid."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nvfp4-moe-prepared"))

from common import capture, digest, measure, metadata, panel, show, write
from panels import HERE, MOE, PREPARED, TEST, TOKENS, TOP, TRAIN, E, build, layouts
from prepare import project, workspace


def fixture(h, i, t, seed):
    kw = {
        "device": "cuda",
        "generator": torch.Generator(device="cuda").manual_seed(seed),
    }
    # Generate routes before every shape-dependent draw. A given T and seed
    # always see identical expert IDs and coefficients, even on the holdout.
    wt, ids = torch.rand(t, E, **kw).topk(TOP)
    x = torch.randn(t, h, dtype=torch.bfloat16, **kw)

    def weights(n, k):
        return (
            torch.randint(256, (E, n, k // 2), dtype=torch.uint8, **kw),
            torch.randint(32, 57, (E, n, k // 16), dtype=torch.uint8, **kw),
            (0.27 + 0.17 * torch.rand(E, **kw)) / k**0.5,
        )

    w1, s1, g1 = weights(2 * i, h)
    w2, s2, g2 = weights(h, i)
    return x, w1, w2, s1, s2, g1, g2, wt.softmax(1), ids.int()


def packed(w, s, name):
    if name == "native":
        return w, s, None
    tn, tk = map(int, name.split("x"))
    a, copy_w, pad_w = panel(w, tn, tk // 2)
    b, copy_s, pad_s = panel(s, tn, tk // 16)
    assert pad_w == pad_s == 0

    def convert():
        copy_w()
        copy_s()

    return a, b, convert


def palette(base, table, inputs):
    base["_launch_palette_impl"](
        *inputs[5:7],
        table,
        inputs[-1].view(-1),
        E,
        E,
        False,
        base["fx"].Stream(torch.cuda.current_stream()),
    )


def stage(base, opts, inputs, table, t, work, gate):
    x, w1, w2, s1, s2, _, _, wt, ids = inputs
    a, w, s, colors = (
        (x, w1, s1, table[:E]) if gate else (work["activated"], w2, s2, table[E:])
    )
    n = w.shape[1] // (2 if gate else 1)
    k = 2 * w.shape[2]
    out = work["activated" if gate else "parts"]
    ref = out.clone()
    assert torch.isfinite(ref).all()
    forward = {}
    keep = []
    for name in layouts(w.shape[1], k):
        weights, keys, convert = packed(w, s, name)
        if convert:
            convert()
        keep.append((weights, keys))

        def run(name=name, weights=weights, keys=keys):
            project(
                base,
                opts[name][t],
                t,
                gate,
                a,
                weights,
                keys,
                colors,
                wt.view(-1),
                ids.view(-1),
                work,
                n,
                k,
            )

        forward[name] = (capture(run),)
        assert torch.equal(out, ref), name
        out.fill_(float("nan"))
        forward[name][0].replay()
        assert torch.equal(out, ref), name

    # Each implementation gets every position twice. The same schedule,
    # worklist, activation rows and destination are reused across layouts.
    samples = measure(forward, 2 * len(forward), repeats=4 if t == 8 else 1, warm=True)
    return {"role": "gate" if gate else "down", "n": w.shape[1], "k": k, "us": samples}


def case(base, opts, h, i, t, seed):
    inputs = fixture(h, i, t, seed)
    ids = inputs[-1]
    schedule = base["select_schedule"](t, h, E, i, TOP)
    assert schedule.name == ("STRIPS" if t == 8 else "MEDIUM")
    work = workspace(base, t, h, i)
    table = ids.new_empty(2 * E, 256, 4)
    palette(base, table, inputs)
    # Save the original lesson's intermediates and reuse its worklist.
    # A shared bug in all the prepared readers must fail the check too.
    base["moe_nvfp4"](*inputs, workspace=work)
    results = []
    for gate in (True, False):
        result = stage(base, opts, inputs, table, t, work, gate)
        print(h, i, t, result["role"], show(result["us"]), flush=True)
        results.append(result)
    return {
        "h": h,
        "i": i,
        "t": t,
        "seed": seed,
        "schedule": schedule.name,
        "active": ids.unique().numel(),
        "projections": results,
    }


def manifest():
    paths = [
        MOE,
        PREPARED / "readers.py",
        PREPARED / "common.py",
        HERE / "panels.py",
        HERE / "prepare.py",
        HERE / "sweep.py",
    ]
    return {p.name: digest(p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    report = {
        "split": args.split,
        "sources": manifest(),
        "device": metadata(),
        "cases": [],
    }
    if args.resume:
        old = json.loads(args.output.read_text())
        assert {**old, "cases": []} == report
        report = old
    with tempfile.TemporaryDirectory() as tmp:
        base, opts = build(Path(tmp))
        for h, i in TRAIN if args.split == "train" else TEST:
            for t in TOKENS:
                if any((c["h"], c["i"], c["t"]) == (h, i, t) for c in report["cases"]):
                    continue
                report["cases"].append(case(base, opts, h, i, t, 611))
                write(args.output, report)


if __name__ == "__main__":
    main()
