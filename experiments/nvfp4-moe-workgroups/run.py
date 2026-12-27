"""Run and verify full checkpoint-to-output MoE graphs on identical inputs."""

import argparse
import difflib
import gzip
import json
import tempfile
from functools import partial
from pathlib import Path
from statistics import median

import torch
from bench import ACT, SHAPES, capture, data_for, measure, metadata, module
from grid import resolve
from variants import BASE, sha, source


def workspace(m, shape, pool=None):
    # Sharing allocations controls the placement of large temporary tensors.
    # A different descriptor capacity always receives separate storage.
    pool = {} if pool is None else pool
    result = {}
    for key, size, dtype in m["_workspace_spec"](shape):
        signature = key, tuple(size), dtype
        if signature not in pool:
            pool[signature] = torch.empty(size, dtype=dtype, device="cuda")
        result[key] = pool[signature]
    return result


def isolate(m, call, work, x, out, stage):
    """Record ordinary launch arguments and replay just the requested stage."""
    space = m["moe_nvfp4"].__globals__
    bridges = {k: v for k, v in space.items() if k.startswith("_launch_")}
    calls = []

    def record(key, *args):
        dst = {"gate": x, "down": work["activated"], "reduce": work["parts"]}[stage]
        if args[0] is dst:
            calls.append((bridges[key], args[:-1]))
        return bridges[key](*args)

    try:
        for k in bridges:
            space[k] = partial(record, k)
        call()
    finally:
        space.update(bridges)
    assert calls
    output = {"gate": work["activated"], "down": work["parts"], "reduce": out}[stage]
    want = output.clone()

    def replay():
        stream = m["fx"].Stream(torch.cuda.current_stream())
        for fn, params in calls:
            fn(*params, stream)

    graph = capture(replay)
    output.fill_(float("nan"))
    graph.replay()
    assert torch.equal(output, want), stage
    return graph


def run(mods, label, model, t, args):
    tensors, seed, trace = data_for(label, model, t)
    x, *_, ids = tensors
    h, i, e, s = SHAPES[model]
    shape = t, h, e, i, s
    base = mods[args.base]
    activation = ACT.get(model, "silu")
    schedule = base["select_schedule"](*shape).name
    baseline = ids.clone()
    altered = ids.roll(1, 1)
    altered[:, 0] = -1
    altered[:, 1] = e
    altered[:, 2] = altered[:, 3]
    altered[:, 4] = (altered[:, 4] + 17) % e
    routes = [baseline] if args.quick else [altered, baseline]
    refs = [base["moe_nvfp4"](*tensors[:-1], r, activation=activation) for r in routes]
    assert all(torch.isfinite(r).all() for r in refs)
    out = torch.empty_like(x)
    graphs = {}
    storage = {}
    totals = {}
    errors = {}
    pool = {} if args.share_work else None
    for name, m in mods.items():
        assert m["select_schedule"](*shape).name == schedule
        work = storage[name] = workspace(m, shape, pool)

        def call(m=m, work=work):
            m["moe_nvfp4"](*tensors, out=out, workspace=work, activation=activation)

        out.fill_(float("nan"))
        graph = capture(call)

        def check(ref, phase, name=name):
            diff = float((out.float() - ref.float()).abs().max())
            errors.setdefault(name, []).append(diff)
            if "dots" in name:
                torch.testing.assert_close(out, ref, rtol=0.018, atol=0.008)
            else:
                assert torch.equal(out, ref), (name, phase, label, diff)

        check(refs[-1], "eager")
        graphs[name] = (graph,)
        for r, ref in zip(routes, refs, strict=True):
            ids.copy_(r)
            out.fill_(float("nan"))
            work["parts"].fill_(float("nan"))
            work["activated"].fill_(float("nan"))
            graph.replay()
            check(ref, "replay")
        totals[name] = work["total"].tolist()
        if args.stage:
            graphs[name] = (isolate(m, call, work, x, out, args.stage),)
    samples = measure(graphs, args.rounds)
    base_times = samples[args.base]
    med = median(base_times)
    print(
        label,
        t,
        schedule,
        round(med, 2),
        *(
            f"{name} {100 * (1 - median(v) / med):+.2f}% {sum(a < b for a, b in zip(v, base_times, strict=True))}/{len(v)}"
            for name, v in samples.items()
            if name != args.base
        ),
        flush=True,
    )
    return {
        "case": label,
        "shape": shape,
        "model": model,
        "seed": seed,
        "trace": trace,
        "schedule": schedule,
        "counts": torch.bincount(baseline.flatten().long(), minlength=e).tolist(),
        "totals": totals,
        "errors": errors,
        "us": samples,
    }


def archive(folder, code):
    folder.mkdir(exist_ok=True, parents=True)
    original = BASE.read_text()
    key = sha(code.encode())
    path = folder / (key + ".diff.gz")
    if code != original and not path.exists():
        delta = "".join(
            difflib.unified_diff(
                original.splitlines(True),
                code.splitlines(True),
                "lesson11.py",
                "trial.py",
            )
        )
        path.write_bytes(gzip.compress(delta.encode(), mtime=0))
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", default="11")
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--stage", choices=("gate", "down", "reduce"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--share-work",
        action="store_true",
        help="Reuse equal allocations in full graphs.",
    )
    args = parser.parse_args()
    if args.stage and args.share_work:
        parser.error("Stage graphs require independent workspace snapshots")
    todo = resolve(args.cases)
    names = [args.base, *args.variants]
    assert len(names) == len(set(names))
    sources = {name: source(name) for name in names}
    keys = {
        name: archive(args.output.parent / "sources", code)
        for name, code in sources.items()
    }
    assert len(set(keys.values())) == len(keys)
    doc = {
        "environment": metadata(),
        "lesson": sha(BASE.read_bytes()),
        "sources": keys,
        "base": args.base,
        "quick": args.quick,
        "share_work": args.share_work,
        "stage": args.stage,
        "rounds": args.rounds,
        "cases": [],
    }
    if args.resume:
        old = json.loads(args.output.read_text())
        assert {**old, "cases": []} == doc
        doc = old
    with tempfile.TemporaryDirectory() as tmp:
        mods = {
            name: module(Path(tmp) / ("trial_" + keys[name][:16] + ".py"), code)
            for name, code in sources.items()
        }
        for label, (model, t) in todo.items():
            if any(r["case"] == label for r in doc["cases"]):
                continue
            doc["cases"].append(run(mods, label, model, t, args))
            args.output.write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
