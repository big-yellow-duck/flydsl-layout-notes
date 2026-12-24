"""Fresh full-layer graphs. Each policy must use the same bytes at both T."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from panels import HERE, TEST, TOKENS, TOP, TRAIN, E, build
from policy import calibrate, choose, fit
from prepare import project, workspace
from sweep import (
    capture,
    digest,
    fixture,
    manifest,
    measure,
    metadata,
    packed,
    palette,
    show,
    write,
)


def case(base, opts, h, i, t, choices):
    data = fixture(h, i, t, 1672)
    x, w1, w2, s1, s2, _, _, wt, ids = data
    original = ids.clone()
    changed = ids.roll(1, 1)
    changed[:, 0] = -1
    changed[:, 1] = E
    changed[:, 2] = changed[:, 3]
    changed[:, 4] = (changed[:, 4] + 17) % E
    refs = [base["moe_nvfp4"](*data[:-1], r) for r in (original, changed)]
    schedule = base["select_schedule"](t, h, E, i, TOP)
    work = workspace(base, t, h, i)
    out = torch.empty_like(x)
    table = ids.new_empty(2 * E, 256, 4)
    graphs = {}
    costs = {}
    singles = {}
    storage = {}
    aliases = {}

    def check(graph):
        for routes, ref in zip((changed, original), refs[::-1], strict=True):
            ids.copy_(routes)
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(ref, out), (
                h,
                i,
                t,
                name,
                (ref - out).abs().max().item(),
            )

    for name, layout in choices.items():
        if layout in aliases:
            # Do not time identical binaries again under a different name.
            continue
        aliases[layout] = name
        gate, down = layout
        for j, (weights, keys) in enumerate(((w1, s1), (w2, s2))):
            if (j, layout[j]) not in storage:
                storage[j, layout[j]] = packed(weights, keys, layout[j])
        gw, gs, pg = storage[0, gate]
        dw, ds, pd = storage[1, down]

        def prep(pg=pg, pd=pd):
            if pg:
                pg()
            if pd:
                pd()
            palette(base, table, data)

        def forward(gate=gate, down=down, gw=gw, gs=gs, dw=dw, ds=ds):
            stream = base["fx"].Stream(torch.cuda.current_stream())
            r = ids.view(-1)
            if t != 8:
                base["_schedule"](r, work, t * TOP, E, schedule, stream)
            project(
                base,
                opts[gate][t],
                t,
                True,
                x,
                gw,
                gs,
                table[:E],
                wt.view(-1),
                r,
                work,
                i,
                h,
            )
            project(
                base,
                opts[down][t],
                t,
                False,
                work["activated"],
                dw,
                ds,
                table[E:],
                wt.view(-1),
                r,
                work,
                h,
                i,
            )
            if t == 8:
                base["_launch_direct_reduce_impl"](
                    work["parts"], r, out, t, h, E, TOP, stream
                )
            else:
                base["_launch_moe_nvfp4"](
                    work["parts"], r, out, work["total"], t, h, E, TOP, stream
                )

        def single(prep=prep, forward=forward):
            prep()
            forward()

        costs[name] = (capture(prep),)
        graphs[name] = (capture(forward),)
        check(graphs[name][0])
        singles[name] = (capture(single),)
        table.zero_()
        check(singles[name][0])
    stock = capture(lambda: base["moe_nvfp4"](*data, out=out, workspace=work))
    check(stock)
    graphs["11"] = singles["11"] = (stock,)
    rounds = 2 * len(graphs) * ((10 + len(graphs) - 1) // len(graphs))
    steady = measure(graphs, rounds, repeats=4 if t == 8 else 1, warm=True)
    build_times = measure(costs, 6, warm=True)
    inclusive = measure(singles, 2 * len(graphs), warm=True)
    print(h, i, t, choices, show(steady), flush=True)
    return {
        "h": h,
        "i": i,
        "t": t,
        "seed": 1672,
        "choices": choices,
        "reuse": {k: aliases[v] for k, v in choices.items()},
        "steady": steady,
        "single": inclusive,
        "setup": build_times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sweeps = [args.output.parent / f"{split}.json" for split in ("train", "test")]
    train, test = [json.loads(p.read_text())["cases"] for p in sweeps]
    rules = fit(train)
    tuned = calibrate(train + test)
    paths = [Path(__file__), HERE / "policy.py"]
    report = {
        "sources": {**manifest(), **{p.name: digest(p) for p in paths}},
        "device": metadata(),
        "sweeps": {p.name: digest(p) for p in sweeps},
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        base, opts = build(Path(tmp))
        for h, i in TEST + TRAIN:
            for t in TOKENS:
                report["cases"].append(
                    case(base, opts, h, i, t, choose(h, i, rules, tuned))
                )
                write(args.output, report)


if __name__ == "__main__":
    main()
