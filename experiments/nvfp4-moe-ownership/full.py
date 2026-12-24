"""Fresh full-layer graphs. Each policy must use the same bytes at both T."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from kernels import Readers
from panels import TEST, TOKENS, TOP, TRAIN, E
from prepare import project, workspace
from screen import sources
from selection import choices, fit
from sweep import (
    capture,
    digest,
    fixture,
    measure,
    metadata,
    packed,
    palette,
    show,
    write,
)


def case(readers, h, i, t, policies):
    base = readers.base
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

    for name, layout in policies.items():
        if layout in aliases:
            # Do not time identical binaries again under a different name.
            continue
        aliases[layout] = name
        gate, down = [readers[tuple(key.split("/"))] for key in layout]
        panels = [key.split("/")[0] for key in layout]
        for j, (weights, keys) in enumerate(((w1, s1), (w2, s2))):
            if (j, panels[j]) not in storage:
                storage[j, panels[j]] = packed(weights, keys, panels[j])
        gw, gs, pg = storage[0, panels[0]]
        dw, ds, pd = storage[1, panels[1]]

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
                gate,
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
                down,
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

        prep()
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
    inclusive = measure(singles, 2 * len(graphs), warm=True)
    print(h, i, t, show(steady), flush=True)
    return {
        "h": h,
        "i": i,
        "t": t,
        "seed": 1672,
        "choices": policies,
        "reuse": {k: aliases[v] for k, v in policies.items()},
        "steady": steady,
        "single": inclusive,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    screen = args.output.parent / "screen.json"
    data = json.loads(screen.read_text())
    assert data["sources"] == sources() and data["device"] == metadata()
    assert len(data["cases"]) == 2 * len(TRAIN + TEST)
    fitted = fit(data["cases"], TRAIN)
    report = {
        "sources": sources("selection.py", "full.py"),
        "device": metadata(),
        "screen_sha256": digest(screen),
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        readers = Readers(Path(tmp))
        for h, i in TEST + TRAIN:
            for t in TOKENS:
                report["cases"].append(case(readers, h, i, t, choices(fitted, h, i, t)))
                write(args.output, report)


if __name__ == "__main__":
    main()
