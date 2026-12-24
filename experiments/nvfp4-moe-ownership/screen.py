"""Isolate both integrated projections, with identical input and output buffers."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from kernels import HERE, Readers
from options import modes, panels
from panels import TEST, TOKENS, TOP, TRAIN, E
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


def sources(*extra):
    files = ["options.py", "kernels.py", "screen.py", *extra]
    return {**manifest(), **{p: digest(HERE / p) for p in files}}


def screen(readers, h, i, t):
    base = readers.base
    data = fixture(h, i, t, 611)
    x, w1, w2, s1, s2, _, _, wt, ids = data
    schedule = base["select_schedule"](t, h, E, i, TOP)
    assert schedule.name == ("STRIPS" if t == 8 else "MEDIUM")
    work = workspace(base, t, h, i)
    table = ids.new_empty(2 * E, 256, 4)
    palette(base, table, data)
    base["moe_nvfp4"](*data, workspace=work)
    rows = {}
    if t == 632:
        desc = work["tiles"][: int(work["total"][0]), 2]
        rows = {"tiles": desc.numel(), "split_tiles": int((desc > 16).sum())}
    for role, n, k, w, s in [("gate", i, h, w1, s1), ("down", h, i, w2, s2)]:
        gate = role == "gate"
        out = work["activated" if gate else "parts"]
        ref = out.clone()
        assert torch.isfinite(ref).all()
        graphs = {}
        keep = []
        for panel in panels(k):
            weights, scales, convert = packed(w, s, panel)
            if convert:
                convert()
            keep.append((weights, scales))
            for mode in modes(k, t):
                label = panel + "/" + mode
                reader = readers[panel, mode]

                def run(
                    reader=reader, weights=weights, scales=scales, gate=gate, n=n, k=k
                ):
                    project(
                        base,
                        reader,
                        t,
                        gate,
                        x if gate else work["activated"],
                        weights,
                        scales,
                        table[:E] if gate else table[E:],
                        wt.view(-1),
                        ids.view(-1),
                        work,
                        n,
                        k,
                    )

                out.fill_(float("nan"))
                graphs[label] = (capture(run),)
                assert torch.equal(out, ref), (h, i, t, role, label, "eager")
                out.fill_(float("nan"))
                graphs[label][0].replay()
                assert torch.equal(out, ref), (h, i, t, role, label, "graph")
        count = len(graphs)
        rounds = count * ((18 + count - 1) // count)
        samples = measure(graphs, rounds, repeats=4 if t == 8 else 1, warm=True)
        rows[role] = samples
        print(h, i, t, role, show(samples), flush=True)
    return dict(h=h, i=i, t=t, **rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    doc = {"device": metadata(), "sources": sources(), "seed": 611, "cases": []}
    if args.resume:
        original = json.loads(args.output.read_text())
        assert {**original, "cases": []} == doc
        doc = original
    with tempfile.TemporaryDirectory() as tmp:
        readers = Readers(Path(tmp))
        for h, i in TRAIN + TEST:
            for t in TOKENS:
                if any((r["h"], r["i"], r["t"]) == (h, i, t) for r in doc["cases"]):
                    continue
                doc["cases"].append(screen(readers, h, i, t))
                write(args.output, doc)


if __name__ == "__main__":
    main()
