"""Test table placement, weighting and load policy inside both projections."""

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import median

import torch
from common import MOE, SHAPES, append, device, digest, lesson, load, measure, paired

from cases import (
    LAYOUTS,
    PLANS,
    ROOT,
    SOURCE,
    TRACES,
    build,
    layouts,
    problem,
    routes,
    verify,
    whole,
)
from palettes import MODES, Palette


def proposals():
    for mode, buffer, projection in product(
        MODES[1:], (False, True), ("both", "gate", "down")
    ):
        yield (
            mode + ("-buffer" if buffer else "") + "-" + projection,
            mode,
            buffer,
            projection,
        )


def benchmark(label, args, source, oracle):
    model, case, trace = problem(label, args.mib)
    x, banks, _, _, _, counts, seed = case
    native, selected, tuned = layouts(model, len(x))
    targets = routes(case, oracle)
    keep = {}
    store = {}
    for mode in MODES[1:]:
        if mode == "folded":
            store[mode] = [Palette(mode, p.entries) for p in store["split"]]
        else:
            store[mode] = build(case, mode)
    checks = {}

    def add(name, record, ref=None):
        keep[name] = record
        checks[name], outputs = verify(record, case, targets, against=ref)
        return outputs

    base = add("original", whole(model, case, source.Plan(*selected), source=source))
    ref = add("native", whole(model, case, native), base)
    for name, mode, buffer, projection in proposals():
        record = whole(
            model, case, native, store[mode], buffer=buffer, projection=projection
        )
        add(name, record, ref)
        if mode in ("expert", "split", "shared"):
            assert not any(c["different"] for c in checks[name].values())
    graphs = {k: v[0] for k, v in keep.items()}
    times = measure(
        graphs, args.rounds, target_us=args.batch, copies=len(banks), warmup_us=15000
    )
    pairs = {
        k: {b: paired(times[b], v) for b in ("original", "native")}
        for k, v in times.items()
        if k not in ("original", "native")
    }
    best = min(pairs, key=lambda k: median(times[k]))
    print(
        label,
        *[f"{k} {median(times[k]):.3f}" for k in ("original", "native", best)],
        flush=True,
    )
    return {
        "label": label,
        "model": model,
        "m": len(x),
        "seed": seed,
        "trace": trace,
        "counts": counts,
        "native": native,
        "bucket": tuned,
        "original": selected,
        "copies": len(banks),
        "checks": checks,
        "us": times,
        "pairs": pairs,
    }


def run(stage, driver, function, extras=()):
    p = argparse.ArgumentParser(description=stage)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--suite", choices=("traces", "grid"), default="traces")
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--batch", type=int, default=5400)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--screens", nargs="+", type=Path)
    args = p.parse_args()
    assert digest(args.source) == PLANS["source"]
    source = load(args.source)
    oracle = lesson(MOE, 4)
    scripts = (
        Path(driver),
        Path(__file__),
        LAYOUTS,
        SOURCE,
        ROOT / "direct.py",
        ROOT / "palettes.py",
        ROOT / "cases.py",
        *extras,
    )
    meta = {
        "device": device(),
        "source": digest(args.source),
        "oracle": digest(oracle.__file__),
        "scripts": {t.name: digest(t) for t in scripts},
        "suite": args.suite,
        "rounds": args.rounds,
        "batch": args.batch,
        "mib": args.mib,
        "screens": {path.name: digest(path) for path in args.screens or []},
    }
    done = set()
    if args.out.is_file():
        with args.out.open() as f:
            assert next(map(json.loads, f)) == meta
            done = {r["label"] for r in map(json.loads, f)}
    else:
        append(args.out, meta)
    selections = (
        TRACES
        if args.suite == "traces"
        else [f"{k}-{m}" for k in SHAPES for m in (1, 2, 4, 8, 16)]
    )
    with torch.inference_mode():
        for label in selections:
            if (args.cases is None or label in args.cases) and label not in done:
                append(args.out, function(label, args, source, oracle))


if __name__ == "__main__":
    run(__doc__, __file__, benchmark)
