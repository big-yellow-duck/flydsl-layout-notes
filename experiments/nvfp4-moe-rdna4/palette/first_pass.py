"""Paired full-layer comparison of prebuilt tables and native FP8 decoding."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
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
from common import MOE, SHAPES, append, device, digest, lesson, load, measure, paired
from palettes import MODES, Palette


def screen(label, args, source, oracle):
    model, case, trace = problem(label, args.mib)
    x, banks, _, _, _, counts, seed = case
    native, selected, tuned = layouts(model, len(x))
    targets = routes(case, oracle)
    keep = {}
    checks = {}

    def register(name, record, ref=None):
        keep[name] = record
        checks[name], outputs = verify(record, case, targets, against=ref)
        return outputs

    base = register(
        "original", whole(model, case, source.Plan(*selected), source=source)
    )
    ref = register("native", whole(model, case, native), base)
    if tuple(native) == selected:
        assert all(torch.equal(ref[k], base[k]) for k in ref)

    store = {}
    for mode in args.modes:
        if mode == "folded" and "split" in store:
            tables = [Palette(mode, p.entries) for p in store["split"]]
        else:
            tables = build(case, mode)
        store[mode] = tables
        for buffer in (False, True):
            name = mode + ("-buffer" if buffer else "")
            register(name, whole(model, case, native, tables, buffer=buffer), ref)
            if mode in ("expert", "split", "shared"):
                assert not any(v["different"] for v in checks[name].values())
    graphs = {k: v[0] for k, v in keep.items()}
    times = measure(
        graphs, args.rounds, target_us=args.batch, copies=len(banks), warmup_us=12000
    )
    pairs = {
        k: {b: paired(times[b], v) for b in ("original", "native")}
        for k, v in times.items()
        if k not in ("original", "native")
    }
    best = min(pairs, key=lambda k: median(times[k]))
    print(
        label,
        len(x),
        len(banks),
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
        "storage": {k: v[0].entries.nbytes for k, v in store.items()},
        "checks": checks,
        "us": times,
        "pairs": pairs,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Frozen search source from the archive")
    p.add_argument("out", type=Path)
    p.add_argument("--suite", choices=("traces", "grid"), default="traces")
    p.add_argument("--models", nargs="+", choices=list(SHAPES), default=list(SHAPES))
    p.add_argument("--ms", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--modes", nargs="+", choices=MODES[1:], default=MODES[1:])
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--batch", type=int, default=4800)
    p.add_argument("--mib", type=int, default=256)
    args = p.parse_args()
    assert digest(args.source) == PLANS["source"]
    source = load(args.source)
    oracle = lesson(MOE, 4)
    meta = {
        "device": device(),
        "source": digest(args.source),
        "oracle": digest(oracle.__file__),
        "scripts": {
            t.name: digest(t)
            for t in (
                Path(__file__),
                LAYOUTS,
                SOURCE,
                ROOT / "direct.py",
                ROOT / "palettes.py",
                ROOT / "cases.py",
            )
        },
        "suite": args.suite,
        "rounds": args.rounds,
        "batch": args.batch,
        "modes": list(args.modes),
        "mib": args.mib,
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
        else [f"{k}-{m}" for k in args.models for m in args.ms]
    )
    for label in selections:
        if label not in done:
            append(args.out, screen(label, args, source, oracle))


if __name__ == "__main__":
    main()
