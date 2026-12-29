"""Check the table on routed WMMA tiles, including both short and long batches."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from common import (
    MOE,
    SHAPES,
    append,
    capture,
    device,
    digest,
    lesson,
    load,
    matched_inputs,
    measure,
    paired,
)
from tune import restore

from cases import PLANS, ROOT, routes, verify, whole
from palettes import prepare_gate_palette
from wmma_isa import LAYOUTS, blocked
from wmma_table import mark


def legal(path):
    with path.open() as f:
        info = next(map(json.loads, f))
        records = list(map(json.loads, f))
    assert len(records) == info["jobs"]
    return info, {
        (r["model"], size, r["stage"], r["mode"])
        for r in records
        for size in r["sizes"]
        if not blocked(r)
    }


def options(model, m, allowed):
    for tag in (1, 2, 3):
        g = (model, m, "gate", tag) in allowed
        d = (model, m, "down", tag) in allowed
        if g:
            yield f"gate-{tag}", tag, 0
        if d:
            yield f"down-{tag}", 0, tag
        if g and d:
            yield f"both-{tag}", tag, tag


def candidate(source, case, model, plan, tables, gate, down):
    x, banks, wt, ids, act, *_ = case
    h, i, e, k = SHAPES[model]
    shape = len(x), h, e, i, k
    p = source.Plan(mark(plan[0], gate), mark(plan[1], down), *plan[2:])
    ws = {
        key: torch.empty(dims, device=x.device, dtype=dtype)
        for key, dims, dtype in source._workspace_spec(shape, p)
    }
    outputs = x.new_empty((len(banks), *x.shape))

    def call():
        for j, b in enumerate(banks):
            source.moe_nvfp4(
                x,
                *b,
                wt,
                ids,
                activation=act,
                out=outputs[j],
                workspace=ws,
                config=p,
                tables=tables[j],
            )

    return capture(call), outputs, ws


def run(label, plan, args, oracle, base, test, allowed):
    model, number = label.split("-")
    m = int(number)
    case = matched_inputs(model, m, mib=args.mib)
    _, banks, wt, ids, _, counts, seed = case
    targets = routes(case, oracle)
    keep = {"original": whole(model, case, base.Plan(*plan), source=base)}
    checks = {}
    checks["original"], ref = verify(keep["original"], case, targets)
    tables = [
        tuple(prepare_gate_palette(g).entries for g in bank[-2:]) for bank in banks
    ]
    for name, g, d in options(model, m, allowed):
        trial = candidate(test, case, model, plan, tables, g, d)
        try:
            checks[name], _ = verify(trial, case, targets, against=ref)
        except AssertionError as error:
            checks[name] = {"failure": str(error)[:340]}
            print("reject", label, name, str(error)[:140], flush=True)
        else:
            keep[name] = trial
        finally:
            wt.copy_(targets["original"][0])
            ids.copy_(targets["original"][1])
    times = measure(
        {k: v[0] for k, v in keep.items()},
        args.rounds,
        target_us=args.batch,
        copies=len(banks),
        warmup_us=18000,
    )
    pairs = {
        k: paired(times["original"], v) for k, v in times.items() if k != "original"
    }
    best = min(times, key=lambda k: median(times[k]))
    print(
        label,
        len(times),
        *[f"{k} {median(times[k]):.3f}" for k in ("original", best)],
        flush=True,
    )
    return {
        "label": label,
        "model": model,
        "m": m,
        "counts": counts,
        "seed": seed,
        "copies": len(banks),
        "checks": checks,
        "us": times,
        "pairs": pairs,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("isa", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", nargs="+", choices=list(SHAPES), default=list(SHAPES))
    p.add_argument(
        "--ms",
        nargs="+",
        type=int,
        default=[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
    )
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--batch", type=int, default=7900)
    p.add_argument("--layouts", type=Path, default=LAYOUTS)
    args = p.parse_args()
    info, allowed = legal(args.isa)
    assert PLANS["source"] == digest(args.original)
    assert info["source"] == digest(args.candidate) and info["layouts"] == digest(
        args.layouts
    )
    test = load(args.candidate)
    base = load(args.original)
    oracle = lesson(MOE, 4)
    meta = {
        "device": device(),
        "original": PLANS["source"],
        "candidate": info["source"],
        "isa": digest(args.isa),
        "oracle": digest(oracle.__file__),
        "driver": digest(__file__),
        "mib": args.mib,
        "rounds": args.rounds,
        "batch": args.batch,
        "scripts": {
            f: digest(ROOT / f)
            for f in ("cases.py", "palettes.py", "wmma_isa.py", "wmma_table.py")
        },
    }
    layouts = json.loads(args.layouts.read_text())
    done = set()
    if args.out.is_file():
        with args.out.open() as f:
            assert next(map(json.loads, f)) == meta
            done = {v["label"] for v in map(json.loads, f)}
    else:
        append(args.out, meta)
    for model in args.models:
        for m in args.ms:
            key = f"{model}-{m}"
            if key not in done:
                append(
                    args.out,
                    run(key, restore(layouts[key]), args, oracle, base, test, allowed),
                )


if __name__ == "__main__":
    main()
