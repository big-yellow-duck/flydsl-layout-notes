"""Retest the gate-only table on new Qwen4 draws and separate route traces."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from common import (
    MOE,
    append,
    device,
    digest,
    inputs,
    lesson,
    load,
    matched_inputs,
    measure,
)
from holdouts import ROOT as REPLAYS

from cases import LAYOUTS, PLANS, ROOT, layouts, routes, verify, whole
from palettes import prepare_gate_palette
from recheck_tables import judge


def cases():
    # Include the entire M=8 bucket. The neighboring bucket is a control.
    for m in (4, 5, 6, 7, 8, 9, 10, 11):
        for off in (3079, 4681, 6203):
            yield f"M{m}-{off}", m, off, None
    for suite in ("int4", "small", "queue1"):
        path = REPLAYS / suite
        with (path / "manifest.csv").open() as f:
            for row in csv.DictReader(f):
                m = int(row["m"])
                if 5 <= m <= 11 and not (suite == "queue1" and m in (6, 8)):
                    label = row["case"]
                    yield f"{suite}/{label}", m, 100000, path / (label + ".npz")


def evaluate(job, args, source, oracle):
    label, m, offset, path = job
    if path:
        with np.load(path, allow_pickle=False) as data:
            wt = torch.from_numpy(data["topk_weights"]).cuda().contiguous()
            ids = torch.from_numpy(data["topk_ids"]).cuda().contiguous()
        case = inputs("Qwen4", m, mib=256, offset=offset, routing=(wt, ids))
    else:
        case = matched_inputs("Qwen4", m, mib=256, offset=offset)
    x, banks, _, _, _, counts, seed = case
    assert len(x) == m
    targets = routes(case, oracle)
    tables = [prepare_gate_palette(b[-2]) for b in banks]
    native, control, bucket = layouts("Qwen4", m)
    assert tuple(native) == control
    results = []
    before = []
    after = []
    for j in range(3):
        pair = {}
        for k in (1, 0) if j == 1 else (0, 1):
            if k == 1:
                pair[k] = whole("Qwen4", case, native, tables)
            else:
                pair[k] = whole("Qwen4", case, source.Plan(*control), source=source)
        base, ref = verify(pair[0], case, targets)
        table, _ = verify(pair[1], case, targets, against=ref)
        results.append({"base": base, "table": table})
        timing = measure(
            {k: v[0] for k, v in pair.items()},
            args.rounds,
            target_us=args.batch,
            copies=len(banks),
            warmup_us=20000,
        )
        before.append(timing[0])
        after.append(timing[1])
    diff = judge(before, after)
    print(
        label,
        bucket,
        "keep" if diff["confirmed"] else "miss",
        f"{diff['saved_pct']:.3f}",
        diff["wins"],
        flush=True,
    )
    return {
        "label": label,
        "m": m,
        "seed": seed,
        "trace": digest(path) if path else None,
        "copies": len(banks),
        "bucket": bucket,
        "counts": counts,
        "checks": results,
        "original": before,
        "cached": after,
        "paired": diff,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--batch", type=int, default=7600)
    args = p.parse_args()
    assert digest(args.source) == PLANS["source"]
    source = load(args.source)
    oracle = lesson(MOE, 4)
    meta = {
        "device": device(),
        "source": digest(args.source),
        "oracle": digest(oracle.__file__),
        "driver": digest(__file__),
        "scripts": {
            s.name: digest(s)
            for s in (
                LAYOUTS,
                ROOT / "palettes.py",
                ROOT / "direct.py",
                ROOT / "cases.py",
                ROOT / "recheck_tables.py",
            )
        },
        "mib": 256,
        "rounds": args.rounds,
        "batch": args.batch,
    }
    done = set()
    if args.out.is_file():
        with args.out.open() as f:
            assert next(map(json.loads, f)) == meta
            done = {r["label"] for r in map(json.loads, f)}
    else:
        append(args.out, meta)
    for job in cases():
        if job[0] not in done:
            append(args.out, evaluate(job, args, source, oracle))


if __name__ == "__main__":
    main()
