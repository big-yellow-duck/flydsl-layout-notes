"""Repeat historical decisions and cross-size choices on today's full call."""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import torch
from common import HERE, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from rank import canonical
from selection import effective, schedule
from tune import incompatible, rows, variants


def history(base, directories):
    """Follow content digests so other experiments in the directory cannot vote."""
    available = {}
    for folder in directories:
        for path in folder.glob("*.jsonl"):
            meta = next(rows(path), {})
            if "patches" in meta or "baseline" in meta and "check" in meta:
                available[digest(path)] = path
            if path.name == "rank.jsonl":
                available[digest(path)] = path
    seen = set()
    path = base
    while path not in seen:
        seen.add(path)
        yield path
        row = next(rows(path))
        if "baseline" not in row:
            return
        path = available[row["baseline"]]
    raise ValueError("Circular decision history")


def options(tables, model, m):
    yield "automatic", tables[0][1][model, m][1]
    yield "branch", tables[0][1][model, m][0]
    for name, table in tables[1:]:
        for kind, plan in zip(("branch", "auto"), table[model, m], strict=True):
            yield name + "." + kind, plan
    for j in range(14):
        for kind, plan in zip(
            ("branch", "auto"), tables[0][1][model, 1 << j], strict=True
        ):
            yield f"M{1 << j}.{kind}", plan


def prune(proposals, model, m):
    shape = SHAPES[model]
    h, i, e, top = shape
    unique = {}
    labels = defaultdict(list)
    for source, option in proposals:
        plan = canonical(option)
        reason = incompatible(shape, plan)
        if reason:
            raise ValueError((source, model, m, reason, plan))
        token = effective((m, h, e, i, top), schedule(plan, shape))
        first = unique.setdefault(token, plan)
        labels[first].append(source)
    return labels


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--history", nargs="*", type=Path, default=[])
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1 << j for j in range(14)]
    )
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--time-us", type=int, default=5900)
    args = parser.parse_args()
    paths = list(history(args.base, [args.base.parent, *args.history]))
    tables = [(p.stem, decisions(p)) for p in paths]
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "tables": {p.stem: digest(p) for p in paths},
        "selection": digest(HERE / "selection.py"),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        records = rows(args.out)
        assert next(records) == meta
        done = {(r["model"], r["m"]) for r in records}
    else:
        append(args.out, meta)
    mod = load(args.source)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            labels = prune(options(tables, model, m), model, m)
            plans = list(labels)
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(plans)
            trial = variants(mod, model, m, case, plans, args.rounds, args.time_us)
            for run in trial["runs"]:
                run["sources"] = labels[run["plan"]]
            append(args.out, trial)
            del case


if __name__ == "__main__":
    main()
