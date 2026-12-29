"""Confirm the best projection placements over three independent graph captures."""

import json
from functools import cache
from statistics import median

import torch
from common import measure, paired
from confirm import consistent

from cases import ROOT, build, layouts, problem, routes, verify, whole
from placements import proposals, run


@cache
def read(path):
    with path.open() as f:
        header = next(map(json.loads, f))
        entries = {r["label"]: r for r in map(json.loads, f)}
        assert header["mib"] == 256
        return entries


@cache
def spilled():
    with (ROOT / "results/instructions.jsonl").open() as f:
        return [
            r
            for r in list(map(json.loads, f))[1:]
            if r["private_segment_fixed_size"]
            or r["vgpr_spill_count"]
            or r["sgpr_spill_count"]
        ]


def options(entry):
    bad = {
        (r["mode"], r["buffer"], r["stage"])
        for r in spilled()
        if r["model"] == entry["model"] and entry["bucket"] in r["sizes"]
    }
    eligible = []
    for name, mode, buf, stage in proposals():
        sides = ("gate", "down") if stage == "both" else (stage,)
        if not any((mode, buf, k) in bad for k in sides):
            eligible.append(name)
    ranked = sorted(eligible, key=lambda k: median(entry["us"][k]))
    # Keep the full lookup on both projections as a fixed point of reference.
    chosen = ["split-buffer-both", "scale-gate"]
    for category in ("split", "expert", "scale", "folded", "shared"):
        chosen.append(next(k for k in ranked if k.startswith(category + "-")))
    return tuple(dict.fromkeys(chosen + ranked[:2]))


def judge(before, after):
    left = [x for sample in zip(*before, strict=True) for x in sample]
    right = [x for sample in zip(*after, strict=True) for x in sample]
    summary = paired(left, right)
    summary["captures"] = [paired(a, b) for a, b in zip(before, after, strict=True)]
    summary["confirmed"] = consistent(left, right) and all(
        t["pass"] for t in summary["captures"]
    )
    return summary


def repeat(label, args, source, oracle):
    (path,) = args.screens
    record = read(path)[label]
    selected = options(record)
    lookup = {name: (kind, buf, side) for name, kind, buf, side in proposals()}
    model, case, trace = problem(label, args.mib)
    x, banks, _, _, _, counts, seed = case
    native, control, tuned = layouts(model, len(x))
    assert (
        counts == record["counts"]
        and trace == record["trace"]
        and seed == record["seed"]
    )
    targets = routes(case, oracle)
    tables = {
        kind: build(case, kind)
        for kind in sorted({lookup[name][0] for name in selected})
    }
    series = {}
    checks = []
    # Separate captures, varying insertion order, always the same checkpoint addresses.
    for iteration in range(3):
        order = ["original", "native", *selected]
        if iteration == 1:
            order.reverse()
        if iteration == 2:
            order = order[2:] + order[:2]
        keep = {}
        for key in order:
            if key == "original":
                keep[key] = whole(model, case, source.Plan(*control), source=source)
            elif key == "native":
                keep[key] = whole(model, case, native)
            else:
                kind, buf, side = lookup[key]
                keep[key] = whole(
                    model, case, native, tables[kind], projection=side, buffer=buf
                )
        stats = {}
        stats["native"], ref = verify(keep["native"], case, targets)
        for k in ("original", *selected):
            stats[k], result = verify(keep[k], case, targets, against=ref)
            if k != "original" and lookup[k][0] in ("expert", "split", "shared"):
                assert all(torch.equal(ref[r], result[r]) for r in targets)
        checks.append(stats)
        samples = measure(
            {k: v[0] for k, v in keep.items()},
            args.rounds,
            target_us=args.batch,
            copies=len(banks),
            warmup_us=15000,
        )
        for k, t in samples.items():
            series.setdefault(k, []).append(t)
    tests = {
        k: {c: judge(series[c], series[k]) for c in ("native", "original")}
        for k in selected
    }
    passed = [k for k, p in tests.items() if all(v["confirmed"] for v in p.values())]
    print(
        label,
        "passed",
        [(k, round(tests[k]["original"]["saved_pct"], 3)) for k in passed],
        flush=True,
    )
    return {
        "label": label,
        "model": model,
        "m": len(x),
        "seed": seed,
        "trace": trace,
        "counts": counts,
        "copies": len(banks),
        "native": native,
        "bucket": tuned,
        "original": control,
        "checks": checks,
        "us": series,
        "pairs": tests,
        "passed": passed,
    }


if __name__ == "__main__":
    run(__doc__, __file__, repeat, (ROOT / "results/instructions.jsonl",))
