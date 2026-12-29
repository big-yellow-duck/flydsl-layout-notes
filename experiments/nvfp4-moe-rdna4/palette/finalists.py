"""Compare retuned gate schedules against the best inline arm and the frozen selector."""

import json
from functools import cache
from statistics import median

from common import measure

from cases import ROOT, layouts, problem, routes, verify, whole
from gate_sweep import captured, make_store
from placements import run
from recheck_tables import judge


@cache
def pools(paths):
    # The matched K32 retest supersedes the first K32 candidate check, which
    # compared different orders of summation against a K16 schedule.
    by_device = {}
    for path in paths:
        with path.open() as f:
            header = next(map(json.loads, f))
            gpu = header["device"]["rocr"]
            device = by_device.setdefault(gpu, {})
            for sample in map(json.loads, f):
                group = device.setdefault((sample["model"], sample["m"]), {})
                for record in sample["groups"]:
                    for trial in record["runs"]:
                        key = trial["kind"], trial["index"], tuple(trial["tile"])
                        if "failure" in trial:
                            group.pop(key, None)
                        else:
                            group[key] = trial["paired"]["saved_pct"]
    return by_device


def nominees(screens, native, size, model="Qwen4"):
    data = pools(tuple(screens))
    samples = [value[model, size] for value in data.values()]
    keys = set.intersection(*(set(d) for d in samples))
    candidates = {
        "original": ("inline", tuple(native.gate)),
        "scale-initial": ("scale", tuple(native.gate)),
    }
    for kind, count in (
        ("inline", 4),
        ("scale", 4),
        ("scale-buffer", 2),
        ("expert", 1),
        ("expert-buffer", 1),
    ):
        ranked = sorted(
            (key for key in keys if key[0] == kind),
            key=lambda key: (
                -min(side[key] for side in samples),
                -median(side[key] for side in samples),
                key,
            ),
        )
        for _, index, tile in ranked[:count]:
            if (kind, tile) not in candidates.values():
                candidates[f"{kind}/{index}"] = kind, tile
    for name, (kind, tile) in tuple(candidates.items()):
        if ("inline", tile) not in candidates.values():
            candidates["matched/" + name.split("/")[-1]] = "inline", tile
    return candidates


def med(vectors):
    return median([v for a in vectors for v in a])


def compare(policies, series):
    controls = [n for n, (kind, _) in policies.items() if kind == "inline"]
    fastest = min(controls, key=lambda n: med(series[n]))
    comparisons = {}
    passed = []
    for name, (kind, tile) in policies.items():
        if kind == "inline":
            continue
        matched = next(
            k for k, (m, t) in policies.items() if m == "inline" and t == tile
        )
        tests = {
            k: judge(series[k], series[name])
            for k in dict.fromkeys(("original", fastest, matched))
        }
        if all(s["confirmed"] for s in tests.values()):
            passed.append(name)
        comparisons[name] = tests
    return fastest, comparisons, sorted(passed, key=lambda n: med(series[n]))


def evaluate(label, args, source, oracle):
    model, case, trace = problem(label, args.mib)
    x, banks, _, _, _, counts, seed = case
    native, control, tuned = layouts(model, len(x))
    assert model in ("Qwen4", "Qwen3.8") and tuple(native) == control
    policies = nominees(args.screens, native, tuned, model)
    targets = routes(case, oracle)
    storage = make_store(banks, case)
    stats = []
    series = {}
    for j in range(3):
        order = list(policies)
        if j == 1:
            order.reverse()
        if j == 2:
            order = order[len(order) // 2 :] + order[: len(order) // 2]
        graphs = {}
        for name in order:
            if name == "original":
                graphs[name] = whole(model, case, source.Plan(*control), source=source)
            else:
                kind, tile = policies[name]
                graphs[name] = captured(model, case, native, storage, kind, tile)
        checks = {}
        refs = {}
        for name, (kind, tile) in policies.items():
            if kind == "inline":
                checks[name], refs[tile] = verify(graphs[name], case, targets)
        for name, (kind, tile) in policies.items():
            if kind == "inline":
                continue
            checks[name], _ = verify(graphs[name], case, targets, against=refs[tile])
            if kind.startswith("expert"):
                assert not any(v["different"] for v in checks[name].values())
        stats.append(checks)
        times = measure(
            {k: v[0] for k, v in graphs.items()},
            args.rounds,
            target_us=args.batch,
            copies=len(banks),
            warmup_us=17500,
        )
        for key, t in times.items():
            series.setdefault(key, []).append(t)
    fastest, comparisons, passed = compare(policies, series)
    print(
        label,
        len(series),
        "fastest inline",
        fastest,
        round(med(series[fastest]), 3),
        "passed",
        [(k, round(comparisons[k][fastest]["saved_pct"], 3)) for k in passed],
        flush=True,
    )
    return {
        "label": label,
        "m": len(x),
        "trace": trace,
        "seed": seed,
        "bucket": tuned,
        "copies": len(banks),
        "counts": counts,
        "plan": native,
        "policies": policies,
        "checks": stats,
        "us": series,
        "fastest": fastest,
        "comparisons": comparisons,
        "passed": passed,
    }


if __name__ == "__main__":
    run(
        __doc__,
        __file__,
        evaluate,
        (ROOT / "recheck_tables.py", ROOT / "gate_sweep.py"),
    )
