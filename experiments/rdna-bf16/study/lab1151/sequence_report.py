"""Compare two seeded replays. Check geometry, sample order, and replay errors."""

from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median, mean
import argparse
import csv
import json
import math

RUNS = Path(__file__).resolve().parent / "runs"
ROWS = {*range(1, 9), 16, 24, 32, 40, 48, 56, 64, 128, 256, 512}


def read(tag, mode):
    by_shape = {}
    for r in map(json.loads, (RUNS / (tag + ".jsonl")).read_text().splitlines()):
        k = (r["tp"], r["m"]) if mode == "stack" else (r["m"],)
        assert k not in by_shape
        assert r["clock"] == "hip_event_per_replay"
        by_shape[k] = r
    return by_shape


def check(samples, order):
    sequence = Counter(tuple(p) for p in order)
    assert (
        set(sequence) == set(permutations(samples)) and len(set(sequence.values())) == 1
    )
    for xs in samples.values():
        assert len(xs) == len(order) and all(0 < t < 1e7 for t in xs)
    return {k: median(xs) for k, xs in samples.items()}


def compare(times, paths, new, *refs):
    gains, directions, wins, drift = [], [], [], []
    medians = []
    for sample, path in zip(times, paths, strict=True):
        mid = check(sample, path)
        medians.append(mid)
        for ref in refs:
            gain = [
                100 * (1 - a / b) for a, b in zip(sample[new], sample[ref], strict=True)
            ]
            gains.extend((median(gain), 100 * (1 - mid[new] / mid[ref])))
            wins.append(sum(x > 0 for x in gain))
            for flag in (True, False):
                directions.append(
                    median(
                        d
                        for d, p in zip(gain, path, strict=True)
                        if (p.index(ref) < p.index(new)) == flag
                    )
                )
        if len(refs) > 1:
            a, b = [mid[k] for k in refs]
            paired = median(
                100 * (1 - j / k)
                for j, k in zip(sample[refs[1]], sample[refs[0]], strict=True)
            )
            drift.extend((100 * abs(1 - b / a), abs(paired)))
    result = {
        "us": mean(m[k] for m in medians for k in refs),
        "saved_pct": 100
        * (
            1
            - mean(m[new] for m in medians) / mean(m[k] for m in medians for k in refs)
        ),
        "min_saved_pct": min(gains),
        "weaker_order_pct": min(directions),
        "min_wins": min(wins),
    }
    if drift:
        result["max_aa_drift_pct"] = max(drift)
    return result


def report(pair, entry, times, methods, ablate=False):
    order = [r["order"] for r in pair]
    rounds = len(order[0])
    assert pair[0]["seed"] != pair[1]["seed"] and len(order[1]) == rounds
    entry["rounds_each"] = rounds
    output = "worker" if "worker" in times[0] else 2
    entry["worker_us"] = median(median(t[output]) for t in times)
    for name, *ref in methods:
        comparison = compare(times, order, output, *ref)
        entry.update({name + "_" + k: v for k, v in comparison.items()})
    if ablate:
        for test in ("gdn", "qsa"):
            ctl = compare(times, order, test, "independent", "independent2")
            entry.update({test + "_only_" + k: v for k, v in ctl.items() if k != "us"})
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in entry.items()}


def stack(pair):
    r, s = pair
    for k in ("tp", "m", "actual", "pairs", "specs"):
        assert r[k] == s[k], k
    assert r["actual"] == (r["tp"] == 1)
    error = max(v for p in pair for v in p["errors"].values())
    assert 0 <= error < 0.006
    entry = dict(
        tp=r["tp"],
        m=r["m"],
        weights=120,
        operands="checkpoint" if r["actual"] else "generated",
        gdn_paired=30 * ("gdn" in r["pairs"]),
        qsa_paired=10 * ("qsa" in r["pairs"]),
        max_relative_l2=error,
    )
    ablate = "independent2" in r["samples"]
    methods = (
        [("independent", "independent", "independent2"), ("gdn", "gdn"), ("qsa", "qsa")]
        if ablate
        else [("stock", "a", "b"), ("independent", "independent"), ("prior", "prior")]
    )
    return report(pair, entry, [v["samples"] for v in pair], methods, ablate)


def ordered(pair):
    r, s = pair
    for k in (
        "mode",
        "m",
        "projections",
        "lm_heads",
        "streams",
        "shapes",
        "paired_calls",
        "paired_gdn",
        "paired_qsa",
        "active",
        "head_active",
    ):
        assert r[k] == s[k], k
    for label in ("dense", "with_head"):
        if r[label] is None:
            assert s[label] is None
            continue
        info = {
            k: r[k]
            for k in (
                "m",
                "mode",
                "projections",
                "streams",
                "active",
                "paired_calls",
                "paired_gdn",
                "paired_qsa",
            )
        }
        info["work"] = label
        info["head_active"] = label == "with_head" and r["head_active"]
        info["head_changed"] = (
            sum(p["head_changed"] for p in pair) if label == "with_head" else None
        )
        errors = [p["max_rel_l2"] for p in pair]
        if label == "with_head":
            errors.extend(p["head_l2"] for p in pair)
        assert all(0 <= x < 0.006 for x in errors)
        info["max_relative_l2"] = max(errors)
        tasks = [("stock", 0, 1)]
        if r["paired_calls"]:
            tasks.append(("independent", 3))
        yield report(
            pair, info, [dict(enumerate(v[label]["times"])) for v in pair], tasks
        )


def main(args):
    a, b = [read(tag, args.mode) for tag in args.tags]
    assert a and a.keys() == b.keys()
    if args.mode == "stack":
        if not args.partial:
            assert set(a) == {(tp, m) for tp in (1, 2) for m in ROWS}
        result = [stack((a[k], b[k])) for k in sorted(a)]
    else:
        if not args.partial:
            assert set(a) in (
                {(i,) for i in (1, 2, 4, 8, 16, 64, 128, 512)},
                {(i,) for i in ROWS - {24, 32, 40, 48, 56, 256}},
            )
        result = [row for k in sorted(a) for row in ordered((a[k], b[k]))]
    assert all(
        math.isfinite(v) for r in result for v in r.values() if isinstance(v, float)
    )
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in result for k in row))
        )
        writer.writeheader()
        writer.writerows(result)
    for ref in ("stock", "independent", "prior"):
        values = [
            r[ref + "_min_saved_pct"]
            for r in result
            if ref + "_min_saved_pct" in r
            and (
                ref != "independent" or r["gdn_paired"] + r["qsa_paired"] > 0
                if args.mode == "stack"
                else True
            )
        ]
        if values:
            print(
                ref,
                "minimum per shape across controls and runs",
                len(values),
                "median",
                round(median(values), 3),
                "range",
                min(values),
                max(values),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["stack", "ordered"])
    p.add_argument("tags", nargs=2)
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    main(p.parse_args())
