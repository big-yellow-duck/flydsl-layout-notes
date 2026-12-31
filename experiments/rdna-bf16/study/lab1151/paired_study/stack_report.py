"""Check the registered 40-layer stack and report gains by row count."""

import argparse
import itertools
import json
import math
from collections import Counter
from statistics import median

from review import F, R, compare, csv_out, obj, save, sha

METHODS = ("stock", "repeat", "single", "paired")
PERMUTATIONS = sorted(itertools.permutations(METHODS))


def verify(folder, tag):
    root = folder / "stage"
    expected = {
        "SHA256SUMS": sha(root / "SHA256SUMS"),
        "graph_events.py": sha(R.parent / "graph_events.py"),
        "stack.py": sha(R.parent / "paired_study/stack.py"),
    }
    tables = {}
    exact = {}
    for f in ("qsa", "gdn"):
        tables[f] = obj(root / "lab1151/rdna_linear" / f"{f}_pair_routes.json")
        exact[f] = obj(folder / f"{f}_pair_routes_exact.json")
    pairs = {}
    records = list(map(json.loads, (folder / f"{tag}.jsonl").read_text().splitlines()))
    for r in records:
        m, tp, rank = r["m"], r["tp"], r["rank"]
        assert r["clock"] == "hip_event_per_replay" and r["sources"] == expected
        assert r["inputs_sha256"] == sha(R / f"dec31/bf16/stack_inputs/{m}.safetensors")
        assert sorted(map(tuple, r["orders"])) == PERMUTATIONS
        assert set(r["times"]) == set(METHODS)
        assert all(
            len(v) == 24 and all(0 < t < math.inf for t in v)
            for v in r["times"].values()
        )
        assert set(r["keys"]) == tables.keys()
        assert r["routes"] == {f: r["keys"][f] in d for f, d in tables.items()}
        for f, (n, b) in {
            "gdn": (12288 // tp, 64 // tp),
            "qsa": (9216 // tp, 640),
        }.items():
            assert r["keys"][f] == f"gfx1151/{m}/{n}/{b}/2048/2112/2112"
        assert all(0 <= v < 0.006 for v in r["max_rel_l2"].values())
        assert all(0 <= v < 0.003 for v in r["max_fp32_sample"].values())
        assert set(r["bits"]) == set(METHODS)
        for method, rows in r["bits"].items():
            assert len(rows) == 40 and all(len(row) == 3 for row in rows)
            if method in ("stock", "repeat"):
                assert not any(map(any, rows))
        for j, (one, both) in enumerate(
            zip(r["bits"]["single"], r["bits"]["paired"], strict=True)
        ):
            fam = "qsa" if j % 4 == 3 else "gdn"
            assert one[2] == both[2]
            if not r["routes"][fam]:
                assert one == both
            elif m <= 8 or r["keys"][fam] in exact[fam]:
                assert both[:2] == [0, 0]
        key = tp, m
        group = pairs.setdefault(key, {})
        assert rank not in group
        group[rank] = r
    assert [k for k, v in pairs.items() if set(v) != {0, 1}] == []
    assert [(r["tp"], r["m"]) for r in records if r["rank"] == 0] == [
        (r["tp"], r["m"]) for r in reversed(records) if r["rank"] == 1
    ]
    return pairs


def stats(group):
    first, second = group[0], group[1]
    assert first["seed"] != second["seed"] and first["routes"] == second["routes"]
    routes = first["routes"]
    count = 30 * routes["gdn"] + 10 * routes["qsa"]
    drift = 100 * max(
        abs(1 - median(r["times"]["stock"]) / median(r["times"]["repeat"]))
        for r in group.values()
    )
    out = {
        "tp": first["tp"],
        "m": first["m"],
        "gdn": int(routes["gdn"]),
        "qsa": int(routes["qsa"]),
        "paired_layers": count,
        "aa_max_pct": drift,
        "max_rel_l2": max(r["max_rel_l2"]["paired"] for r in group.values()),
        "max_fp32_sample": max(r["max_fp32_sample"]["paired"] for r in group.values()),
    }
    for method in METHODS:
        out[f"{method}_ms"] = (
            median(median(r["times"][method]) for r in group.values()) / 1e3
        )
    # Same lower-of-two statistic as the isolated projection rows, with the
    # two independent graph captures and opposite orders kept separate.
    for label, controls in (("stock", ("stock", "repeat")), ("single", ("single",))):
        values = [
            compare(r, "paired", ref, "times")
            for r in group.values()
            for ref in controls
        ]
        for index, metric in enumerate(("min_pct", "min_hits", "order_pct")):
            out[f"vs_{label}_{metric}"] = (1 if index == 1 else 100) * min(
                v[index] for v in values
            )
    if not count:
        status = "no_pair"
    elif all(
        out[f"vs_single_{name}"] > threshold
        for name, threshold in (
            ("min_pct", 2 * drift),
            ("min_hits", 0.70),
            ("order_pct", 0),
        )
    ):
        status = "above_drift"
    elif out["vs_single_min_pct"] > 0:
        status = "positive"
    else:
        status = "mixed_or_slower"
    out["vs_single_signal"] = status
    return out


def report(folder, tag):
    grouped = verify(folder, tag)
    rows = [stats(grouped[k]) for k in sorted(grouped)]
    csv_out(folder / f"{tag}.csv", rows)
    overview = {}
    for tp in (1, 2):
        active = [r for r in rows if r["tp"] == tp and r["paired_layers"]]
        if not active:
            continue
        summary = {
            "m": [r["m"] for r in active],
            "signals": dict(Counter(r["vs_single_signal"] for r in active)),
            "min_pct_vs_single": min(r["vs_single_min_pct"] for r in active),
            "median_pct_vs_single": median(r["vs_single_min_pct"] for r in active),
            "median_pct_vs_stock": median(r["vs_stock_min_pct"] for r in active),
            "max_fp32_sample": max(r["max_fp32_sample"] for r in active),
            "max_rel_l2": max(r["max_rel_l2"] for r in active),
        }
        print("TP", tp, summary)
        overview[tp] = summary
    save(folder / f"{tag}_summary.json", overview)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("tag", nargs="?", default="stack")
    a = p.parse_args()
    report(F / a.run, a.tag)
