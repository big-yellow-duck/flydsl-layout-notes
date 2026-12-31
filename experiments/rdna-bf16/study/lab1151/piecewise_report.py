"""Check PIECEWISE per-graph event sets, matching controls and ROCTx launches."""

import argparse
import csv
from collections import defaultdict
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean
from graph_dual_report import ARMS, RUNS, stats
from model_report import trace


def study(tag, *, trial=False, profile=False):
    lab = RUNS / tag
    meta = json.loads(lab.with_suffix(".audit.json").read_bytes())
    cases = defaultdict(lambda: defaultdict(dict))
    diagnostic = {}
    flags = set()
    assert meta["segments"] > 0 and tuple(meta["arms"]) == ARMS
    for raw in map(json.loads, lab.with_suffix(".jsonl").read_text().splitlines()):
        r = raw.get("check", raw)
        n, a = r["prompt"], r["arm"]
        assert a in ARMS and r["clock"] == "hip_event_per_segment"
        assert r["incremental"] == meta["incremental"]
        assert n <= r["width"] == meta["widths"][str(n)]
        if "check" in raw:
            assert (n, a) not in diagnostic
            if a in ("stock", "repeat"):
                assert r["changed"] == r["max_delta"] == r["rel_l2"] == 0
            assert 0 <= r["changed"] <= 248320 and math.isfinite(r["rel_l2"])
            diagnostic[n, a] = r
            continue
        assert (
            r["history"]
            == diagnostic[n, a]["history"]
            == diagnostic[n, "stock"]["history"]
        )
        assert r["token"] == diagnostic[n, a]["token"]
        assert diagnostic[n, "stock"]["token"] == diagnostic[n, "repeat"]["token"]
        assert len(r["graph_ms"]) == meta["segments"] and all(
            math.isfinite(t) and t > 0 for t in r["graph_ms"]
        )
        flags.add((r["reverse"], r["seed"]))
        part = cases[n][r["round"]]
        assert a not in part
        part[a] = dict(slot=r["slot"], graph_ms=math.fsum(r["graph_ms"]))
    assert len(flags) == 1 and set(cases) == set(map(int, meta["widths"]))
    assert len(diagnostic) == 4 * len(cases)
    for rows in cases.values():
        assert set(rows) == set(range(len(rows)))
        orders = set()
        for item in rows.values():
            assert set(item) == set(ARMS) and {r["slot"] for r in item.values()} == {
                0,
                1,
                2,
                3,
            }
            orders.add(tuple(sorted(ARMS, key=lambda a: item[a]["slot"])))
        if not trial:
            assert len(rows) == 24 and orders == set(permutations(ARMS))
    if profile:
        assert trial
        launches = trace(lab, measured_steps=1)
        required = {f"pw_{arm}_{n}" for n in cases for arm in ARMS}
        assert len(launches) == len(required)
        arm_ids = {}
        for r in launches:
            required.remove(r["tag"])
            _, arm, key = r["tag"].split("_")
            g = r["graph_ids"]
            assert r["graph_calls"] == len(g) == meta["segments"], (
                r["tag"],
                r["graph_calls"],
                len(g),
                meta["segments"],
            )
            sig = (arm, meta["widths"][key])
            assert arm_ids.setdefault(sig, g) == g
            assert r["in_graph"] > 0 and not r["new_outside"], r
            if not meta["incremental"] and arm in ("stock", "repeat"):
                assert not r["new_in_graph"], r
        assert not required
        flat = [i for ids in arm_ids.values() for i in ids]
        assert len(set(flat)) == len(flat)
        lab.with_suffix(".trace.json").write_text(json.dumps(launches, indent=2) + "\n")
        print("reconciled", len(launches), "prefills,", len(flat), "unique graphs")
    return meta, diagnostic, cases, flags.pop()


def summarize(tags, *, trial=False, profile=False):
    assert trial or len(tags) == 2
    studies = [study(t, trial=trial, profile=profile) for t in tags]
    meta, checks, cases, _ = studies[0]
    assert all(s[0] == meta for s in studies)
    assert all(s[1] == checks for s in studies)
    if not trial:
        assert all(x != y for x, y in zip(studies[0][3], studies[1][3], strict=True))
    results = []
    for n in sorted(cases):
        parts = [stats(s[2][n], "graph_ms") for s in studies]
        result = dict(
            prompt=n,
            capture_rows=meta["widths"][str(n)],
            segments=meta["segments"],
            metric="sum_graph_ms",
            runs=len(tags),
            rounds=len(cases[n]),
            incremental=meta["incremental"],
        )
        for key in parts[0]:
            f = mean if key in ARMS else max if key == "drift_pct" else min
            result[key] = f(p[key] for p in parts)
        for cmp in ("worker_vs_stock", "worker_vs_independent", "independent_vs_stock"):
            result[cmp + "_passes"] = bool(
                not trial
                and all(
                    p[cmp + "_pct"] >= max(1, 2 * p["drift_pct"])
                    and p[cmp + "_wins"] >= 18
                    and p[cmp + "_ordered_pct"] > 0
                    for p in parts
                )
            )
        result.update(history=checks[n, "stock"]["history"], evidence="|".join(tags))
        if meta["incremental"]:
            result = {
                k.replace("stock", "pairs")
                .replace("independent", "plus_hc")
                .replace("worker", "plus_shared"): v
                for k, v in result.items()
            }
        results.append(result)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--trial", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("-o", type=Path)
    a = p.parse_args()
    rows = summarize(a.tags, trial=a.trial, profile=a.profile)
    for row in rows:
        print(
            row["prompt"],
            row["capture_rows"],
            row["segments"],
            *[round(v, 4) for v in row.values() if type(v) is float][:5],
        )
    if a.o:
        if a.trial:
            assert a.o.name not in ("piecewise.csv", "pw_incremental.csv")
        with a.o.open("w", newline="") as out:
            writer = csv.DictWriter(out, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
