"""Summarize held-out 81-layer HC replays, including every retained prior path."""

import argparse
import csv
import json
from pathlib import Path
from sequence_report import report, RUNS, ROWS


def index(tag):
    by_key = {}
    for line in (RUNS / (tag + ".jsonl")).read_text().splitlines():
        row = json.loads(line)
        key = (row["mode"], row["m"])
        assert key not in by_key
        assert row["layers"] == 81 and row["elements"] == row["m"] * 2048 * 81
        assert row["fused"] == sum({"256": 1, "272": 80}[k] for k in row["configs"])
        assert len(row["times"]) == 4 and len(row["order"]) >= 24
        assert len(row["differing"]) == 4 and all(
            0 <= v <= row["elements"] for v in row["differing"]
        )
        assert set(row["errors"]) == {"stock", "captured", "fp32"}
        for series in row["errors"].values():
            assert len(series) == 4 and all(0 <= v < 0.006 for v in series)
        by_key[key] = row
    return by_key


def check_control(row, tables):
    eager = row["mode"] == "eager"
    assert row["mode"] in ("graph", "eager")
    name = "eager_routes.json" if eager else "routes.json"
    hc = json.loads((tables / ("hc_" + name)).read_bytes())
    singles = json.loads((tables / name).read_bytes())
    m = row["m"]
    key = f"gfx1151/{m}/8192/256/"
    configs = {k[len(key) :]: v for k, v in hc.items() if k.startswith(key)}
    prior = "p0_fused" if m in (1, 2, 4) else singles.get(key + "256", "stock")
    assert configs == row["configs"] and prior == row["control"]


def summary(tags, tables=None, partial=False):
    a, b = map(index, tags)
    assert set(a) == set(b) and a
    if not partial:
        assert set(a) == {("graph", m) for m in ROWS}
        assert all(
            row["clock"] == "hip_event_per_replay"
            for run in (a, b)
            for row in run.values()
        )
    for mode, m in sorted(a):
        pair = [a[(mode, m)], b[(mode, m)]]
        r, s = pair
        assert r["reverse"] != s["reverse"]
        assert all(r[k] == s[k] for k in ("fused", "configs", "control"))
        if tables:
            check_control(r, tables)
        entry = dict(
            mode=mode,
            m=m,
            layers=81,
            fused=r["fused"],
            elements=r["elements"],
            max_differing_stock=max(t["differing"][0] for t in pair),
            max_differing_worker=max(t["differing"][3] for t in pair),
            **{
                "max_l2_" + name: max(t["errors"][name][3] for t in pair)
                for name in r["errors"]
            },
        )
        methods = ("stock", "repeat", "prior", "worker")
        samples = [dict(zip(methods, t["times"], strict=True)) for t in pair]
        pair = [
            dict(t, order=[[methods[i] for i in order] for order in t["order"]])
            for t in pair
        ]
        yield report(
            pair, entry, samples, [("stock", "stock", "repeat"), ("prior", "prior")]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs=2)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--tables", type=Path, default=RUNS.parent / "rdna_linear")
    p.add_argument("-o", "--out", type=Path, default=RUNS / "hc_stack.csv")
    args = p.parse_args()
    rows = list(summary(args.tags, args.tables, args.partial))
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            r["mode"],
            r["m"],
            r["fused"],
            round(r["stock_saved_pct"], 1),
            round(r["prior_saved_pct"], 1),
            r["max_l2_captured"],
        )
