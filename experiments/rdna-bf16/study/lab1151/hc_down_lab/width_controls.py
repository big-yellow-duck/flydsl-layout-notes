"""Check both preselected ordinary controls against the same stock replay."""

import csv
from statistics import mean, median

from lab1151.sequence_report import compare

from .grid import ROOT, read, records, save
from .report import load


def check():
    a, b = load("width_a"), load("width_b")
    plans = read("width_hold")
    labels = ("stock", "current", "repeat", "strip")
    with (ROOT / "width_held.csv").open() as f:
        held = {r["key"]: r for r in csv.DictReader(f)}
    rows = []
    candidates = {}
    for key in sorted(plans, key=lambda k: int(k.split("/")[1])):
        x, y = a[key], b[key]
        assert (
            x["clock"] == y["clock"] == "hip_event" and x["copies"] == y["copies"] == 80
        )
        assert x["seed"] != y["seed"] and x["source"] == y["source"]
        assert (
            x["specs"]
            == y["specs"]
            == [
                "stock",
                plans[key]["current"],
                plans[key]["current"],
                plans[key]["candidate"],
            ]
        )
        series = [dict(zip(labels, r["times"]["rotate"], strict=True)) for r in (x, y)]
        order = [
            [[labels[i] for i in permutation] for permutation in r["orders"]]
            for r in (x, y)
        ]
        trial = [compare(series, order, name, "stock") for name in labels[1:3]]
        stock = trial[0]["us"]
        current = mean(median(v[k]) for v in series for k in labels[1:3])
        assert abs(current - float(held[key]["current_us"])) < 1e-6
        limits = {
            k: min(v[k] for v in trial)
            for k in ("min_saved_pct", "weaker_order_pct", "min_wins")
        }
        gate = float(held[key]["threshold_pct"])
        err = max(r["errors"][i][0] for r in (x, y) for i in (1, 2))
        passed = (
            err < 0.003
            and limits["min_saved_pct"] > gate
            and limits["weaker_order_pct"] > 0
            and limits["min_wins"] >= 18
        )
        rows.append(
            {
                "m": x["m"],
                "control": x["specs"][1]["kernel"],
                "stock_us": stock,
                "current_us": current,
                "saved_pct": 100 * (1 - current / stock),
                **limits,
                "threshold_pct": gate,
                "max_fp32": err,
                "passed": passed,
            }
        )
        if passed and x["m"] > 256:
            candidates[key] = [plans[key]["current"]]
    records("width_controls", rows)
    save("width_ordinary", candidates)
    print(len(candidates), "wide nominees")


if __name__ == "__main__":
    check()
