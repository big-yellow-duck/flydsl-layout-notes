"""Compare the measured weight-only read latencies to 85% hardware budgets."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from catalog import HERE, PROJECTIONS
from short import write_csv


def summarize(trials):
    measured = defaultdict(list)
    assert {gpu["index"] for gpu in trials} == {0, 1}
    for gpu in trials:
        assert gpu["arch"].startswith("gfx1201")
        rows = gpu["rows"]
        assert len(rows) == len(PROJECTIONS)
        assert {(r["n"], r["k"]) for r in rows} == set(PROJECTIONS)
        for r in rows:
            n, k = r["n"], r["k"]
            assert r["count"] % 2 == 0 and r["count"] * n * k * 9 // 16 >= 128 * 1024**2
            for t in r["samples"]:
                assert not t["spills"] and len(t["us"]) == 20 and min(t["us"]) > 0
            best = min(r["samples"], key=lambda v: median(v["us"][:7]))
            measured[n, k].append(median(best["us"][7:]))
    with (HERE / "gfx1201-vllm-peaks-full-budgets.csv").open() as f:
        budgets = list(csv.DictReader(f))
    for n, k in sorted(measured, key=lambda p: p[0] * p[1]):
        a, b = measured[n, k]
        time = median([a, b])
        row = {
            "projection": PROJECTIONS[n, k],
            "n": n,
            "k": k,
            "weight_scale_bytes": n * k * 9 // 16,
            "gpu0_us": a,
            "gpu1_us": b,
            "read_us": time,
            "gbps": n * k * 9 / 16 / time / 1000,
        }
        for m in (1, 8, 16, 32, 64):
            cases = [
                r
                for r in budgets
                if (int(r["m"]), int(r["n"]), int(r["k"])) == (m, n, k)
            ]
            assert len(cases) == 2
            row[f"target_m{m}_us"] = float(cases[0]["target_us"])
            for r in cases:
                row[f"layer_m{m}_{r['flydsl']}_us"] = float(r["layer_us"])
        print(
            n,
            k,
            round(time, 3),
            round(row["gbps"], 1),
            *[round(row[f"target_m{m}_us"], 2) for m in (1, 16, 64)],
        )
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2)
    args = parser.parse_args()
    name = "gfx1201-vllm-weight-stream"
    archive = HERE / (name + ".json.gz")
    if args.data:
        trials = [json.loads(p.read_text()) for p in args.data]
    else:
        with gzip.open(archive, "rt") as f:
            trials = json.load(f)
    result = list(summarize(sorted(trials, key=lambda g: g["index"])))
    write_csv("weight-stream", "", result)
    if args.data:
        with gzip.open(archive, "wt") as f:
            json.dump(trials, f)


if __name__ == "__main__":
    main()
