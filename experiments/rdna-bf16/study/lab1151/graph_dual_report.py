"""Validate same-process dual-capture controls and summarize matched repeats."""

import argparse
import csv
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
from statistics import median, mean

RUNS = Path(__file__).resolve().parent / "runs"
ARMS = ("stock", "repeat", "independent", "worker")
METRICS = ("graph_ms",)


def study(path, *, trial=False):
    grouped = defaultdict(lambda: defaultdict(dict))
    diagnostic = {}
    flags = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "check" in row:
            d = row["check"]
            k = (d["batch"], d["arm"])
            assert k not in diagnostic and d["changed"] <= d["logits"]
            assert d["batch"] * d["steps"] * 248320 == d["logits"]
            if d["arm"] in ("stock", "repeat"):
                assert not d["changed"] and not d["choices"] and not d["max_rel_l2"]
            diagnostic[k] = d
            continue
        b, arm = row["batch"], row["arm"]
        assert (
            row["history"]
            == diagnostic[b, arm]["history"]
            == diagnostic[b, "stock"]["history"]
        )
        assert row["steps"] == diagnostic[b, arm]["steps"]
        assert (
            b
            <= row.get("capture_rows", b)
            == diagnostic[b, arm].get("capture_rows", b)
            == diagnostic[b, "stock"].get("capture_rows", b)
        )
        assert (
            row.get("prompt")
            == diagnostic[b, arm].get("prompt")
            == diagnostic[b, "stock"].get("prompt")
        )
        assert row.get("incremental", False) == diagnostic[b, arm].get(
            "incremental", False
        )
        assert len(row["graph_ms"]) == row["steps"] - row["warm"] > 0
        assert all(math.isfinite(t) and t > 0 for t in row["graph_ms"])
        assert row.get("clock") == "hip_event_per_replay" or (
            "clock" not in row and "span_ms" in row and trial
        )
        flags.add((row["reverse"], row["seed"], row["steps"], row["warm"]))
        sample = grouped[b][row["round"]]
        assert arm not in sample
        sample[arm] = dict(
            slot=row["slot"],
            graph_ms=mean(row["graph_ms"]),
        )
    assert grouped and len(flags) == 1
    assert len({d.get("incremental", False) for d in diagnostic.values()}) == 1
    assert set(diagnostic) == set(itertools.product(grouped, ARMS))
    for b, cases in grouped.items():
        orders = []
        assert set(cases) == set(range(len(cases)))
        for sample in cases.values():
            assert set(sample) == set(ARMS)
            assert sorted(r["slot"] for r in sample.values()) == [0, 1, 2, 3]
            orders.append(tuple(sorted(ARMS, key=lambda arm: sample[arm]["slot"])))
        assert len(set(orders)) == len(orders)
        if not trial:
            assert set(orders) == set(itertools.permutations(ARMS))
    return dict(grouped), diagnostic, flags.pop()


def stats(cases, metric):
    series = {a: [r[a][metric] for r in cases.values()] for a in ARMS}
    direction = -1
    result = {a: median(v) for a, v in series.items()}
    result["drift_pct"] = abs(1 - result["stock"] / result["repeat"]) * 100
    for name, control in (
        ("independent", "stock"),
        ("worker", "stock"),
        ("worker", "independent"),
    ):
        controls = ("stock", "repeat") if control == "stock" else (control,)
        k = f"{name}_vs_{control}"
        percent = []
        hits = []
        weaker_order = []
        for base in controls:
            ratio = [
                direction * 100 * (a / b - 1)
                for a, b in zip(series[name], series[base], strict=True)
            ]
            percent.append(median(ratio))
            hits.append(sum(v > 0 for v in ratio))
            for isearly in (False, True):
                side = [
                    q
                    for q, v in zip(ratio, cases.values(), strict=True)
                    if (v[name]["slot"] < v[base]["slot"]) == isearly
                ]
                if side:
                    weaker_order.append(median(side))
        result[k + "_pct"] = min(percent)
        result[k + "_ordered_pct"] = min(weaker_order)
        result[k + "_wins"] = min(hits)
    return result


def summarize(paths, *, trial=False):
    studies = [study(path, trial=trial) for path in paths]
    scopes = {d.get("incremental", False) for st in studies for d in st[1].values()}
    assert len(scopes) == 1
    incremental = scopes.pop()
    if not trial:
        assert len(studies) == 2
        (p, q) = studies
        assert p[0].keys() == q[0].keys() and p[2][2:] == q[2][2:]
        assert all(
            p[1][k]["history"] == q[1][k]["history"]
            and p[1][k].get("prompt") == q[1][k].get("prompt")
            and p[1][k].get("capture_rows") == q[1][k].get("capture_rows")
            for k in p[1]
        )
        assert p[2][0] != q[2][0] and p[2][1] != q[2][1]
    out = []
    for batch in sorted(studies[0][0]):
        for metric in METRICS:
            blocks = [stats(g[batch], metric) for g, d, f in studies]
            steps, warm = studies[0][2][2:]
            row = dict(
                batch=batch,
                capture_rows=studies[0][1][batch, "stock"].get("capture_rows", batch),
                prompt=studies[0][1][batch, "stock"].get("prompt"),
                policies="pairs,pairs,hc,shared"
                if incremental
                else "stock,stock,single,all",
                metric=metric,
                runs=len(blocks),
                rounds=len(studies[0][0][batch]),
                tokens=steps - warm,
            )
            for k in blocks[0]:
                values = [block[k] for block in blocks]
                row[k] = (mean if k in ARMS else max if k == "drift_pct" else min)(
                    values
                )
            for k in (
                "worker_vs_stock",
                "independent_vs_stock",
                "worker_vs_independent",
            ):
                row[k + "_passes"] = bool(
                    not trial
                    and all(
                        x[k + "_pct"] >= max(1, 2 * x["drift_pct"])
                        and x[k + "_ordered_pct"] > 0
                        and x[k + "_wins"] >= 18
                        for x in blocks
                    )
                )
            row["history"] = studies[0][1][batch, "stock"]["history"]
            row["evidence"] = "|".join(p.name for p in paths)
            if incremental:

                def relabel(k):
                    return (
                        k.replace("stock", "pairs")
                        .replace("independent", "plus_hc")
                        .replace("worker", "plus_shared")
                    )

                row = {relabel(k): v for k, v in row.items()}
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("-o", type=Path)
    args = ap.parse_args()
    result = summarize([RUNS / (p + ".jsonl") for p in args.tags], trial=args.trial)
    for r in result:
        if "plus_hc" in r:
            print(
                r["batch"],
                r["metric"],
                *(
                    round(r[k], 3)
                    for k in (
                        "pairs",
                        "repeat",
                        "plus_hc",
                        "plus_shared",
                        "drift_pct",
                        "plus_shared_vs_plus_hc_pct",
                    )
                ),
                r["plus_shared_vs_plus_hc_passes"],
            )
            continue
        print(
            r["batch"],
            r["metric"],
            *(round(r[k], 3) for k in (*ARMS, "drift_pct", "worker_vs_stock_pct")),
            r["worker_vs_stock_passes"],
        )
    if args.o:
        if args.trial and args.o.resolve() == RUNS / "graph_dual.csv":
            raise ValueError("Partial diagnostic cannot replace the balanced report")
        with args.o.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(result[0]))
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    main()
