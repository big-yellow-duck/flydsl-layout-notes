"""Audit repeated FULL decode logits on a forced sequence, before and after position 32.

Each batch/prompt uses the same history for all requests in all six tests.
The two stock-again comparisons reuse the same capture; the two duplicate
comparisons use independently captured stock graphs. The worker self-test
uses the same worker graph twice. Cross-policy values include both natural
variation and the effect of changing projections.
"""

import argparse, csv, math
from collections import defaultdict
from pathlib import Path

RUN = Path(__file__).resolve().parent / "runs"
KINDS = {
    "base_stock_0": "same_stock",
    "base_stock_2": "same_stock",
    "base_repeat_1": "other_stock",
    "base_repeat_5": "other_stock",
    "base_worker_3": "stock_to_worker",
    "worker_repeat": "same_worker",
}


def load(tag):
    groups = defaultdict(dict)
    history = {}
    steps = set()
    with (RUN / f"{tag}.csv").open() as f:
        for row in csv.DictReader(f):
            b, n, t, p = [int(row[k]) for k in ("batch", "prompt", "step", "position")]
            assert row["kind"] in KINDS and p == n + t - 1
            assert history.setdefault((b, n), row["history"]) == row["history"]
            assert len(row["history"]) == 64 and int(row["elements"]) == 248320 * b
            assert 0 <= int(row["high"]) <= int(row["argmax"]) <= int(row["rows"]) <= b
            assert 0 <= int(row["changed"]) <= int(row["elements"])
            assert int(row["rows"]) <= int(row["changed"]) <= int(row["rows"]) * 248320
            assert all(
                math.isfinite(float(row[k])) and float(row[k]) >= 0
                for k in ("max_tv", "max_rel", "max_abs")
            )
            assert float(row["max_tv"]) <= 1.000001
            assert bool(int(row["changed"])) == bool(float(row["max_abs"]))
            data = groups[b, n, row["kind"]]
            assert t not in data
            data[t] = row
            steps.add(t)
    assert history and steps == set(range(len(steps)))
    assert set(groups) == {(*s, k) for s in history for k in KINDS}
    assert all(v.keys() == steps for v in groups.values())
    return groups, history


def summarize(tag):
    groups, history = load(tag)
    pooled = defaultdict(list)
    for (b, n, k), data in groups.items():
        for r in data.values():
            for band in ["all", "0-31" if int(r["position"]) < 32 else "32+"]:
                pooled[KINDS[k], band].append(r)

    def metrics(k, band, data):
        def total(name):
            return sum(int(r[name]) for r in data)

        return dict(
            run=tag,
            kind=k,
            position_range=band,
            token_positions=total("batch"),
            changed_rows=total("rows"),
            argmax=total("argmax"),
            high=total("high"),
            changed_logits=total("changed"),
            total_logits=total("elements"),
            first_change=min(
                (int(r["position"]) for r in data if int(r["changed"])), default=""
            ),
            max_rel=max(float(r["max_rel"]) for r in data),
            max_tv=max(float(r["max_tv"]) for r in data),
            max_abs=max(float(r["max_abs"]) for r in data),
        )

    return [
        metrics(k, band, rows) for (k, band), rows in sorted(pooled.items())
    ], history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--same-history", action="store_true")
    p.add_argument("--strict", nargs="+", default=[])
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    assert set(args.strict) <= set(args.runs)
    allrows = []
    reference = None
    for tag in args.runs:
        rows, h = summarize(tag)
        if reference is not None:
            assert h.keys() == reference.keys()
            if args.same_history:
                assert h == reference
        reference = h
        for r in rows:
            if r["position_range"] != "all":
                continue
            print(
                tag,
                r["kind"],
                r["first_change"],
                r["changed_rows"],
                r["argmax"],
                r["high"],
                "of",
                r["token_positions"],
                round(r["max_tv"], 6),
            )
            if tag in args.strict and r["kind"] != "stock_to_worker":
                assert r["changed_logits"] == 0, r
        allrows += rows
    if args.o:
        with args.o.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(allrows[0]))
            w.writeheader()
            w.writerows(allrows)


if __name__ == "__main__":
    main()
