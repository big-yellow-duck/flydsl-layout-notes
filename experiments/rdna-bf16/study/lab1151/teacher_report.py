"""Summarize whole-vocabulary, fixed-prefix tests by workload and model path."""

import argparse, csv, math
from statistics import mean
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent / "runs"


def key(row):
    return row["suite"], int(row["seq"]), int(row["step"])


def read(tag):
    with (ROOT / tag / "quality.csv").open() as f:
        data = list(csv.DictReader(f))
    assert data and len({key(r) for r in data}) == len(data)
    for row in data:
        assert all(math.isfinite(float(v)) for k, v in row.items() if k != "suite"), row
        assert int(row["match"]) == int(row["stock_top"] == row["test_top"])
    return {key(r): r for r in data}


def summarize(tag, rows, suite):
    def numbers(name):
        return [float(r[name]) for r in rows]

    a, b = map(mean, map(numbers, ("stock_nll", "test_nll")))
    return dict(
        test=tag,
        suite=suite,
        positions=len(rows),
        matches=int(sum(numbers("match"))),
        tied_stock=sum(float(r["stock_margin"]) == 0 for r in rows),
        mismatches_tied_stock=sum(
            int(r["match"]) == 0 and float(r["stock_margin"]) == 0 for r in rows
        ),
        mismatches_margin_gt_one=sum(
            int(r["match"]) == 0 and float(r["stock_margin"]) > 1 for r in rows
        ),
        high_confidence_stock=sum(float(r["stock_top_prob"]) >= 0.90 for r in rows),
        mismatches_high_confidence=sum(
            int(r["match"]) == 0 and float(r["stock_top_prob"]) >= 0.90 for r in rows
        ),
        agreement_pct=100 * mean(numbers("match")),
        stock_correct=int(sum(numbers("stock_hit"))),
        test_correct=int(sum(numbers("test_hit"))),
        stock_nll=a,
        test_nll=b,
        delta_nll=b - a,
        stock_ppl=math.exp(a),
        test_ppl=math.exp(b),
        mean_kl=mean(numbers("kl")),
        max_kl=max(numbers("kl")),
        mean_tv=mean(numbers("tv")),
        mean_top_regret=mean(numbers("top_regret")),
        max_top_regret=max(numbers("top_regret")),
        max_relative_l2=max(numbers("rel_l2")),
    )


def rows(tags, ref):
    original = read(ref)
    solo = [r for r in original.values() if r["suite"].startswith("single_")]
    if solo:
        assert len(solo) == 8 * 32
        yield summarize("stock_b8_to_b1", solo, "text")
    for tag in tags:
        d = read(tag)
        groups = defaultdict(list)
        for k, r in d.items():
            refrow = original[k]
            assert (
                refrow["test_top"] == r["stock_top"]
                and refrow["test_nll"] == r["stock_nll"]
            ), (tag, k)
            suite = r["suite"].partition("_")[0]
            groups[suite].append(r)
            groups[r["suite"]].append(r)
            groups[suite + ("_first" if int(r["step"]) == 0 else "_next")].append(r)
        assert len(groups["text"]) == 480 and len(groups["piece"]) == 32
        if "ids" in groups:
            assert len(groups["ids"]) == 324
        for suite, g in groups.items():
            yield summarize(tag, g, suite)


def main(tags, ref, out):
    data = list(rows(tags, ref))
    with out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        for r in data:
            w.writerow(r)
            if r["suite"] in ("ids_first", "text", "piece", "ids"):
                print(
                    r["test"],
                    r["suite"],
                    r["positions"],
                    "match%",
                    round(r["agreement_pct"], 1),
                    "delta_nll",
                    round(r["delta_nll"], 5),
                    "KL",
                    round(r["mean_kl"], 6),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--reference", default="teacher_ref")
    p.add_argument("-o", type=Path, default=ROOT / "teacher_results.csv")
    args = p.parse_args()
    main(args.tags, args.reference, args.o)
