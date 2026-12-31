"""Validate fixed-history FULL and PIECEWISE text controls, then count effects."""

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from release_report import BASE, CHECKS, LAB, SUFFIX, sha, validate_capture


def read(tag):
    path = BASE / tag
    meta = json.loads(path.with_suffix(SUFFIX).read_bytes())
    full, sizes = validate_capture(meta)
    args = meta["options"]
    assert args["tag"] == "dec31/" + tag and args["quality_only"]
    assert meta["purpose"] == "fixed_text" and meta["clock"] is None
    assert meta["matched_prefill" if full else "matched_decode"] == "common"
    assert all(
        sha(LAB / name) == h or sha(BASE / "sources" / h / name) == h
        for name, h in meta["scripts"].items()
    )
    groups = range(args["groups"])
    rows = defaultdict(dict)
    with path.with_suffix(".text.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["suite"], r["arm"]
            id_ = int(r["seq"]), int(r["step"])
            assert id_ not in rows[key]
            rows[key][id_] = r
            assert int(r["stock_top"] == r["test_top"]) == int(r["match"])
            assert all(int(r[k]) in (0, 1) for k in ("match", "test_hit", "stock_hit"))
            if int(r["match"]):
                assert r["stock_hit"] == r["test_hit"]
            else:
                assert int(r["stock_hit"]) + int(r["test_hit"]) <= 1
            if not int(r["changed"]):
                assert int(r["match"]) and r["stock_nll"] == r["test_nll"]
            assert all(
                math.isfinite(float(r[k]))
                for k in ("stock_nll", "test_nll", "kl", "tv")
            )
            assert 0 <= int(r["changed"]) <= int(r["vocab"]) == 248320
            assert float(r["kl"]) >= -1e-10 and 0 <= float(r["tv"]) <= 1
    checks = {(c["suite"], c["arm"]): c for c in meta["checks"]}
    assert len(checks) == len(meta["checks"]) == len(sizes) * len(groups) * 3
    assert len(rows) == len(sizes) * len(groups) * 2
    for n, group, arm in product(sizes, groups, CHECKS):
        suite = f"{args['mode']}_{n}_{group}"
        key = suite, arm
        case = checks[key]
        matched = checks[suite, "stock"]
        assert case["width"] == meta["rows"][str(n)]
        assert case["first"] == int(full) and case["replay_count"] > 0
        assert case["recapture"] == ("repeat" if arm == "stock" else arm + "2")
        assert case["logits"] == case["repeated"] and len(case["logits"]) == 64
        assert (
            case["stock"] == matched["logits"] and case["inputs"] == matched["inputs"]
        )
        b = n if full else 1
        assert case["shape"] == [b, args["steps"], 248320]
        if full:
            assert (
                case["prefill"] == matched["prefill"]
                and case["replay_count"] == args["steps"] - 1
            )
        if arm == "stock":
            assert case["changed"] == 0
            continue
        assert set(rows[key]) == set(product(range(b), range(int(full), args["steps"])))
        values = rows[key].values()
        assert all(
            r["inputs"] == case["inputs"] and int(r["prompt_tokens"]) == case["prefix"]
            for r in values
        )
        assert case["choices"] == sum(1 - int(r["match"]) for r in values)
        assert case["changed"] == sum(int(r["changed"]) for r in values)
        assert (case["changed"] == 0) == (case["stock"] == case["logits"])
        assert case["stock_hits"] == sum(int(r["stock_hit"]) for r in values)
        assert case["hits"] == sum(int(r["test_hit"]) for r in values)
        for idx, r in rows[key].items():
            other = rows[suite, "worker" if arm == "independent" else "independent"][
                idx
            ]
            assert all(
                other[k] == r[k]
                for k in ("stock_hit", "stock_nll", "stock_top", "stock_margin")
            )
    return meta, rows


def summarize(tag):
    meta, data = read(tag)
    for arm in CHECKS[1:]:
        rows = [
            r for (_, a), values in data.items() if a == arm for r in values.values()
        ]
        before = sum(int(r["stock_hit"]) for r in rows)
        after = sum(int(r["test_hit"]) for r in rows)
        lost = sum(r["stock_hit"] == "1" and r["test_hit"] == "0" for r in rows)
        gained = sum(r["stock_hit"] == "0" and r["test_hit"] == "1" for r in rows)
        assert before - lost + gained == after
        yield {
            "tag": tag,
            "mode": meta["varying"],
            "arm": meta["options"]["comparator"]
            if arm == "independent"
            else "candidate",
            "package": meta["manifest"],
            "rows": len(rows),
            "logits": 248320 * len(rows),
            "changed_logits": sum(int(r["changed"]) for r in rows),
            "changed_rows": sum(int(r["changed"]) > 0 for r in rows),
            "changed_top": sum(r["match"] == "0" for r in rows),
            "stock_hits": before,
            "hits": after,
            "lost": lost,
            "gained": gained,
            "nll_delta": mean(
                float(r["test_nll"]) - float(r["stock_nll"]) for r in rows
            ),
            "mean_kl": mean(float(r["kl"]) for r in rows),
            "max_tv": max(float(r["tv"]) for r in rows),
            "largest_changed_margin": max(
                [float(r["stock_margin"]) for r in rows if r["match"] == "0"],
                default=0.0,
            ),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    table = [r for tag in args.tags for r in summarize(tag)]
    for r in table:
        print(
            r["tag"],
            r["arm"],
            r["rows"],
            "rows",
            r["changed_top"],
            "changed choices",
            r["stock_hits"],
            "->",
            r["hits"],
            "lost",
            r["lost"],
            "gained",
            r["gained"],
        )
    if args.output:
        with args.output.open("x") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
