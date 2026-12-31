"""Select HC-down trials, checking 80-layer rotations in both directions."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from statistics import mean, median

from hc_gated.review import comparison

from .anchor import BASE, write
from .grid import ROOT, RUNS, route

PRIVATE = {"asym_down", "fold_down", "visit_strip"}


def read(p):
    return json.loads(p.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(tag, plan, *, hold=False):
    src = BASE / (tag + ".jsonl")
    document = read(BASE / (tag + ".manifest.json"))
    assert digest(src) == document["results"]
    home = ROOT.parent
    for name, sha in document["source"].items():
        paths = (
            ROOT / name,
            ROOT / "strip_package" / name,
            home / name,
            home.parent / "hc_gated" / name,
            BASE / name,
            BASE.parent / "original" / name,
            BASE.parent / "sources" / sha / name,
        )
        assert any(p.is_file() and digest(p) == sha for p in paths), name
    results = list(map(json.loads, src.read_text().splitlines()))
    table = read(plan)
    assert len(results) == len(table) and {r["key"] for r in results} == set(
        table
    ) == set(document["inputs"])
    assert digest(plan) == document["source"][plan.name]
    if hold or tag == "anchors":
        details = read(BASE / (tag + ".bits.json"))
        assert all(digest(Path(f)) == h for f, h in details["sha"].items())
        assert len(results) == len(details["outputs"])
    if tag == "rows":
        guard = list(
            map(json.loads, (BASE / "rows.guard.jsonl").read_text().splitlines())
        )
        assert all(0 <= r["max_rel"] < 0.003 for r in guard)
        assert [(r["key"], r["spec"]) for r in guard] == [
            (k, s) for k, v in table.items() for s in v if s["kernel"] == "strip_down"
        ]
    for idx, r in enumerate(results):
        key, m = r["key"], r["m"]
        assert route(m) == key and r["n"] == idx
        assert r["clock"] == "hip_event_per_replay"
        assert r["copies"] == (80 if hold or tag == "visit" or m <= 8 else 16)
        paths = RUNS / "dec31" / ("bf16" if m <= 512 else "bf16_hc")
        meta, *captures = map(
            json.loads, (paths / "capture.jsonl").read_text().splitlines()
        )
        assert meta["kv"] == "bfloat16" and meta["dtype"] == "torch.bfloat16"
        (row,) = [v for v in captures if v["m"] == m]
        assert row["qsa_bf16"][str(m)] == 10
        assert (
            document["inputs"][key]
            == row["sha256"]["hc"]
            == digest(paths / "hc" / f"{m}.safetensors")
        )
        trials = table[key]
        if hold:
            assert r["specs"] == [
                "stock",
                trials["current"],
                trials["current"],
                trials["candidate"],
            ]
            assert sorted(map(tuple, r["orders"])) == list(permutations(range(4)))
            assert r["errors"][1] == r["errors"][2]
        else:
            if tag == "visit":
                trials = [trials["current"], *trials["origins"], *trials["choices"]]
            assert r["specs"] == ["stock", "stock", *trials]
        count = len(r["specs"])
        assert len(r["errors"]) == count and all(
            0 <= e < 0.006 for a in r["errors"] for e in a
        )
        if hold or tag == "anchors":
            info = details["outputs"][idx]
            assert m == info["m"] and info["total"] == m * 272 * r["copies"]
            assert len(info["changed"]) == count and info["changed"][0] == 0
            r["changes"] = info["changed"]
        assert len(r["orders"]) == (24 if hold else 12)
        assert all(sorted(order) == list(range(count)) for order in r["orders"])
        assert set(r["times"]) == {"rotate"} and len(r["times"]["rotate"]) == count
        assert all(
            len(t) == len(r["orders"]) and all(math.isfinite(v) and v > 0 for v in t)
            for t in r["times"]["rotate"]
        )
    return {r["key"]: r for r in results}


def record(name, table):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    path = BASE / (name + ".csv")
    if path.exists():
        assert out.getvalue() == path.read_text()
    else:
        with path.open("x") as f:
            f.write(out.getvalue())


def freeze(args):
    table = read(args.controls)
    observations = defaultdict(list)
    scores = []
    for tag in args.screen:
        plan = (
            BASE / "anchors.json" if tag == "anchors" else ROOT / (tag + "_grid.json")
        )
        for key, r in checked(tag, plan).items():
            times = list(map(median, r["times"]["rotate"]))
            for i, s in enumerate(r["specs"][2:], 2):
                if s == "stock":
                    continue
                gain = min(comparison(r, "rotate", i, j)[0] for j in (0, 1))
                private = (
                    s["kernel"] in PRIVATE
                    or s["kernel"] == "strip_down"
                    and (s["group_tile_m"] == 48 or r["m"] % s["group_tile_m"] != 0)
                )
                row = {
                    "key": key,
                    "m": r["m"],
                    "tag": tag,
                    "i": i,
                    "family": s["kernel"],
                    "copies": r["copies"],
                    "stock_us": mean(times[:2]),
                    "trial_us": times[i],
                    "saved_pct": 100 * gain,
                    "private": private,
                    "max_fp32": r["errors"][i][0],
                    "changes": r.get("changes", [None] * len(times))[i],
                    "captured_diff": r["stock_different"],
                    "spec": json.dumps(s, sort_keys=True),
                }
                observations[key].append((gain, row, s))
                scores.append(row)
    record(args.name + "_screen", scores)
    proposals = {}
    for key, entries in observations.items():
        entries.sort(key=lambda e: e[0], reverse=True)
        incumbent = table.get(key, "stock")
        allowed = [
            t
            for t in entries
            if (args.private or not t[1]["private"])
            and t[1]["max_fp32"] < 0.003
            and t[2] != incumbent
        ]
        best = entries[0]
        winning = allowed and allowed[0][0] > 0.01
        print(
            best[1]["m"],
            best[1]["family"],
            round(100 * best[0], 2),
            "challenger",
            round(100 * allowed[0][0], 2) if winning else None,
        )
        if winning:
            proposals[key] = {"current": incumbent, "candidate": allowed[0][-1]}
    assert proposals
    write(args.name, proposals)


def confirm(args):
    plan = BASE / (args.name + ".json")
    proposals = read(plan)
    control = read(args.controls)
    held = [checked(f"{args.name}{i}", plan, hold=True) for i in range(2)]
    outputs = []
    selected = {}
    for key, v in proposals.items():
        assert v["current"] == control.get(key, "stock")
        if args.latest:
            assert v["current"] == read(args.latest).get(key, "stock")
        a, b = [h[key] for h in held]
        assert (
            a["seed"] != b["seed"]
            and not a["reverse"]
            and b["reverse"]
            and a["source"] == b["source"]
        )
        results = []
        assert a["changes"] == b["changes"]
        for r in (a, b):
            med = list(map(median, r["times"]["rotate"]))
            gain, wins, order = map(
                min,
                zip(*(comparison(r, "rotate", 3, i) for i in range(3)), strict=True),
            )
            drift = abs(1 - med[1] / med[2])
            results.append((gain, wins, order, drift, med[0], mean(med[1:3]), med[3]))
        gain, wins, order, drift, stock, current, test = zip(*results, strict=True)
        passed = (
            min(gain) >= max(0.02, 2 * max(drift))
            and min(wins) >= 18
            and min(order) > 0
            and max(t["errors"][3][0] for t in (a, b)) < 0.003
        )
        outputs.append(
            {
                "key": key,
                "m": a["m"],
                "kernel": v["candidate"]["kernel"],
                "stock_us": mean(stock),
                "control_us": mean(current),
                "candidate_us": mean(test),
                "min_gain_pct": 100 * min(gain),
                "max_drift_pct": 100 * max(drift),
                "min_order_pct": 100 * min(order),
                "min_wins": min(wins),
                "changes": a["changes"][3],
                "max_rel_fp32": max(t["errors"][3][0] for t in (a, b)),
                "passed": passed,
            }
        )
        if passed:
            selected[key] = v["candidate"]
    record(args.name + "_results", outputs)
    write(args.name + "_winners", selected)
    print(len(selected), "of", len(proposals), "confirmed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--screen", nargs="+")
    p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--latest", type=Path)
    p.add_argument("--private", action="store_true")
    args = p.parse_args()
    if args.screen:
        freeze(args)
    else:
        confirm(args)
