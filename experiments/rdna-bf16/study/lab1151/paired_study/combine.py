"""Combine disjoint ISA screens or merge validated results against a dense selector."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from adapter import MODULES

from review import PAIRS, F, R, csv_out, family, obj, reference, save


def screening(target, sources):
    combined = defaultdict(list)
    digests = defaultdict(set)
    for prefix in sources:
        valid = obj(F / f"{prefix}.valid.json")
        visited = defaultdict(list)
        for rec in map(
            json.loads, (F / f"{prefix}.isa.jsonl").read_text().splitlines()
        ):
            if rec["status"] != "keep":
                continue
            key = rec["key"]
            visited[key].append(rec["spec"])
            assert rec["wavefront_size"] == 32
            assert not any(
                rec[k]
                for k in (
                    "scratch",
                    "private_segment_fixed_size",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                )
            )
            if rec["digest"] not in digests[key]:
                digests[key].add(rec["digest"])
                combined[key].append(rec["spec"])
        assert visited == valid
    save(F / f"{target}.valid.json", combined)
    print("keys", len(combined), "candidates", sum(map(len, combined.values())))


def exact(r):
    return int(r["bit_mismatch_main"]) == int(r["bit_mismatch_aux"]) == 0


def priority(r):
    # Prefer an exact winner even if a tolerance-only winner is faster.
    matched = exact(r)
    score = min(
        float(r[f"{mode}_vs_single_pct"]) for mode in ("rotate", "read", "warm")
    )
    return matched, score


def release(target, sources, routes, with_adapter=False):
    expected = obj(routes)
    groups = defaultdict(list)
    for name in sources:
        folder = F / name
        tables = {
            k: v
            for f in PAIRS
            for k, v in obj(folder / f"{f}_pair_routes.json").items()
        }
        data = list(csv.DictReader((folder / "decisions.csv").read_text().splitlines()))
        assert {
            r["key"]: json.loads(r["spec"]) for r in data if r["selected"] == "1"
        } == tables
        for r in data:
            assert r["family"] == family(r["key"])
            groups[r["key"]].append(r)
    path = F / target
    path.mkdir(exist_ok=True)
    selected = {name: {} for name in PAIRS}
    native = {name: {} for name in PAIRS}
    experimental = {}
    refresh = {}
    rows = []
    for key, entries in sorted(groups.items()):
        current = [
            r for r in entries if json.loads(r["prior"]) == reference(key, expected)
        ]
        all_wins = [r for r in current if r["selected"] == "1"]
        if not current:
            prior = [
                r
                for r in entries
                if r["selected"] == "1" and (with_adapter or r["kind"] not in MODULES)
            ]
            stale = max(prior, key=priority) if prior else entries[0]
            refresh[key] = [json.loads(stale["spec"])]
            rows.append({**stale, "selected": 0, "decision": "stale_control"})
            continue
        winners = []
        for entry in all_wins:
            if entry["kind"] in MODULES and not with_adapter:
                experimental[key] = json.loads(entry["spec"])
                continue
            winners.append(entry)
        if not winners:
            status = "needs_adapter" if all_wins else current[0]["decision"]
            row = max(all_wins, key=priority) if all_wins else current[0]
            rows.append({**row, "selected": 0, "decision": status})
            continue
        r = max(winners, key=priority)
        spec = json.loads(r["spec"])
        assert int(r["m"]) > 8 or exact(r)
        selected[family(key)][key] = spec
        if exact(r):
            native[family(key)][key] = spec
        rows.append(r)
    for f in PAIRS:
        save(path / f"{f}_pair_routes.json", selected[f])
        save(path / f"{f}_pair_routes_exact.json", native[f])
        print(f, len(selected[f]), "selected", len(native[f]), "exact")
    save(path / "needs_adapter.json", experimental)
    save(path / "stale_control.json", refresh)
    csv_out(path / "decisions.csv", rows)
    print(Counter(r["decision"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("screen", "release"))
    p.add_argument("target")
    p.add_argument("sources", nargs="+")
    p.add_argument("--routes", type=Path, default=R / "isa_base/routes.json")
    p.add_argument("--with-adapter", action="store_true")
    args = p.parse_args()
    if args.action == "screen":
        screening(args.target, args.sources)
    else:
        release(args.target, args.sources, args.routes, args.with_adapter)
